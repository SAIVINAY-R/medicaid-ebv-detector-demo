"""Checkpoint 2 Billing Ramp & Inflection Point Anomaly Detector.

Implements peer-cohort benchmarking with robust statistics and CUSUM change-point detection:
- Robust Z-score: z = (X - median) / (1.4826 * MAD)
- Peer cohort normalization by service_category, region, and enrollment age
- Cumulative Sum (CUSUM) change-point detection to catch a sustained climb that no single month shows
- Emits post-enrollment risk signal to the enrollment system to trigger prepayment review or site visit
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..config import ClaimsSignalConfig
from ..models.categories import canonical_service_category
from ..models.dates import parse_date
from ..models.entities import ClaimRecord
from ..models.results import EvidenceItem, EvidenceSeverity, RampAnomalyResult
from .billing_rules import claims_for_provider, count_unattributed_hours_claims, evaluate_hard_billing_edits


def calculate_median(values: List[float]) -> float:
    """Calculate median of float list."""
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return (s[mid] if n % 2 != 0 else (s[mid - 1] + s[mid]) / 2.0)


def calculate_mad(values: List[float], median_val: float) -> float:
    """Calculate Median Absolute Deviation (MAD)."""
    if not values:
        return 0.0
    devs = [abs(v - median_val) for v in values]
    return calculate_median(devs)


def monthly_paid_totals(claims: List[ClaimRecord]) -> Dict[str, float]:
    """Sum paid amounts by calendar month of service ("YYYY-MM"), in date order.

    Claims without a usable service date are left out. Pooled into one bucket they would be scored as a
    single month and could raise a ramp from dollars billed over any length of time; they are reported
    as a data-quality note instead.
    """
    totals: Dict[str, float] = defaultdict(float)
    for c in claims:
        day = parse_date(c.service_date)
        if day is not None:
            totals[f"{day.year:04d}-{day.month:02d}"] += c.paid_amount
    return dict(sorted(totals.items()))


def undated_claims(claims: List[ClaimRecord]) -> List[ClaimRecord]:
    """Claims whose service date is missing or unreadable."""
    return [c for c in claims if parse_date(c.service_date) is None]


@dataclass
class _MonthAssessment:
    """One service month compared with its peer cohort."""
    month: str
    enrollment_month: int
    paid: float
    median: float
    mad: float
    robust_z: float
    is_ramp: bool
    insufficient_cohort: bool


class BillingRampDetector:
    """Detects zero-to-millions billing ramps relative to peer cohorts."""

    def __init__(self, config: Optional[ClaimsSignalConfig] = None):
        self.config = config or ClaimsSignalConfig()
        # cohort_key -> list of monthly provider paid amounts
        # cohort_key = f"{service_category}_{age_cohort}"
        self._cohort_history: Dict[str, List[float]] = defaultdict(list)
        # provider_npi -> {service month: (robust z-score, paid)}, the CUSUM input series
        self._provider_months: Dict[str, Dict[str, Tuple[float, float]]] = defaultdict(dict)

    @staticmethod
    def _cohort_key(service_category: str, months_enrolled: int) -> str:
        """Peer group key; the category is canonical so 'Home Health' and 'HOME_HEALTH' share peers."""
        return f"{canonical_service_category(service_category)}_MONTHS_{min(12, max(1, months_enrolled))}"

    def register_peer_monthly_volume(self, service_category: str, months_enrolled: int, monthly_paid: float):
        """Register a normal or historical provider's monthly paid volume into the peer cohort."""
        cohort_key = self._cohort_key(service_category, months_enrolled)
        self._cohort_history[cohort_key].append(monthly_paid)

    def _get_peer_cohort(self, service_category: str, months_enrolled: int) -> Optional[List[float]]:
        """Fetch same-category peers at this enrollment age, else same-category peers of any age.

        Returns None when there are too few. Other service categories are never used as peers.
        """
        min_size = self.config.min_peer_cohort_size
        cohort_key = self._cohort_key(service_category, months_enrolled)
        same_age = self._cohort_history.get(cohort_key, [])
        if len(same_age) >= min_size:
            return same_age
        cat_prefix = f"{canonical_service_category(service_category)}_MONTHS_"
        same_category = [v for k, vals in self._cohort_history.items() if k.startswith(cat_prefix) for v in vals]
        return same_category if len(same_category) >= min_size else None

    def _assess_month(
        self, service_category: str, months_enrolled: int, month: str, paid: float, monthly_totals: Dict[str, float]
    ) -> _MonthAssessment:
        """Score one month against peers at the same enrollment age.

        months_enrolled describes the latest service month; earlier months are counted back from it.
        """
        enrollment_month = months_enrolled
        if month in monthly_totals:
            (y1, m1), (y2, m2) = ((int(m[:4]), int(m[5:])) for m in (month, max(monthly_totals)))
            enrollment_month = max(1, months_enrolled - ((y2 - y1) * 12 + (m2 - m1)))

        cohort_vals = self._get_peer_cohort(service_category, enrollment_month)
        if cohort_vals is None:
            return _MonthAssessment(month, enrollment_month, paid, 0.0, 0.0, 0.0, False, True)
        med = calculate_median(cohort_vals)
        mad = calculate_mad(cohort_vals, med)
        robust_z = (paid - med) / (1.4826 * max(mad, self.config.ramp_mad_floor, 1e-9))
        is_ramp = (
            robust_z >= self.config.ramp_robust_z_threshold
            and paid >= self.config.min_paid_amount_for_ramp_alert
        )
        return _MonthAssessment(month, enrollment_month, paid, med, mad, robust_z, is_ramp, False)

    def evaluate_provider_claims(
        self,
        provider_npi: str,
        service_category: str,
        months_enrolled: int,
        claims: List[ClaimRecord]
    ) -> RampAnomalyResult:
        """Analyze provider claims for impossible edits, ramp velocity, and CUSUM change-point spikes.

        Only claims billed by provider_npi count, each claim_id once.
        """
        claims, other_dropped, duplicates_dropped = claims_for_provider(provider_npi, claims)
        monthly_totals = monthly_paid_totals(claims)

        # Peer volumes are monthly, so score each calendar month on its own and report the most
        # anomalous one. With no claims, report a zero month.
        assessments = [
            self._assess_month(service_category, months_enrolled, month, paid, monthly_totals)
            for month, paid in (monthly_totals or {"": 0.0}).items()
        ]
        # Report the most anomalous month that peers could judge. A month with too few peers has no
        # z-score, so it must not outrank a judged month; it is reported separately below.
        judged = [a for a in assessments if not a.insufficient_cohort]
        unjudged = [a for a in assessments if a.insufficient_cohort]
        worst = max(judged or unjudged, key=lambda a: (a.is_ramp, a.robust_z, a.paid))
        total_paid_30d, med, mad, robust_z, is_ramp, insufficient_cohort = (
            worst.paid, worst.median, worst.mad, worst.robust_z, worst.is_ramp, worst.insufficient_cohort
        )

        # Evaluate hard billing edits
        hard_evidence, imp_hrs, inpat_cnt, post_cnt = evaluate_hard_billing_edits(claims, self.config)
        evidence_items = list(hard_evidence)

        # One-sided CUSUM over the provider's months in date order:
        # C_t = max(0, C_{t-1} + (Z_t - slack)), with slack and threshold H from the claims config.
        # Scores are stored per month, so re-evaluating a month replaces it instead of adding to it.
        history = self._provider_months[provider_npi]
        if claims:
            history.update({a.month: (a.robust_z, a.paid) for a in judged})
        cusum = peak_cusum = 0.0
        run_paid = peak_run_paid = 0.0  # Dollars billed in the months of the current climb
        run_months: List[str] = []
        peak_months: List[str] = []
        for month in sorted(history):
            z, paid = history[month]
            cusum = max(0.0, cusum + (z - self.config.cusum_slack))
            if cusum > 0.0:
                run_paid += paid
                run_months.append(month)
            else:
                run_paid, run_months = 0.0, []
            if cusum > peak_cusum:
                peak_cusum, peak_run_paid, peak_months = cusum, run_paid, list(run_months)
        # Independent of the one-month ramp test, so a sustained climb raises its own alarm
        cusum_alarm = (
            peak_cusum > self.config.cusum_threshold
            and peak_run_paid >= self.config.min_paid_amount_for_ramp_alert
        )

        if is_ramp:
            evidence_items.append(EvidenceItem(
                code="CP2-RAMP-ABNORMAL-VELOCITY",
                description=(
                    f"Provider billed ${total_paid_30d:,.2f} in {worst.month} (enrollment month {worst.enrollment_month}), exhibiting a robust "
                    f"z-score of +{robust_z:.1f}x above peer cohort median (${med:,.2f}). Zero-to-millions ramp signature."
                ),
                source_layer="CHECKPOINT_2_CLAIMS",
                severity=EvidenceSeverity.CRITICAL if robust_z > 6.0 else EvidenceSeverity.HIGH,
                verified_fact=False,
                fact_key=f"RAMP:{provider_npi}",
                family="SUBMISSION",
                details={
                    "total_paid_30d": total_paid_30d,
                    "service_month": worst.month,
                    "enrollment_month": worst.enrollment_month,
                    "monthly_paid_totals": {m: round(v, 2) for m, v in monthly_totals.items()},
                    "cohort_median": med,
                    "robust_z_score": round(robust_z, 2),
                    "cusum_stat": round(peak_cusum, 2),
                    "threshold_z": self.config.ramp_robust_z_threshold,
                    "months_enrolled": months_enrolled
                }
            ))

        elif cusum_alarm:
            evidence_items.append(EvidenceItem(
                code="CP2-CUSUM-SUSTAINED-DRIFT",
                description=(
                    f"Billing stayed above the peer cohort for {len(peak_months)} month(s) "
                    f"({peak_months[0]} to {peak_months[-1]}), ${peak_run_paid:,.2f} in total. No single month "
                    f"crossed the ramp threshold, but the cumulative drift (CUSUM {peak_cusum:.1f} > "
                    f"{self.config.cusum_threshold:.1f}) did. Desk review recommended."
                ),
                source_layer="CHECKPOINT_2_CLAIMS",
                severity=EvidenceSeverity.HIGH,
                verified_fact=False,
                fact_key=f"CUSUM:{provider_npi}",
                family="SUBMISSION",
                details={
                    "cusum_stat": round(peak_cusum, 2),
                    "cusum_threshold": self.config.cusum_threshold,
                    "drift_months": peak_months,
                    "drift_paid_total": round(peak_run_paid, 2),
                    "monthly_paid_totals": {m: round(v, 2) for m, v in monthly_totals.items()},
                }
            ))

        # A high-billing month with too few peers to judge is reported even when other months were judged
        large_unjudged = [a for a in unjudged if a.paid >= self.config.min_paid_amount_for_ramp_alert]
        if large_unjudged and not is_ramp:
            biggest = max(large_unjudged, key=lambda a: a.paid)
            evidence_items.append(EvidenceItem(
                code="CP2-RAMP-INSUFFICIENT-COHORT",
                description=(
                    f"Provider billed ${biggest.paid:,.2f} in {biggest.month}, but there are too few "
                    f"'{service_category}' peers to judge whether that is unusual. Desk review recommended."
                ),
                source_layer="CHECKPOINT_2_CLAIMS",
                severity=EvidenceSeverity.MEDIUM,
                verified_fact=False,
                fact_key=f"RAMP:{provider_npi}",
                family="SUBMISSION",
                details={"total_paid_30d": biggest.paid, "service_month": biggest.month}
            ))

        undated = undated_claims(claims)
        if undated:
            undated_paid = sum(c.paid_amount for c in undated)
            evidence_items.append(EvidenceItem(
                code="CP2-DATA-QUALITY-UNDATED-CLAIMS",
                description=(
                    f"{len(undated)} claim(s) totaling ${undated_paid:,.2f} have no usable service date, so they "
                    "are left out of the monthly billing comparison and the daily-hours check."
                ),
                source_layer="CHECKPOINT_2_CLAIMS",
                severity=EvidenceSeverity.INFO,
                verified_fact=True,
                fact_key=f"DQ:UNDATED_CLAIMS:{provider_npi}",
                family="SUBMISSION",
                details={"undated_claim_count": len(undated), "undated_paid_total": round(undated_paid, 2)}
            ))

        return RampAnomalyResult(
            provider_npi=provider_npi,
            service_category=service_category,
            months_enrolled=months_enrolled,
            total_paid_30d=round(total_paid_30d, 2),
            cohort_median_paid_30d=round(med, 2),
            cohort_mad_paid_30d=round(mad, 2),
            robust_z_score=round(robust_z, 2),
            is_ramp_anomaly=is_ramp,
            cusum_alarm=cusum_alarm,
            impossible_hours_count=imp_hrs,
            inpatient_overlap_count=inpat_cnt,
            deceased_overlap_count=post_cnt,
            evidence_items=evidence_items,
            insufficient_cohort=insufficient_cohort,
            claims_evaluated=len(claims),
            other_provider_claims_dropped=other_dropped,
            duplicate_claims_dropped=duplicates_dropped,
            unattributed_hours_claims=count_unattributed_hours_claims(claims),
            undated_claims=len(undated),
        )

