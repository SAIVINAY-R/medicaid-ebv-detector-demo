"""Checkpoint 2 Billing Ramp & Inflection Point Anomaly Detector.

Implements peer-cohort benchmarking with robust statistics and CUSUM change-point detection:
- Robust Z-score: z = (X - median) / (1.4826 * MAD)
- Peer cohort normalization by service_category, region, and enrollment age
- Cumulative Sum (CUSUM) change-point detection to detect sudden explosive billing ramps
- Emits post-enrollment risk signal to the enrollment system to trigger prepayment review or site visit
"""

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple

from ..config import ClaimsSignalConfig
from ..models.entities import ClaimRecord
from ..models.results import EvidenceItem, EvidenceSeverity, RampAnomalyResult
from .billing_rules import evaluate_hard_billing_edits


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

    Claims without a usable service date are kept together under "UNDATED" so their dollars still count.
    """
    totals: Dict[str, float] = defaultdict(float)
    for c in claims:
        match = re.match(r"\d{4}-(0[1-9]|1[0-2])(?=-|$)", c.service_date or "")
        totals[match.group(0) if match else "UNDATED"] += c.paid_amount
    return dict(sorted(totals.items()))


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
        # provider_npi -> {service month: robust z-score}, the CUSUM input series
        self._provider_month_z: Dict[str, Dict[str, float]] = defaultdict(dict)

    def register_peer_monthly_volume(self, service_category: str, months_enrolled: int, monthly_paid: float):
        """Register a normal or historical provider's monthly paid volume into the peer cohort."""
        cohort_key = f"{service_category.upper()}_MONTHS_{min(12, max(1, months_enrolled))}"
        self._cohort_history[cohort_key].append(monthly_paid)

    def _get_peer_cohort(self, service_category: str, months_enrolled: int) -> Optional[List[float]]:
        """Fetch same-category peers at this enrollment age, else same-category peers of any age.

        Returns None when there are too few. Other service categories are never used as peers.
        """
        min_size = self.config.min_peer_cohort_size
        cohort_key = f"{service_category.upper()}_MONTHS_{min(12, max(1, months_enrolled))}"
        same_age = self._cohort_history.get(cohort_key, [])
        if len(same_age) >= min_size:
            return same_age
        cat_prefix = f"{service_category.upper()}_MONTHS_"
        same_category = [v for k, vals in self._cohort_history.items() if k.startswith(cat_prefix) for v in vals]
        return same_category if len(same_category) >= min_size else None

    def _assess_month(
        self, service_category: str, months_enrolled: int, month: str, paid: float, monthly_totals: Dict[str, float]
    ) -> _MonthAssessment:
        """Score one month against peers at the same enrollment age.

        months_enrolled describes the latest service month; earlier months are counted back from it.
        """
        enrollment_month = months_enrolled
        dated = [m for m in monthly_totals if m != "UNDATED"]
        if month in dated:
            (y1, m1), (y2, m2) = ((int(m[:4]), int(m[5:])) for m in (month, max(dated)))
            enrollment_month = max(1, months_enrolled - ((y2 - y1) * 12 + (m2 - m1)))

        cohort_vals = self._get_peer_cohort(service_category, enrollment_month)
        if cohort_vals is None:
            return _MonthAssessment(month, enrollment_month, paid, 0.0, 0.0, 0.0, False, True)
        med = calculate_median(cohort_vals)
        mad = calculate_mad(cohort_vals, med)
        robust_z = (paid - med) / (1.4826 * max(mad, 5000.0))  # Floor avoids zero division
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
        """Analyze provider claims for impossible edits, ramp velocity, and CUSUM change-point spikes."""
        monthly_totals = monthly_paid_totals(claims)

        # Peer volumes are monthly, so score each calendar month on its own and report the most
        # anomalous one. With no claims, report a zero month.
        assessments = [
            self._assess_month(service_category, months_enrolled, month, paid, monthly_totals)
            for month, paid in (monthly_totals or {"": 0.0}).items()
        ]
        worst = max(assessments, key=lambda a: (a.is_ramp, a.robust_z, a.paid))
        total_paid_30d, med, mad, robust_z, is_ramp, insufficient_cohort = (
            worst.paid, worst.median, worst.mad, worst.robust_z, worst.is_ramp, worst.insufficient_cohort
        )

        # Evaluate hard billing edits
        hard_evidence, imp_hrs, inpat_cnt, post_cnt = evaluate_hard_billing_edits(claims, self.config)
        evidence_items = list(hard_evidence)

        # One-sided CUSUM over the provider's months in date order:
        # C_t = max(0, C_{t-1} + (Z_t - slack)) where slack = 0.5 and threshold H = 5.0.
        # Scores are stored per month, so re-evaluating a month replaces it instead of adding to it.
        history = self._provider_month_z[provider_npi]
        if claims:
            history.update({a.month: a.robust_z for a in assessments if not a.insufficient_cohort})
        cusum = peak_cusum = 0.0
        for month in sorted(history):
            cusum = max(0.0, cusum + (history[month] - 0.5))
            peak_cusum = max(peak_cusum, cusum)
        cusum_alarm = is_ramp and (peak_cusum > 5.0)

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

        elif insufficient_cohort and total_paid_30d >= self.config.min_paid_amount_for_ramp_alert:
            evidence_items.append(EvidenceItem(
                code="CP2-RAMP-INSUFFICIENT-COHORT",
                description=(
                    f"Provider billed ${total_paid_30d:,.2f} in {worst.month}, but there are too few "
                    f"'{service_category}' peers to judge whether that is unusual. Desk review recommended."
                ),
                source_layer="CHECKPOINT_2_CLAIMS",
                severity=EvidenceSeverity.MEDIUM,
                verified_fact=False,
                fact_key=f"RAMP:{provider_npi}",
                family="SUBMISSION",
                details={"total_paid_30d": total_paid_30d, "service_month": worst.month}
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
            insufficient_cohort=insufficient_cohort
        )

