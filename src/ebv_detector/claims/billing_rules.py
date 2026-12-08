"""Checkpoint 2 Hard Billing Rules and Statutory MMIS Edits.

Enforces deterministic program integrity edits on claims:
- Impossible Hours: Billing > 24 hours of service in a single calendar day per clinician. Claims with no
  rendering clinician ID or no usable service date are left out of this check: adding them together would
  treat every aide as one person, or every undated claim as one day.
- Inpatient Overlap: Billing outpatient community services while beneficiary is hospitalized
- Post-Mortem Claims: Billing services rendered after beneficiary date of death
"""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from ..config import ClaimsSignalConfig
from ..models.dates import parse_date
from ..models.entities import ClaimRecord
from ..models.results import EvidenceItem, EvidenceSeverity


def _clean_id(value: Optional[str]) -> str:
    return (value or "").strip().upper()


def claims_for_provider(provider_npi: str, claims: List[ClaimRecord]) -> Tuple[List[ClaimRecord], int, int]:
    """Keep only this billing provider's claims, once each.

    A batch can hold other providers' claims, and a claim can be sent twice. Counting either would put
    dollars and edit failures on the wrong provider.

    Returns:
        (claims, other_provider_claims_dropped, duplicate_claims_dropped)
    """
    target = _clean_id(provider_npi)
    kept: List[ClaimRecord] = []
    seen_ids: Set[str] = set()
    other = duplicates = 0
    for c in claims:
        if _clean_id(c.billing_provider_npi) != target:
            other += 1
            continue
        claim_id = (c.claim_id or "").strip()
        if claim_id:
            if claim_id in seen_ids:
                duplicates += 1
                continue
            seen_ids.add(claim_id)
        kept.append(c)
    return kept, other, duplicates


def count_unattributed_hours_claims(claims: List[ClaimRecord]) -> int:
    """Claims with service hours but no rendering clinician ID, so the daily-hours check cannot use them."""
    return sum(1 for c in claims if not _clean_id(c.rendering_clinician_npi) and c.service_hours > 0)


def _grade_edit(count: int, rate_per_1k: float, cfg: ClaimsSignalConfig) -> Tuple[EvidenceSeverity, str]:
    """Grade a hard edit as a repeated pattern or an isolated error."""
    is_pattern = count >= cfg.hard_edit_pattern_any_rate_count or (
        count >= cfg.hard_edit_pattern_min_count and rate_per_1k >= cfg.hard_edit_pattern_min_rate_per_1k
    )
    if is_pattern:
        return EvidenceSeverity.CRITICAL, "Repeated pattern requires review."
    return EvidenceSeverity.MEDIUM, "Isolated occurrence; check for a billing error."


def evaluate_hard_billing_edits(
    claims: List[ClaimRecord],
    config: Optional[ClaimsSignalConfig] = None
) -> Tuple[List[EvidenceItem], int, int, int]:
    """Evaluate MMIS claims against hard statutory and physical billing edits.
    
    Returns:
        (evidence_items, impossible_hours_count, inpatient_overlap_count, deceased_overlap_count)
    """
    cfg = config or ClaimsSignalConfig()
    evidence: List[EvidenceItem] = []
    
    # Track hours billed per (rendering_clinician, service_date)
    clinician_daily_hours: Dict[Tuple[str, str], float] = defaultdict(float)
    inpatient_violations = 0
    deceased_violations = 0
    impossible_hours_violations = 0

    for c in claims:
        # Check clinician daily hours. A blank ID is not a person, and a missing date is not a day: skip
        # both rather than add unrelated hours together into one impossible day.
        clinician = _clean_id(c.rendering_clinician_npi)
        day = parse_date(c.service_date)
        if clinician and day is not None:
            clinician_daily_hours[(clinician, day.isoformat())] += c.service_hours

        # Check inpatient overlap
        if c.inpatient_overlap:
            inpatient_violations += 1

        # Check post-mortem
        if c.beneficiary_deceased:
            deceased_violations += 1

    # Evaluate impossible hours
    violating_clinicians = set()
    for (clinician_npi, s_date), total_hours in clinician_daily_hours.items():
        if total_hours > cfg.max_hours_per_staff_per_day:
            impossible_hours_violations += 1
            violating_clinicians.add((clinician_npi, s_date, total_hours))

    total_claims = max(1, len(claims))
    impossible_rate_per_1k = round((impossible_hours_violations / total_claims) * 1000.0, 2)
    inpatient_rate_per_1k = round((inpatient_violations / total_claims) * 1000.0, 2)
    deceased_rate_per_1k = round((deceased_violations / total_claims) * 1000.0, 2)

    if impossible_hours_violations > 0:
        severity, note = _grade_edit(impossible_hours_violations, impossible_rate_per_1k, cfg)
        sample = sorted(violating_clinicians)[:3]
        sample_desc = ", ".join([f"{c} on {d} ({h:.1f}h)" for c, d, h in sample])
        evidence.append(EvidenceItem(
            code="CP2-BILLING-IMPOSSIBLE-HOURS",
            description=(
                f"Detected {impossible_hours_violations} clinician-days ({impossible_rate_per_1k}/1k claims) exceeding 24 hours of service in a single day. "
                f"Sample: {sample_desc}. {note}"
            ),
            source_layer="CHECKPOINT_2_CLAIMS",
            severity=severity,
            verified_fact=True,
            fact_key="CP2:IMPOSSIBLE_HOURS",
            family="SUBMISSION",
            details={
                "violation_count": impossible_hours_violations,
                "rate_per_1000_claims": impossible_rate_per_1k,
                "sample_clinicians": [c for c, _, _ in sample]
            }
        ))

    if inpatient_violations > 0:
        severity, note = _grade_edit(inpatient_violations, inpatient_rate_per_1k, cfg)
        evidence.append(EvidenceItem(
            code="CP2-BILLING-INPATIENT-OVERLAP",
            description=(
                f"Detected {inpatient_violations} claims ({inpatient_rate_per_1k}/1k claims) billed for community services while beneficiary was an active "
                f"hospital inpatient. {note}"
            ),
            source_layer="CHECKPOINT_2_CLAIMS",
            severity=severity,
            verified_fact=True,
            fact_key="CP2:INPATIENT_OVERLAP",
            family="SUBMISSION",
            details={
                "inpatient_violation_count": inpatient_violations,
                "rate_per_1000_claims": inpatient_rate_per_1k
            }
        ))

    if deceased_violations > 0:
        severity, note = _grade_edit(deceased_violations, deceased_rate_per_1k, cfg)
        evidence.append(EvidenceItem(
            code="CP2-BILLING-POST-MORTEM",
            description=(
                f"Detected {deceased_violations} claims ({deceased_rate_per_1k}/1k claims) billed with service dates following beneficiary date of death. "
                f"{note}"
            ),
            source_layer="CHECKPOINT_2_CLAIMS",
            severity=severity,
            verified_fact=True,
            fact_key="CP2:POST_MORTEM",
            family="SUBMISSION",
            details={
                "deceased_violation_count": deceased_violations,
                "rate_per_1000_claims": deceased_rate_per_1k
            }
        ))

    return evidence, impossible_hours_violations, inpatient_violations, deceased_violations

