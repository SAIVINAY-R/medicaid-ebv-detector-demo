"""Checkpoint 2 Patient-Sharing Bipartite Network & Cohort Migration Detector.

Analyzes bipartite provider-beneficiary relationship graphs to detect:
- Coordinated migration of patient cohorts from suspended/terminated providers to newly enrolled sham entities
- Patient recruitment rings where beneficiaries are traded or moved in blocks
- High Jaccard beneficiary overlap with known-bad seed providers
"""

from collections import defaultdict
from datetime import date, timedelta
from typing import Dict, List, Optional, Set, Tuple

from ..config import ClaimsSignalConfig
from ..models.dates import parse_date
from ..models.entities import ClaimRecord
from ..models.results import EvidenceItem, EvidenceSeverity


def _parse_date(value: Optional[str]) -> Optional[date]:
    """Read a date in any accepted format, returning None for missing or unreadable dates."""
    return parse_date(value)


class PatientMigrationDetector:
    """Monitors bipartite provider-beneficiary graphs for suspicious cohort transfers."""

    def __init__(self, config: Optional[ClaimsSignalConfig] = None):
        self.config = config or ClaimsSignalConfig()
        # provider_npi -> beneficiary_id -> first and last dated visit (None when no claim has a usable date)
        self._first_visits: Dict[str, Dict[str, Optional[date]]] = defaultdict(dict)
        self._last_visits: Dict[str, Dict[str, Optional[date]]] = defaultdict(dict)
        # Claims already loaded, so loading the same batch twice changes nothing
        self._seen_claim_ids: Set[str] = set()
        # sanctioned provider NPI -> sanction periods as (start, end); None means unknown or open-ended
        self._sanctioned_providers: Dict[str, List[Tuple[Optional[date], Optional[date]]]] = defaultdict(list)

    def register_sanctioned_provider(
        self, npi: str, effective_date: Optional[str] = None, end_date: Optional[str] = None
    ):
        """Record a sanction period (suspension, termination or CAF hold) for a provider NPI.

        Each period is kept, so a provider sanctioned twice is checked against both.
        """
        unknown = (None, None)
        period = (_parse_date(effective_date), _parse_date(end_date))
        periods = self._sanctioned_providers[npi]
        # A period with no dates only stands in until a dated one is known; kept alongside a dated
        # one it would let a move at any time through.
        if period == unknown and periods:
            return
        if period != unknown and unknown in periods:
            periods.remove(unknown)
        if period not in periods:
            periods.append(period)

    def ingest_claims(self, claims: List[ClaimRecord]):
        """Populate provider-patient associations and first and last visit dates from claims data.

        Each claim_id is loaded once.
        """
        for c in claims:
            if c.claim_id:
                if c.claim_id in self._seen_claim_ids:
                    continue
                self._seen_claim_ids.add(c.claim_id)
            day = _parse_date(c.service_date)
            for visits, pick in ((self._first_visits, min), (self._last_visits, max)):
                by_patient = visits[c.billing_provider_npi]
                known = [d for d in (by_patient.get(c.beneficiary_id), day) if d]
                by_patient[c.beneficiary_id] = pick(known) if known else None

    def _find_migrated_patients(
        self, target_npi: str, sanctioned_npi: str, period: Tuple[Optional[date], Optional[date]]
    ) -> List[str]:
        """Patients who were active at the sanctioned provider and then moved to the target around the sanction.

        A patient counts when they were seen at the sanctioned provider before their first visit to the
        target, were still being seen there shortly before arriving (and shortly before the sanction, when
        its date is known), and arrived inside the sanction's window: no earlier than the lead window
        before it took effect, no later than the set number of days after, and not after it ended.
        Patients whose visit order cannot be established from dates are not counted.
        """
        target_visits = self._first_visits.get(target_npi, {})
        sanctioned_first = self._first_visits.get(sanctioned_npi, {})
        sanctioned_last = self._last_visits.get(sanctioned_npi, {})
        sanction_date, sanction_end = period
        activity = timedelta(days=self.config.patient_migration_activity_days)
        earliest_arrival = latest_arrival = None
        if sanction_date:
            earliest_arrival = sanction_date - timedelta(days=self.config.patient_migration_lead_days)
            latest_arrival = sanction_date + timedelta(days=self.config.patient_migration_max_days_after_sanction)
        if sanction_end and (latest_arrival is None or sanction_end < latest_arrival):
            latest_arrival = sanction_end
        migrated = []
        for patient in target_visits.keys() & sanctioned_first.keys():
            arrived, first_there, last_there = target_visits[patient], sanctioned_first[patient], sanctioned_last.get(patient)
            if not arrived or not first_there or not last_there or first_there >= arrived:
                continue
            if earliest_arrival and arrived < earliest_arrival:
                continue
            if latest_arrival and arrived > latest_arrival:
                continue
            # Still a patient there recently: not one visit years before the move
            if last_there < arrived - activity:
                continue
            if sanction_date and last_there < sanction_date - activity:
                continue
            migrated.append(patient)
        return sorted(migrated)

    def evaluate_patient_migration(self, target_provider_npi: str) -> List[EvidenceItem]:
        """Check if a block of the target provider's patients came from a sanctioned provider."""
        target_patients = self._first_visits.get(target_provider_npi, {}).keys()
        evidence: List[EvidenceItem] = []

        for sanctioned_npi, periods in self._sanctioned_providers.items():
            if sanctioned_npi == target_provider_npi:
                continue

            # Use the sanction period that explains the most moves
            migrated, (sanction_date, sanction_end) = max(
                ((self._find_migrated_patients(target_provider_npi, sanctioned_npi, p), p) for p in periods),
                key=lambda item: len(item[0]),
            )
            if len(migrated) < self.config.patient_migration_min_count:
                continue
            roster_share = len(migrated) / len(target_patients)
            if roster_share < self.config.patient_migration_min_roster_share:
                continue

            all_patients = target_patients | self._first_visits[sanctioned_npi].keys()
            jaccard = len(migrated) / len(all_patients)
            evidence.append(EvidenceItem(
                code="CP2-PATIENT-COHORT-MIGRATION",
                description=(
                    f"{len(migrated)} patients ({roster_share:.1%} of active patient roster) were first seen at "
                    f"sanctioned provider '{sanctioned_npi}' and then moved to this provider. "
                    f"Jaccard similarity: {jaccard:.2f}. Pattern requires review."
                ),
                source_layer="CHECKPOINT_2_CLAIMS",
                severity=EvidenceSeverity.CRITICAL,
                verified_fact=False,
                fact_key=f"MIGRATION:{sanctioned_npi}",
                family="AFFILIATION",
                details={
                    "sanctioned_provider_npi": sanctioned_npi,
                    "sanction_effective_date": sanction_date.isoformat() if sanction_date else None,
                    "sanction_end_date": sanction_end.isoformat() if sanction_end else None,
                    "shared_patient_count": len(migrated),
                    "total_target_patients": len(target_patients),
                    "target_roster_share": round(roster_share, 3),
                    "jaccard_similarity": round(jaccard, 3),
                    "threshold_count": self.config.patient_migration_min_count,
                    "threshold_roster_share": self.config.patient_migration_min_roster_share,
                    "sample_patient_ids": migrated[:5]
                }
            ))

        return evidence
