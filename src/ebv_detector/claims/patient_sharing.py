"""Checkpoint 2 Patient-Sharing Bipartite Network & Cohort Migration Detector.

Analyzes bipartite provider-beneficiary relationship graphs to detect:
- Coordinated migration of patient cohorts from suspended/terminated providers to newly enrolled sham entities
- Patient recruitment rings where beneficiaries are traded or moved in blocks
- High Jaccard beneficiary overlap with known-bad seed providers
"""

from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from ..config import ClaimsSignalConfig
from ..models.entities import ClaimRecord
from ..models.results import EvidenceItem, EvidenceSeverity


def _parse_date(value: Optional[str]) -> Optional[date]:
    """Parse YYYY-MM-DD, returning None for missing or malformed dates."""
    try:
        return datetime.strptime(value or "", "%Y-%m-%d").date()
    except ValueError:
        return None


class PatientMigrationDetector:
    """Monitors bipartite provider-beneficiary graphs for suspicious cohort transfers."""

    def __init__(self, config: Optional[ClaimsSignalConfig] = None):
        self.config = config or ClaimsSignalConfig()
        # provider_npi -> beneficiary_id -> first dated visit (None when no claim has a usable date)
        self._first_visits: Dict[str, Dict[str, Optional[date]]] = defaultdict(dict)
        # sanctioned provider NPI -> date the sanction took effect (None when unknown)
        self._sanctioned_providers: Dict[str, Optional[date]] = {}

    def register_sanctioned_provider(self, npi: str, effective_date: Optional[str] = None):
        """Mark a provider NPI as suspended, terminated, or under CAF hold. The earliest known date is kept."""
        known = [d for d in (self._sanctioned_providers.get(npi), _parse_date(effective_date)) if d]
        self._sanctioned_providers[npi] = min(known) if known else None

    def ingest_claims(self, claims: List[ClaimRecord]):
        """Populate provider-patient associations and first visit dates from claims data."""
        for c in claims:
            visits = self._first_visits[c.billing_provider_npi]
            known = [d for d in (visits.get(c.beneficiary_id), _parse_date(c.service_date)) if d]
            visits[c.beneficiary_id] = min(known) if known else None

    def _find_migrated_patients(self, target_npi: str, sanctioned_npi: str) -> List[str]:
        """Patients seen first at the sanctioned provider who then appeared at the target around or after the sanction.

        Patients whose visit order cannot be established from dates are not counted.
        """
        target_visits = self._first_visits.get(target_npi, {})
        sanctioned_visits = self._first_visits.get(sanctioned_npi, {})
        sanction_date = self._sanctioned_providers.get(sanctioned_npi)
        earliest_arrival = (
            sanction_date - timedelta(days=self.config.patient_migration_lead_days) if sanction_date else None
        )
        migrated = []
        for patient in target_visits.keys() & sanctioned_visits.keys():
            arrived, left_from = target_visits[patient], sanctioned_visits[patient]
            if not arrived or not left_from or left_from >= arrived:
                continue
            if earliest_arrival and arrived < earliest_arrival:
                continue
            migrated.append(patient)
        return sorted(migrated)

    def evaluate_patient_migration(self, target_provider_npi: str) -> List[EvidenceItem]:
        """Check if a block of the target provider's patients came from a sanctioned provider."""
        target_patients = self._first_visits.get(target_provider_npi, {}).keys()
        evidence: List[EvidenceItem] = []

        for sanctioned_npi, sanction_date in self._sanctioned_providers.items():
            if sanctioned_npi == target_provider_npi:
                continue

            migrated = self._find_migrated_patients(target_provider_npi, sanctioned_npi)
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
