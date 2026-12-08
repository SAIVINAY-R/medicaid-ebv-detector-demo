"""Checkpoint 2 Early-Billing & Post-Enrollment Claims Pipeline.

Monitors providers during their first 6-12 months of billing:
- Hard billing edits (hours > 24, hospital inpatient overlaps, post-mortem claims)
- Billing ramp anomaly detection against peer cohorts
- Patient cohort migration from suspended or terminated providers
- Emits post-enrollment risk signals back into Checkpoint 1 maintenance events
"""

from dataclasses import dataclass, field
from datetime import timedelta
import math
from typing import List, Optional, Tuple

from ..claims.billing_rules import claims_for_provider
from ..claims.patient_sharing import PatientMigrationDetector
from ..claims.ramp_detector import BillingRampDetector
from ..config import SystemConfig
from ..models.dates import parse_date
from ..models.entities import ClaimRecord, ProviderApplication
from ..models.results import EvidenceItem, EvidenceSeverity, RampAnomalyResult


@dataclass
class Checkpoint2SignalPackage:
    """Post-enrollment risk signal emitted from MMIS/claims monitoring."""
    provider_npi: str
    months_enrolled: int
    ramp_result: RampAnomalyResult
    patient_migration_evidence: List[EvidenceItem] = field(default_factory=list)
    total_evidence_items: List[EvidenceItem] = field(default_factory=list)
    surveillance_priority_score: float = 0.0
    recommended_action: str = "CONTINUE_STANDARD_MONITORING"
    trigger_unannounced_site_visit: bool = False
    # Recommends that a person evaluate a 42 CFR 455.23 suspension. Nothing is suspended automatically.
    trigger_payment_suspension: bool = False


class Checkpoint2Pipeline:
    """Claims surveillance and post-enrollment anomaly detector."""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self.ramp_detector = BillingRampDetector(self.config.claims)
        self.migration_detector = PatientMigrationDetector(self.config.claims)

    def register_sanctioned_provider(
        self, npi: str, effective_date: Optional[str] = None, end_date: Optional[str] = None
    ):
        """Register a suspended or terminated provider NPI, with its sanction period, for migration tracking."""
        self.migration_detector.register_sanctioned_provider(npi, effective_date, end_date)

    def register_peer_volumes(self, volumes: List[Tuple[str, int, float]]):
        """Register peer months as (service_category, enrollment_month, paid_amount)."""
        for service_category, enrollment_month, paid in volumes:
            self.ramp_detector.register_peer_monthly_volume(service_category, enrollment_month, paid)

    def claims_in_window(
        self, app: ProviderApplication, claims: List[ClaimRecord]
    ) -> Tuple[List[ClaimRecord], int]:
        """Keep claims whose service date falls in the early-billing window around the application date.

        Claims without a usable date are kept, to be reported as a data-quality note. With no readable
        application date there is no window and every claim is kept.

        Returns:
            (claims, claims_outside_window)
        """
        app_day = parse_date(app.application_date)
        if app_day is None:
            return list(claims), 0
        cfg = self.config.claims
        start = app_day - timedelta(days=cfg.claims_window_days_before_application)
        end = app_day + timedelta(days=cfg.claims_window_days_after_application)
        kept: List[ClaimRecord] = []
        outside = 0
        for c in claims:
            day = parse_date(c.service_date)
            if day is not None and not (start <= day <= end):
                outside += 1
                continue
            kept.append(c)
        return kept, outside

    def ingest_claims(self, claims: List[ClaimRecord]):
        """Ingest claims for bipartite network tracking."""
        self.migration_detector.ingest_claims(claims)

    def evaluate_provider_early_billing(
        self,
        app: ProviderApplication,
        months_enrolled: int,
        claims: List[ClaimRecord]
    ) -> Checkpoint2SignalPackage:
        """Run complete Checkpoint 2 claims intelligence on a provider.

        Only claims billed by app.npi are scored, each claim_id once, and only those dated inside the
        early-billing window around the application date. The patient-movement graph still receives the
        whole batch, since each claim there is filed under its own billing provider and older visits
        show where patients came from.
        """
        # 1. Ingest claims into bipartite patient graph
        self.ingest_claims(claims)
        claims, _, _ = claims_for_provider(app.npi, claims)
        claims, outside_window = self.claims_in_window(app, claims)

        # 2. Evaluate Billing Ramp and Hard MMIS Edits
        ramp_res = self.ramp_detector.evaluate_provider_claims(
            provider_npi=app.npi,
            service_category=app.service_category,
            months_enrolled=months_enrolled,
            claims=claims
        )
        ramp_res.claims_outside_window = outside_window

        # 3. Evaluate Patient Cohort Migration
        migration_evidence = self.migration_detector.evaluate_patient_migration(app.npi)

        # 4. Synthesize all evidence
        all_evidence: List[EvidenceItem] = list(ramp_res.evidence_items) + list(migration_evidence)

        # 5. Compute bounded post-enrollment surveillance priority score (isolated from enrollment score)
        sev_weights = {
            EvidenceSeverity.CRITICAL: 4.5,
            EvidenceSeverity.HIGH: 2.5,
            EvidenceSeverity.MEDIUM: 1.5,
            EvidenceSeverity.LOW: 0.75,
            EvidenceSeverity.INFO: 0.0,
        }
        raw_s = sum(sev_weights.get(e.severity, 1.0) for e in all_evidence)
        surv_score = round(100.0 * (1.0 - math.exp(-raw_s / 4.0)), 1) if raw_s > 0.0 else 0.0

        # 6. Determine recommended enrollment / PI human evaluation action
        # High volume alone is not a credible allegation of fraud: a ramp leads to a site visit (S7 memo).
        # Suspension review needs a repeated hard-edit pattern or a patient cohort migration.
        has_critical = any(
            e.severity == EvidenceSeverity.CRITICAL and e.code != "CP2-RAMP-ABNORMAL-VELOCITY"
            for e in all_evidence
        )
        trigger_site_visit = False
        trigger_suspension = False
        action = "CONTINUE_STANDARD_MONITORING"

        if has_critical:
            action = "RECOMMEND_CREDIBLE_ALLEGATION_REVIEW (Human 42 CFR 455.23 Payment Suspension Evaluation)"
            trigger_suspension = True
            trigger_site_visit = True
        elif ramp_res.is_ramp_anomaly:
            action = "RECOMMEND_OFF_CYCLE_REVALIDATION_AND_SITE_VISIT"
            trigger_site_visit = True
        elif any(e.severity != EvidenceSeverity.INFO for e in all_evidence):
            action = "RECOMMEND_ENHANCED_OVERSIGHT_DESK_AUDIT"

        return Checkpoint2SignalPackage(
            provider_npi=app.npi,
            months_enrolled=months_enrolled,
            ramp_result=ramp_res,
            patient_migration_evidence=migration_evidence,
            total_evidence_items=all_evidence,
            surveillance_priority_score=surv_score,
            recommended_action=action,
            trigger_unannounced_site_visit=trigger_site_visit,
            trigger_payment_suspension=trigger_suspension
        )

