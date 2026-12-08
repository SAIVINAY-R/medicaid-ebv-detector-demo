"""Configuration parameters, thresholds, and regulatory anchors for the EBV Fraud Detection System.

Complies with:
- Human decisions (fixed rules in Layer 1, assistive scoring in Layer 2, a person makes every adverse decision)
- 42 CFR 455.104-106 (Disclosures of ownership, business transactions, convictions)
- 42 CFR 455.416 (Denial grounds: other terminations, owner convictions, false or missing information)
- 42 CFR 455.436 (Federal exclusion database checks)
- 42 CFR 455.450 (Deterministic ACA risk tiers)
- State data-use limits (assistive only, no training on State data)
"""

from dataclasses import dataclass, field
import os
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class EntityResolutionConfig:
    """Fellegi-Sunter and near-match queue thresholds."""
    # Weight thresholds (log2 likelihood ratio score)
    match_threshold: float = 12.0       # Auto-link threshold (advisory/high confidence)
    near_match_threshold: float = 5.0   # Near-match queue threshold (sent to human reviewer)
    
    # String comparator cutoffs
    jaro_winkler_high: float = 0.92
    jaro_winkler_med: float = 0.82

    # Blocking passes: a pair is compared only when it shares a key from one of these passes
    blocking_keys: List[str] = field(default_factory=lambda: [
        "npi",
        "tin",
        "ssn_last4_dob",
        "person_phonetic",
        "phone_clean",
        "eft_routing_account",
        "address_norm_zip",
        "device_id",
    ])


@dataclass(frozen=True)
class GraphConfig:
    """Deterministic traversal and risk propagation configuration."""
    sqlite_db_path: str = os.environ.get("EBV_DB_PATH", ":memory:")
    max_traversal_hops: int = 3
    indirect_ownership_threshold: float = 0.05  # 5% threshold under 42 CFR 455.104
    
    # Hubs (supernodes): registered agents, large hospital campuses, busy shared addresses
    supernode_degree_threshold: int = 30  # Distinct neighbors in force on the date
    supernode_damping_factor: float = 0.1 # Share of PageRank risk a hub passes on; the rest is absorbed
    
    # Personalized PageRank (PPR)
    ppr_restart_prob: float = 0.15        # Alpha: probability of restarting at bad seeds
    ppr_max_iterations: int = 50
    ppr_tolerance: float = 1e-6
    ppr_score_floor: float = 1e-3         # PageRank value treated as background (links beyond ~6 hops)
    ppr_alert_threshold: float = 0.05     # Advisory alert threshold for seed proximity


@dataclass(frozen=True)
class AddressConfig:
    """Address risk parameters and prohibited address types."""
    # High-risk address types prohibited or flagged under State address policy
    prohibited_types: Set[str] = field(default_factory=lambda: {
        "CMRA",             # Commercial Mail Receiving Agency (e.g. UPS Store, Mailboxes Etc.)
        "PO_BOX",           # Post Office Box
        "VIRTUAL_MAILBOX",  # Digital/virtual mailboxes (e.g. Earth Class Mail, iPostal1)
        "PMB"               # Private Mailbox
    })
    
    # Facility-type services that cannot legitimately operate from residential addresses.
    # Matched as whole words in the category, like the tier lists, so "ADULT_DAY" covers
    # "Adult Day Care" and "ADULT_DAY_CARE".
    facility_service_types: Set[str] = field(default_factory=lambda: {
        "ADULT_DAY",
        "PSYCHIATRIC_REHAB",
        "PSYCHIATRIC_REHABILITATION",
        "INTENSIVE_OUTPATIENT",
        "PARTIAL_HOSPITALIZATION",
        "SOBER_LIVING",
        "AUTISM_CLINIC",
        "CRISIS_STABILIZATION",
    })
    
    # High-density clustering threshold (number of unrelated providers at single address)
    unrelated_provider_density_threshold: int = 4
    
    # Legitimate co-location allowlist (exempt from density alarms)
    allowlisted_facility_types: Set[str] = field(default_factory=lambda: {
        "FQHC",             # Federally Qualified Health Center
        "CHC",              # Community Health Center
        "TRIBAL_HEALTH",    # Tribal Health Center / IHS
        "HOSPITAL_CAMPUS",  # Academic Medical Center / Hospital Campus
        "ACCREDITED_MEDICAL_PLAZA"
    })


@dataclass(frozen=True)
class AcaTierConfig:
    """Service category to ACA screening tier mapping (42 CFR 455.450).

    HIGH and MODERATE entries match whole words anywhere in the normalized category, so
    "ADULT_DAY" covers "ADULT_DAY_CARE". LIMITED entries must match exactly. A category found
    in none of the lists is sent to human review; it is never auto-approve eligible.

    These are working assignments. Each State must confirm the tier for its own service types.
    """
    high_categories: Tuple[str, ...] = (
        "HCBS", "HOME_AND_COMMUNITY_BASED_SERVICES",
        "HOME_HEALTH",
        "DURABLE_MEDICAL_EQUIPMENT", "DME", "DMEPOS",
        "HOSPICE",
        "NON_EMERGENCY_TRANSPORTATION", "NON_EMERGENCY_MEDICAL_TRANSPORTATION", "NEMT",
        "PERSONAL_CARE",
    )
    moderate_categories: Tuple[str, ...] = (
        "COMMUNITY_MENTAL_HEALTH", "BEHAVIORAL_HEALTH",
        "AUTISM", "ABA", "EIDBI",
        "SOBER_LIVING", "SUBSTANCE_USE", "SUBSTANCE_ABUSE", "SUD",
        "PSYCHIATRIC_REHAB", "PSYCHIATRIC_REHABILITATION",
        "INTENSIVE_OUTPATIENT", "IOP", "PARTIAL_HOSPITALIZATION",
        "CRISIS_STABILIZATION", "PEER_SUPPORT",
        "ADULT_DAY", "HOUSING_STABILIZATION",
        "INDIVIDUALIZED_COMMUNITY_SUPPORTS", "INTEGRATED_COMMUNITY_SUPPORTS",
        "AMBULANCE",
    )
    limited_categories: Tuple[str, ...] = (
        "PHYSICIAN_PRACTICE", "PRIMARY_CARE", "FAMILY_PRACTICE", "INTERNAL_MEDICINE",
        "PEDIATRIC_CLINIC", "CARDIOLOGY_CLINIC", "NEPHROLOGY_PRACTICE",
        "COMMUNITY_HEALTH_FQHC", "FQHC", "RURAL_HEALTH_CLINIC",
        "HOSPITAL", "HOSPITAL_OUTPATIENT", "DENTIST", "DENTAL_PRACTICE",
    )


@dataclass(frozen=True)
class ApplicationAnomalyConfig:
    """Submission velocity and MinHash template detection."""
    # Submission velocity thresholds
    max_submissions_per_ip_7days: int = 3
    max_submissions_per_device_7days: int = 2
    max_submissions_per_email_30days: int = 3
    
    # MinHash LSH template similarity
    minhash_num_perm: int = 128
    template_similarity_threshold: float = 0.80  # Jaccard similarity indicating templated narrative/manual


@dataclass(frozen=True)
class ClaimsSignalConfig:
    """Checkpoint 2 billing ramp and claims anomaly thresholds."""
    # Ramp velocity (ratio vs peer cohort median in first 6-12 months)
    ramp_robust_z_threshold: float = 3.5
    min_paid_amount_for_ramp_alert: float = 250_000.0  # Dollars

    # CUSUM over monthly z-scores: C_t = max(0, C_{t-1} + z_t - slack); alarm above threshold. Catches a
    # sustained climb (several months at z of 2-3) that never crosses the one-month ramp threshold.
    # The months in the climb must add up to at least min_paid_amount_for_ramp_alert.
    cusum_slack: float = 0.5
    cusum_threshold: float = 5.0
    
    # Hard billing edit limits
    max_hours_per_staff_per_day: float = 24.0
    
    # A hard edit is a pattern (CRITICAL) when it repeats at a meaningful rate, or repeats many times
    # at any rate. Below that it is an isolated, possibly clerical, error (MEDIUM, desk audit).
    hard_edit_pattern_min_count: int = 3
    hard_edit_pattern_min_rate_per_1k: float = 5.0
    hard_edit_pattern_any_rate_count: int = 25
    
    # Fewest same-category peer months needed before a ramp z-score means anything
    min_peer_cohort_size: int = 3
    # Smallest spread (median absolute deviation, dollars) used in the ramp z-score. Peers that bill
    # almost the same amount would otherwise make ordinary differences look extreme.
    ramp_mad_floor: float = 5000.0

    # Early-billing window: only claims with a service date from this many days before the application
    # date (retroactive billing) to this many days after it are scored. Older and later claims belong to
    # other reviews; the patient-movement check still uses every claim.
    claims_window_days_before_application: int = 30
    claims_window_days_after_application: int = 365
    
    # Patient cohort migration from a sanctioned provider (both minimums must be met)
    patient_migration_min_count: int = 10
    patient_migration_min_roster_share: float = 0.20
    # Patients often start moving shortly before a suspension takes effect
    patient_migration_lead_days: int = 90
    # A moved patient must still have been seen at the sanctioned provider this recently: within this
    # many days before arriving at the new provider, and before the sanction date when it is known.
    # A single visit years earlier is not a migration.
    patient_migration_activity_days: int = 180
    # Patients must arrive within this many days after the sanction took effect, and while it was still
    # in force. A move years later, or after the sanction ended, is ordinary patient choice.
    patient_migration_max_days_after_sanction: int = 365


@dataclass(frozen=True)
class ScoringConfig:
    """Layer 2 calibrated advisory scoring parameters and family caps."""
    saturation_k: float = 4.0
    family_caps: Dict[str, float] = field(default_factory=lambda: {
        "AFFILIATION": 6.0,
        "OWNERSHIP": 5.0,
        "ADDRESS": 4.0,
        "SUBMISSION": 4.0,
        "IDENTITY": 4.0,
        "AGE": 1.5,
    })
    # Diminishing return decay factors for subsequent items within family
    decay_factors: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.25, 0.125])
    # An application whose Layer 1 result is auto-approve eligible still goes to a person when its
    # priority reaches this value (the start of the HIGH band)
    auto_approve_max_priority: float = 40.0


@dataclass(frozen=True)
class SystemConfig:
    """Overall EBV system configuration combining all checkpoints."""
    entity_resolution: EntityResolutionConfig = field(default_factory=EntityResolutionConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    address: AddressConfig = field(default_factory=AddressConfig)
    aca_tiers: AcaTierConfig = field(default_factory=AcaTierConfig)
    anomaly: ApplicationAnomalyConfig = field(default_factory=ApplicationAnomalyConfig)
    claims: ClaimsSignalConfig = field(default_factory=ClaimsSignalConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    
    # System metadata
    model_version: str = "v2.0.0"
    wORM_audit_enabled: bool = True
    audit_log_path: str = ""  # File for the audit log; empty keeps it in memory only

