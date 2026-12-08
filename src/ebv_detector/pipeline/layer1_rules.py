"""Layer 1 Authoritative Screening Rules Engine.

Implements statutory Medicaid enrollment requirements under federal regulations:
- 42 CFR 455.450: Deterministic ACA Categorical Risk Tier assignment (Limited, Moderate, High)
- 42 CFR 455.450(e): Mandatory elevation to High risk based on prior exclusions or overpayments
- 42 CFR 455.416(c): Termination by Medicare or another State's Medicaid/CHIP program
- 42 CFR 455.436: Federal exclusion checks on the provider, owners, agents, and managing employees
- State policy on prohibited address types (CMRA, PO Box, PMB, virtual office)
- Shared identifiers: a phone or address in common with a sanctioned provider requires review but is not a
  denial ground. A shared bank account goes to the grounds queue with no citation, because no rule makes it
  a ground by itself; the reviewer must establish one.
- Indirect Ownership: Verification that no 5%+ upstream owner is on the OIG exclusion list

Compliance:
- Assistive-only rule: ML never sets the ACA tier or issues a denial; Layer 1 rules are authoritative.
"""

from collections import defaultdict
import re
from typing import Dict, List, Optional, Set, Tuple

from ..address.rules import evaluate_address_rules
from ..config import SystemConfig
from ..entity_resolution.comparators import phone_key
from ..graph.traversal import IndirectOwnershipResult, PathResult
from ..models.address_format import canonical_address
from ..models.categories import canonical_service_category, category_has_any
from ..models.dates import is_unreadable_date, parse_date, years_before
from ..models.entities import ProviderApplication, SeedRecord, sanction_fact_key
from ..models.results import DecisionStatus, EvidenceItem, EvidenceSeverity, Layer1Decision


FEDERAL_EXCLUSION_SOURCES = {"LEIE", "OIG_LEIE", "SAM", "SAM_GOV"}
TERMINATION_SOURCES = {"FOR_CAUSE_TERMINATION", "CMS_REVOCATION"}
PAYMENT_SUSPENSION_SOURCES = {"STATE_CAF"}
EXCLUSION_LOOKBACK_YEARS = 10  # 42 CFR 455.450(e)(1)
PROHIBITED_LOCATION_GROUND = "State address policy - Prohibited or invalid service location"


def possible_ground(seed: SeedRecord, subject: str) -> str:
    """Describe the rule a sanction match may engage, for a person to confirm.

    A match is not a legal conclusion: the source decides which rule could apply, and sources such as
    payment suspensions have no denial rule of their own.
    """
    source = (seed.source or "").strip().upper()
    if source in FEDERAL_EXCLUSION_SOURCES:
        return f"42 CFR 455.436 - {subject} matches a federal exclusion record ({source})"
    if source in TERMINATION_SOURCES:
        return (
            f"42 CFR 455.416(c) - {subject} matches a termination record ({source}); "
            "confirm it is in the 455.417 termination database"
        )
    return f"{subject} matches a sanction record ({source or 'UNKNOWN'}) - reviewer must establish the applicable ground"


class Layer1RulesEngine:
    """Authoritative deterministic screening and gatekeeper engine."""

    def __init__(self, seeds: Optional[List[SeedRecord]] = None, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self.seeds = seeds or []
        self._index_seeds()

    def _index_seeds(self):
        """Index known-bad seed records by normalized identifier type without overwriting duplicates."""
        self._seeds_by_npi: Dict[str, List[SeedRecord]] = defaultdict(list)
        self._seeds_by_tin: Dict[str, List[SeedRecord]] = defaultdict(list)
        self._seeds_by_ssn4_dob: Dict[str, List[SeedRecord]] = defaultdict(list)
        self._seeds_by_eft: Dict[str, List[SeedRecord]] = defaultdict(list)
        self._seeds_by_address: Dict[str, List[SeedRecord]] = defaultdict(list)
        self._seeds_by_phone: Dict[str, List[SeedRecord]] = defaultdict(list)

        for s in self.seeds:
            val = s.identifier_value.strip().upper()
            if s.identifier_type == "NPI":
                self._seeds_by_npi[val].append(s)
            elif s.identifier_type == "TIN":
                clean_tin = re.sub(r"\D", "", val) or val.replace("-", "")
                self._seeds_by_tin[clean_tin].append(s)
            elif s.identifier_type == "SSN4_DOB":
                self._seeds_by_ssn4_dob[val].append(s)
            elif s.identifier_type == "EFT":
                self._seeds_by_eft[val].append(s)
            elif s.identifier_type == "ADDRESS":
                addr_key = canonical_address(val)
                if addr_key:
                    self._seeds_by_address[addr_key].append(s)
            elif s.identifier_type == "PHONE":
                clean_p = phone_key(val)
                if clean_p:
                    self._seeds_by_phone[clean_p].append(s)

    def _find_active_seed(self, seed_list: Optional[List[SeedRecord]], app_date: str) -> Optional[SeedRecord]:
        """Return first seed in list that is active on app_date."""
        if not seed_list:
            return None
        for s in seed_list:
            if s.is_active_on(app_date):
                return s
        return None

    @staticmethod
    def _normalize_category(service_category: Optional[str]) -> str:
        """Uppercase and collapse punctuation/spacing: 'Non-Emergency Transportation' -> 'NON_EMERGENCY_TRANSPORTATION'."""
        return canonical_service_category(service_category)

    def _classify_category(self, normalized_category: str) -> Optional[str]:
        """Return the configured base tier, or None when the category is not recognized."""
        tiers = self.config.aca_tiers
        if category_has_any(normalized_category, tiers.high_categories):
            return "HIGH"
        if category_has_any(normalized_category, tiers.moderate_categories):
            return "MODERATE"
        if canonical_service_category(normalized_category) in tiers.limited_categories:
            return "LIMITED"
        return None

    def _high_risk_adjustments(self, app: ProviderApplication) -> List[str]:
        """Reasons 42 CFR 455.450(e)(1) requires High risk whatever the service category.

        Looks at the provider's own identifiers. A payment suspension counts while in force. An exclusion
        or termination counts if it was in force at any time in the previous 10 years, so one that has
        since ended still raises the tier. SAM records and terminations are treated like OIG exclusions.
        """
        reasons = []
        if app.prior_termination_disclosed:
            reasons.append("prior termination disclosed by the applicant")

        app_date = (app.application_date or "").strip()
        app_day = parse_date(app_date)
        # Without a readable application date every record counts (fail closed)
        lookback_start = years_before(app_day, EXCLUSION_LOOKBACK_YEARS) if app_day else None

        raw_tin = (app.tin or "").strip().upper()
        for subject, seeds in (
            ("NPI", self._seeds_by_npi.get((app.npi or "").strip().upper())),
            ("prior enrolled NPI", self._seeds_by_npi.get((app.prior_enrolled_npi or "").strip().upper())),
            ("tax ID", self._seeds_by_tin.get(re.sub(r"\D", "", raw_tin) or raw_tin.replace("-", ""))),
        ):
            for s in seeds or []:
                source = (s.source or "").strip().upper()
                if source in PAYMENT_SUSPENSION_SOURCES:
                    if s.is_active_on(app_date):
                        reasons.append(f"payment suspension in force on the applicant's {subject} ({source})")
                elif source in FEDERAL_EXCLUSION_SOURCES | TERMINATION_SOURCES:
                    start_day, end_day = parse_date(s.effective_date), parse_date(s.end_date)
                    started = app_day is None or start_day is None or start_day <= app_day
                    recent = lookback_start is None or end_day is None or end_day >= lookback_start
                    if started and recent:
                        reasons.append(
                            f"exclusion or termination on the applicant's {subject} within "
                            f"{EXCLUSION_LOOKBACK_YEARS} years ({source})"
                        )
        return list(dict.fromkeys(reasons))

    def assign_aca_risk_tier(self, app: ProviderApplication) -> Tuple[str, List[str]]:
        """Deterministically determine ACA Categorical Risk Tier under 42 CFR 455.450.
        
        Returns:
            (tier, justification_reasons)
        """
        cat = self._normalize_category(app.service_category)
        reasons = []

        # 1. 42 CFR 455.450(e)(1) mandatory adjustment to High
        adjustments = self._high_risk_adjustments(app)
        if adjustments:
            reasons.append(f"Raised to High under 42 CFR 455.450(e)(1): {'; '.join(adjustments)}.")
            return "HIGH", reasons

        # 2. Base category assignment
        base_tier = self._classify_category(cat)
        if base_tier == "HIGH":
            reasons.append(f"Categorical High Risk tier assigned for service category '{cat}' under 42 CFR 455.450.")
            return "HIGH", reasons
        elif base_tier == "MODERATE":
            reasons.append(f"Categorical Moderate Risk tier assigned for service category '{cat}' under 42 CFR 455.450.")
            return "MODERATE", reasons
        elif base_tier == "LIMITED":
            reasons.append(f"Categorical Limited Risk tier assigned for service category '{cat}' under 42 CFR 455.450.")
            return "LIMITED", reasons
        else:
            reasons.append(
                f"Service category '{cat}' has no configured ACA tier. Limited is provisional; "
                "a reviewer must confirm the tier."
            )
            return "LIMITED", reasons

    def evaluate_application(
        self,
        app: ProviderApplication,
        graph_seed_paths: Optional[List[PathResult]] = None,
        indirect_ownership_results: Optional[List[IndirectOwnershipResult]] = None
    ) -> Layer1Decision:
        """Run all authoritative deterministic Layer 1 checks."""
        verified_facts: List[EvidenceItem] = []
        statutory_grounds: List[str] = []
        screening_actions: List[str] = []

        # 1. Assign ACA Risk Tier
        tier, tier_reasons = self.assign_aca_risk_tier(app)
        app.aca_risk_tier = tier

        if tier == "HIGH":
            screening_actions.extend([
                "MANDATORY_FINGERPRINT_BACKGROUND_CHECKS (42 CFR 455.434)",
                "UNANNOUNCED_PRE_ENROLLMENT_SITE_VISIT (42 CFR 455.432)"
            ])
        elif tier == "MODERATE":
            screening_actions.append("UNANNOUNCED_PRE_ENROLLMENT_SITE_VISIT (42 CFR 455.432)")

        # 1a. Tell the reviewer, and the audit record, why the tier is above the service category's own
        adjustments = self._high_risk_adjustments(app)
        if adjustments:
            verified_facts.append(EvidenceItem(
                code="L1-ACA-TIER-RAISED-TO-HIGH",
                description=tier_reasons[0],
                source_layer="LAYER_1",
                severity=EvidenceSeverity.INFO,  # Sets screening steps only; adds no priority points
                verified_fact=True,
                fact_key="ACA_TIER:RAISED",
                family="AFFILIATION",
                details={"reasons": adjustments}
            ))

        # 1a-ii. A termination the applicant disclosed is a finding in its own right: it needs review and
        # carries priority points, even when no sanction record matches it
        if app.prior_termination_disclosed:
            verified_facts.append(EvidenceItem(
                code="L1-PRIOR-TERMINATION-DISCLOSED",
                description=(
                    "Applicant disclosed a prior termination from Medicare, Medicaid or CHIP. Confirm the program, "
                    "date and reason; a termination for cause is grounds under 42 CFR 455.416(c)."
                ),
                source_layer="LAYER_1",
                severity=EvidenceSeverity.HIGH,
                verified_fact=True,
                fact_key="PRIOR_TERMINATION:DISCLOSED",
                family="AFFILIATION",
                details={"prior_enrolled_npi": app.prior_enrolled_npi}
            ))

        # 1b. An unrecognized category must be classified by a person, never auto-approved
        if self._classify_category(self._normalize_category(app.service_category)) is None:
            verified_facts.append(EvidenceItem(
                code="L1-UNCLASSIFIED-SERVICE-CATEGORY",
                description=(
                    f"Service category '{app.service_category}' has no configured ACA screening tier. "
                    "Reviewer must confirm the tier under 42 CFR 455.450."
                ),
                source_layer="LAYER_1",
                severity=EvidenceSeverity.INFO,  # Data-quality routing only; adds no priority points
                verified_fact=True,
                fact_key="DQ:SERVICE_CATEGORY",
                family="SUBMISSION",
                details={"service_category": app.service_category}
            ))

        # 1c. Sanctions are checked as of the application date, so it must be present and readable.
        # Without one, every sanction record counts as active (fail closed) and a person must check the date.
        if not (app.application_date or "").strip() or is_unreadable_date(app.application_date):
            verified_facts.append(EvidenceItem(
                code="L1-INVALID-APPLICATION-DATE",
                description=(
                    f"Application date '{app.application_date or ''}' is missing or not a readable date. "
                    "Sanction records were checked as if active on any date. Reviewer must confirm the date."
                ),
                source_layer="LAYER_1",
                severity=EvidenceSeverity.INFO,  # Data-quality routing only; adds no priority points
                verified_fact=True,
                fact_key="DQ:APPLICATION_DATE",
                family="SUBMISSION",
                details={"application_date": app.application_date}
            ))

        # 2. Check Direct NPI Exclusions & Prior Enrolled NPI Exclusions
        norm_npi = (app.npi or "").strip().upper()
        npi_seed = self._find_active_seed(self._seeds_by_npi.get(norm_npi), app.application_date)
        if npi_seed:
            statutory_grounds.append(possible_ground(npi_seed, "Applicant NPI"))
            verified_facts.append(EvidenceItem(
                code="L1-SEED-NPI-MATCH",
                description=f"Applicant NPI '{norm_npi}' directly matches active sanction record ({npi_seed.source}: {npi_seed.reason}).",
                source_layer="LAYER_1",
                severity=EvidenceSeverity.CRITICAL,
                verified_fact=True,
                fact_key=npi_seed.sanction_fact_key,
                family="AFFILIATION",
                details={"seed_id": npi_seed.seed_id, "source": npi_seed.source, "reason": npi_seed.reason}
            ))

        if app.prior_enrolled_npi:
            prior_npi = app.prior_enrolled_npi.strip().upper()
            prior_seed = self._find_active_seed(self._seeds_by_npi.get(prior_npi), app.application_date)
            if prior_seed:
                statutory_grounds.append(possible_ground(prior_seed, "Prior enrolled NPI"))
                verified_facts.append(EvidenceItem(
                    code="L1-SEED-PRIOR-NPI-MATCH",
                    description=f"Prior enrolled NPI '{prior_npi}' matches active sanction record ({prior_seed.source}: {prior_seed.reason}).",
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.CRITICAL,
                    verified_fact=True,
                    fact_key=prior_seed.sanction_fact_key,
                    family="AFFILIATION",
                    details={"seed_id": prior_seed.seed_id, "source": prior_seed.source, "reason": prior_seed.reason}
                ))

        # 2b. Rendering and supervising clinicians. Medicaid does not pay for services an excluded
        # person furnishes or directs, so each listed clinician NPI is checked against the sanction records.
        checked_clinicians: Set[str] = set()
        for role, npis in (
            ("Rendering clinician", app.rendering_clinician_npis),
            ("Supervising clinician", app.supervising_clinician_npis),
        ):
            for raw_clin in npis or []:
                clin_npi = (raw_clin or "").strip().upper()
                if not clin_npi or clin_npi in checked_clinicians or clin_npi == norm_npi:
                    continue
                checked_clinicians.add(clin_npi)
                clin_seed = self._find_active_seed(self._seeds_by_npi.get(clin_npi), app.application_date)
                if not clin_seed:
                    continue
                statutory_grounds.append(possible_ground(clin_seed, f"{role} NPI {clin_npi}"))
                verified_facts.append(EvidenceItem(
                    code="L1-SEED-CLINICIAN-NPI-MATCH",
                    description=(
                        f"{role} NPI '{clin_npi}' listed on the application matches an active sanction "
                        f"record ({clin_seed.source}: {clin_seed.reason})."
                    ),
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.CRITICAL,
                    verified_fact=True,
                    fact_key=clin_seed.sanction_fact_key,
                    family="AFFILIATION",
                    details={
                        "clinician_npi": clin_npi, "role": role,
                        "seed_id": clin_seed.seed_id, "source": clin_seed.source, "reason": clin_seed.reason,
                    }
                ))

        # 3. Check Direct TIN Exclusions
        raw_tin = (app.tin or "").strip().upper()
        clean_tin = re.sub(r"\D", "", raw_tin) or raw_tin.replace("-", "")
        tin_seed = self._find_active_seed(self._seeds_by_tin.get(clean_tin), app.application_date)
        if tin_seed:
            statutory_grounds.append(possible_ground(tin_seed, "Tax ID"))
            verified_facts.append(EvidenceItem(
                code="L1-SEED-TIN-MATCH",
                description=f"Applicant TIN matches sanctioned entity ({tin_seed.source}: {tin_seed.reason}).",
                source_layer="LAYER_1",
                severity=EvidenceSeverity.CRITICAL,
                verified_fact=True,
                fact_key=tin_seed.sanction_fact_key,
                family="AFFILIATION",
                details={"seed_id": tin_seed.seed_id, "source": tin_seed.source, "reason": tin_seed.reason}
            ))

        # 4. Check Disclosed Persons (SSN4 + DOB against Seeds & 42 CFR 455.106 criminal convictions)
        for p in app.disclosed_persons:
            key = p.ssn_dob_key.upper()
            person_seed = self._find_active_seed(self._seeds_by_ssn4_dob.get(key), app.application_date)
            if person_seed:
                ground = possible_ground(person_seed, f"Disclosed individual ({p.role})")
                if p.direct_ownership_pct >= self.config.graph.indirect_ownership_threshold:
                    ground += "; 42 CFR 455.416(b) if convicted of a program-related offense in the last 10 years"
                statutory_grounds.append(ground)
                verified_facts.append(EvidenceItem(
                    code="L1-SEED-PERSON-EXCLUDED",
                    description=(
                        f"Disclosed individual '{p.full_name}' ({p.role}) matches sanctioned seed record "
                        f"({person_seed.source}: {person_seed.reason})."
                    ),
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.CRITICAL,
                    verified_fact=True,
                    fact_key=person_seed.sanction_fact_key,
                    family="AFFILIATION",
                    details={"person_name": p.full_name, "role": p.role, "source": person_seed.source}
                ))
            if p.has_criminal_record_disclosed:
                verified_facts.append(EvidenceItem(
                    code="L1-DISCLOSED-CRIMINAL-RECORD",
                    description=(
                        f"Disclosed individual '{p.full_name}' ({p.role}) reported prior criminal conviction "
                        "under 42 CFR 455.106. Adjudication and fingerprint verification required."
                    ),
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.HIGH,
                    verified_fact=True,
                    fact_key=f"CRIMINAL:{p.ssn_dob_key or p.full_name}",
                    family="OWNERSHIP",
                    details={"person_name": p.full_name, "role": p.role}
                ))

        # 5. Check EFT Account Shared with Terminated Provider
        if app.eft_account and app.eft_account.routing_number and app.eft_account.account_number:
            eft_k = app.eft_account.account_key.upper()
            eft_seed = self._find_active_seed(self._seeds_by_eft.get(eft_k), app.application_date)
            if eft_seed:
                statutory_grounds.append(
                    f"Bank account matches a sanctioned provider ({eft_seed.source}) - "
                    "reviewer must establish the applicable ground"
                )
                verified_facts.append(EvidenceItem(
                    code="L1-SEED-EFT-SHARED-TERMINATION",
                    description=(
                        f"EFT bank account '{app.eft_account.routing_number}-*****' matches bank account of a "
                        f"previously terminated provider ({eft_seed.source}: {eft_seed.reason})."
                    ),
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.CRITICAL,
                    verified_fact=True,
                    fact_key=eft_seed.sanction_fact_key,
                    family="AFFILIATION",
                    details={"seed_id": eft_seed.seed_id, "reason": eft_seed.reason}
                ))

        # 6. Phone number in common with a sanctioned entity: a review trigger, not a denial ground
        clean_phone = phone_key(app.phone)
        phone_seed = self._find_active_seed(self._seeds_by_phone.get(clean_phone), app.application_date) if clean_phone else None
        if phone_seed:
            verified_facts.append(EvidenceItem(
                code="L1-SEED-PHONE-MATCH",
                description=(
                    f"Applicant phone number '{app.phone}' matches telephone of a "
                    f"previously sanctioned entity ({phone_seed.source}: {phone_seed.reason})."
                ),
                source_layer="LAYER_1",
                severity=EvidenceSeverity.CRITICAL,
                verified_fact=True,
                fact_key=phone_seed.sanction_fact_key,
                family="AFFILIATION",
                details={"seed_id": phone_seed.seed_id, "source": phone_seed.source, "reason": phone_seed.reason}
            ))

        # 7. Location in common with a sanctioned provider: a review trigger, not a denial ground
        checked_addresses: Set[str] = set()
        for loc in [app.primary_address, *(app.practice_locations or [])]:
            norm_addr = loc.normalized_single_line if loc else ""
            if norm_addr in checked_addresses:
                continue
            checked_addresses.add(norm_addr)
            addr_seed = self._find_active_seed(self._seeds_by_address.get(norm_addr), app.application_date) if norm_addr else None
            if addr_seed:
                verified_facts.append(EvidenceItem(
                    code="L1-SEED-ADDRESS-MATCH",
                    description=(
                        f"Applicant location '{loc.address_line1}' matches address of a "
                        f"previously sanctioned provider ({addr_seed.source}: {addr_seed.reason})."
                    ),
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.CRITICAL,
                    verified_fact=True,
                    fact_key=addr_seed.sanction_fact_key,
                    family="ADDRESS",
                    details={"seed_id": addr_seed.seed_id, "source": addr_seed.source, "reason": addr_seed.reason}
                ))

        # 8. Evaluate Address Rules (Prohibited Address Types) on primary address and secondary locations
        addr_evidence, is_fatal_addr = evaluate_address_rules(
            app.primary_address, app.service_category, config=self.config.address
        )
        verified_facts.extend(addr_evidence)
        if is_fatal_addr:
            statutory_grounds.append(PROHIBITED_LOCATION_GROUND)

        for loc in app.practice_locations:
            loc_ev, loc_fatal = evaluate_address_rules(loc, app.service_category, config=self.config.address)
            verified_facts.extend(loc_ev)
            if loc_fatal and PROHIBITED_LOCATION_GROUND not in statutory_grounds:
                statutory_grounds.append(PROHIBITED_LOCATION_GROUND)

        # 9. Evaluate Indirect Ownership Exclusions
        if indirect_ownership_results:
            for ind_res in indirect_ownership_results:
                if ind_res.meets_5pct_statutory_threshold and ind_res.is_upstream_excluded_seed:
                    seed_node_id = ind_res.seed_node_id or ind_res.upstream_entity_id
                    # A disclosed owner already matched to this record directly has its ground already
                    if any(e.fact_key == sanction_fact_key(seed_node_id) for e in verified_facts):
                        continue
                    statutory_grounds.append(
                        f"42 CFR 455.104 / 455.436 - Sanctioned owner holds {ind_res.effective_indirect_pct:.1%} "
                        "indirect ownership; confirm the exclusion or conviction record"
                    )
                    linked_note = (
                        f" (linked to sanction record '{seed_node_id}')"
                        if seed_node_id != ind_res.upstream_entity_id else ""
                    )
                    verified_facts.append(EvidenceItem(
                        code="L1-INDIRECT-OWNERSHIP-EXCLUDED",
                        description=(
                            f"Sanctioned owner '{ind_res.upstream_entity_id}'{linked_note} holds {ind_res.effective_indirect_pct:.1%} "
                            f"indirect ownership in applicant (statutory threshold >= 5.0%). Reason: {ind_res.seed_reason}."
                        ),
                        source_layer="LAYER_1",
                        severity=EvidenceSeverity.CRITICAL,
                        verified_fact=True,
                        fact_key=sanction_fact_key(seed_node_id),
                        family="OWNERSHIP",
                        details={
                            "upstream_entity": ind_res.upstream_entity_id,
                            "sanction_record": seed_node_id,
                            "indirect_pct": ind_res.effective_indirect_pct,
                            "reason": ind_res.seed_reason
                        }
                    ))

        # 9b. Evaluate Disclosed Parent Organizations
        verified_upstreams = {
            ind.upstream_entity_id.strip().upper()
            for ind in (indirect_ownership_results or [])
        }
        for parent_org in (app.parent_organizations or []):
            p_raw = (parent_org or "").strip()
            if not p_raw:
                continue
            p_norm = p_raw.upper()
            p_digits = re.sub(r"\D", "", p_raw)
            matching_seeds = [
                s for s in self.seeds
                if s.identifier_value.strip().upper() == p_norm
                or (p_digits and s.identifier_type in ("NPI", "TIN") and re.sub(r"\D", "", s.identifier_value) == p_digits)
            ]
            direct_parent_seed = self._find_active_seed(matching_seeds, app.application_date)
            if direct_parent_seed:
                statutory_grounds.append(
                    possible_ground(direct_parent_seed, f"Disclosed parent organization '{p_raw}'")
                )
                verified_facts.append(EvidenceItem(
                    code="L1-DISCLOSED-PARENT-ORG-EXCLUDED",
                    description=(
                        f"Disclosed parent organization '{p_raw}' matches active exclusion/sanction seed "
                        f"({direct_parent_seed.source}: {direct_parent_seed.reason})."
                    ),
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.CRITICAL,
                    verified_fact=True,
                    fact_key=direct_parent_seed.sanction_fact_key,
                    family="OWNERSHIP",
                    details={"parent_organization": p_raw, "seed_id": direct_parent_seed.seed_id}
                ))
            elif p_norm not in verified_upstreams:
                verified_facts.append(EvidenceItem(
                    code="L1-UNVERIFIED-PARENT-ORG",
                    description=(
                        f"Disclosed parent organization '{p_raw}' has no verified indirect ownership chain "
                        "in corporate hierarchy registry. Manual beneficial ownership verification required."
                    ),
                    source_layer="LAYER_1",
                    severity=EvidenceSeverity.MEDIUM,
                    verified_fact=True,
                    fact_key=f"PARENT:{p_norm}",
                    family="OWNERSHIP",
                    details={"parent_organization": p_raw}
                ))

        # 9c. Graph links to sanctioned seeds through people, ownership, bank account, or phone.
        # These require review but are not statutory grounds on their own.
        known_fact_keys = {e.fact_key for e in verified_facts}
        for path in (graph_seed_paths or []):
            if not path.is_verifiable_link or path.fact_key in known_fact_keys:
                continue
            known_fact_keys.add(path.fact_key)
            verified_facts.append(EvidenceItem(
                code="L1-GRAPH-LINK-TO-SANCTIONED-SEED",
                description=(
                    f"Applicant is {path.hops} hop(s) from sanctioned record '{path.target_node_id}' "
                    f"({path.target_seed_source}: {path.target_seed_reason}). Path: {path.path_description}. "
                    "Pattern requires review."
                ),
                source_layer="LAYER_1",
                severity=EvidenceSeverity.HIGH,
                verified_fact=True,
                fact_key=path.fact_key,
                family="AFFILIATION",
                details={"hops": path.hops, "seed_source": path.target_seed_source, "path": path.path_nodes}
            ))

        # 10. Determine Decision Status (Pending human adjudicative confirmation)
        if len(statutory_grounds) > 0:
            status = DecisionStatus.GROUNDS_PENDING_HUMAN_DECISION
            can_auto = False
        elif tier in ("HIGH", "MODERATE") or len(verified_facts) > 0:
            status = DecisionStatus.REVIEW_REQUIRED
            can_auto = False
        else:
            status = DecisionStatus.AUTO_APPROVE_ELIGIBLE
            can_auto = True

        return Layer1Decision(
            application_id=app.application_id,
            status=status,
            assigned_aca_risk_tier=tier,
            screening_actions_required=screening_actions,
            statutory_grounds=statutory_grounds,
            verified_facts=verified_facts,
            can_auto_approve=can_auto
        )
