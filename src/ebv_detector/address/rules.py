"""Address Risk & Prohibited Address Type Rules.

Evaluates USPS CASS/DPV/CMRA hygiene indicators against Medicaid policy:
- State address policy: prohibits CMRA, PO Box, Virtual Mailbox, and PMB for facility providers
- Facility vs. Residential Check: Facility-based services (Adult Day, Psych Rehab, Sober Living, ABA Clinic)
  cannot legitimately operate from residential delivery locations (RDI = RESIDENTIAL)
- Vacancy Flag: USPS-reported vacant addresses trigger verification
"""

from typing import List, Optional, Tuple

from ..config import AddressConfig
from ..models.categories import category_has_any
from ..models.entities import AddressRecord
from ..models.results import EvidenceItem, EvidenceSeverity


def evaluate_address_rules(
    address: Optional[AddressRecord],
    service_category: str,
    config: Optional[AddressConfig] = None
) -> Tuple[List[EvidenceItem], bool]:
    """Evaluate address hygiene, USPS indicators, and prohibited address types.
    
    Returns:
        (evidence_items, is_fatal_prohibition)
    """
    if not address:
        item = EvidenceItem(
            code="L1-ADDR-MISSING",
            description="Primary practice location address is missing from application disclosures.",
            source_layer="LAYER_1",
            severity=EvidenceSeverity.CRITICAL,
            verified_fact=True,
            fact_key="ADDR:MISSING",
            family="ADDRESS",
            details={"service_category": service_category}
        )
        return [item], True

    cfg = config or AddressConfig()
    evidence: List[EvidenceItem] = []
    is_fatal = False

    # 1. Prohibited Address Types under State address policy. CMRA, PO Box, virtual mailbox and PMB are
    # one reason (a mailbox, not a place of business), so they share one fact key and count once.
    # Each other reason below has its own key, so a mailbox at a crowded address counts twice.
    norm_addr = address.normalized_single_line
    if address.is_cmra:
        evidence.append(EvidenceItem(
            code="L1-ADDR-CMRA-PROHIBITED",
            description="Address is a Commercial Mail Receiving Agency (CMRA / Mailbox Store), prohibited under State address policy.",
            source_layer="LAYER_1",
            severity=EvidenceSeverity.CRITICAL,
            verified_fact=True,
            fact_key=f"ADDR:{norm_addr}:MAILBOX",
            family="ADDRESS",
            details={"address": norm_addr}
        ))
        is_fatal = True

    if address.is_po_box:
        evidence.append(EvidenceItem(
            code="L1-ADDR-POBOX-PROHIBITED",
            description="Address is a PO Box, prohibited as a service location under State address policy.",
            source_layer="LAYER_1",
            severity=EvidenceSeverity.CRITICAL,
            verified_fact=True,
            fact_key=f"ADDR:{norm_addr}:MAILBOX",
            family="ADDRESS",
            details={"address": norm_addr}
        ))
        is_fatal = True

    if address.is_virtual_mailbox or address.is_pmb:
        evidence.append(EvidenceItem(
            code="L1-ADDR-VIRTUAL-PROHIBITED",
            description="Address is identified as a Virtual Mailbox or Private Mailbox (PMB).",
            source_layer="LAYER_1",
            severity=EvidenceSeverity.HIGH,
            verified_fact=True,
            fact_key=f"ADDR:{norm_addr}:MAILBOX",
            family="ADDRESS",
            details={"address": norm_addr}
        ))
        is_fatal = True

    # 2. Facility Service at Residential Address
    is_facility = category_has_any(service_category, cfg.facility_service_types)
    if is_facility and address.rdi.upper() == "RESIDENTIAL":
        evidence.append(EvidenceItem(
            code="L1-ADDR-FACILITY-RESIDENTIAL-MISMATCH",
            description=(
                f"Facility-based service category '{service_category}' declared at a residential address (RDI=RESIDENTIAL). "
                "Unannounced site visit required."
            ),
            source_layer="LAYER_1",
            severity=EvidenceSeverity.CRITICAL,
            verified_fact=True,
            fact_key=f"ADDR:{norm_addr}:FACILITY_RESIDENTIAL",
            family="ADDRESS",
            details={"service_category": service_category, "rdi": address.rdi}
        ))
        is_fatal = True

    # 3. USPS Vacancy
    if address.is_vacant:
        evidence.append(EvidenceItem(
            code="ADDR-USPS-VACANT",
            description="USPS delivery records report the location as currently vacant.",
            source_layer="ADDRESS",
            severity=EvidenceSeverity.HIGH,
            verified_fact=True,
            fact_key=f"ADDR:{norm_addr}:VACANT",
            family="ADDRESS",
            details={"address": norm_addr}
        ))

    # 4. Delivery Point Validation (DPV) Failure
    if not address.dpv_valid:
        evidence.append(EvidenceItem(
            code="ADDR-DPV-INVALID",
            description="Address failed USPS Delivery Point Validation (DPV confirmed = False).",
            source_layer="ADDRESS",
            severity=EvidenceSeverity.MEDIUM,
            verified_fact=True,
            fact_key=f"ADDR:{norm_addr}:DPV",
            family="ADDRESS",
            details={"address": norm_addr}
        ))

    return evidence, is_fatal

