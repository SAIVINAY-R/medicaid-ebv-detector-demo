"""Address Co-Location Clustering with Allowlist Suppression.

Identifies high-density address co-location (e.g., 5+ unrelated provider entities at same suite),
while exempting legitimate multi-provider healthcare institutions via an allowlist
(FQHCs, Community Health Centers, Academic Medical Centers, Tribal Health Centers).
"""

import re
from typing import Dict, List, Optional

from ..config import AddressConfig
from ..models.entities import ProviderApplication
from ..models.results import EvidenceItem, EvidenceSeverity


class AddressClusterEngine:
    """Monitors co-location density across applications."""

    def __init__(self, config: Optional[AddressConfig] = None):
        self.config = config or AddressConfig()
        # canonical address -> {provider key: latest application at that address}
        self._address_registry: Dict[str, Dict[str, ProviderApplication]] = {}
        # provider key -> its current canonical address
        self._current_address: Dict[str, str] = {}

    @staticmethod
    def _provider_key(app: ProviderApplication) -> str:
        return (app.npi or "").strip() or app.application_id

    @classmethod
    def _organization_key(cls, app: ProviderApplication) -> str:
        """Sites under one tax ID are one organization."""
        tin = re.sub(r"\D", "", app.tin or "")
        return f"TIN:{tin}" if tin else f"NPI:{cls._provider_key(app)}"

    def register_provider(self, app: ProviderApplication) -> List[str]:
        """Record a provider's current primary location, replacing any earlier one.

        Returns the application IDs still registered at the address the provider just left (empty when
        it did not move). Their density count has dropped, so they should be scored again.
        """
        key = self._provider_key(app)
        previous = self._current_address.pop(key, None)
        if previous is not None:
            self._address_registry[previous].pop(key, None)

        addr_key = app.primary_address.normalized_single_line if app.primary_address else ""
        if addr_key:
            self._address_registry.setdefault(addr_key, {})[key] = app
            self._current_address[key] = addr_key

        if previous is None or previous == addr_key:
            return []
        return sorted(other.application_id for other in self._address_registry.get(previous, {}).values())

    def evaluate_density(self, app: ProviderApplication) -> List[EvidenceItem]:
        """Check if application location exceeds unrelated provider density threshold."""
        if not app.primary_address:
            return []

        addr = app.primary_address
        addr_key = addr.normalized_single_line
        
        # 1. Check Allowlist: FQHC, CHC, Hospital Campus, etc.
        fac_type = (addr.facility_type or "").upper()
        if fac_type in self.config.allowlisted_facility_types:
            return [EvidenceItem(
                code="ADDR-ALLOWLIST-EXEMPT",
                description=f"Address recognized as accredited multi-provider facility ({fac_type}); density check exempt.",
                source_layer="ADDRESS",
                severity=EvidenceSeverity.INFO,
                verified_fact=True,
                details={"facility_type": fac_type, "address": addr_key}
            )]

        # 2. Count distinct unrelated organizations at this address
        if not addr_key:
            return []
        own_key = self._provider_key(app)
        own_org = self._organization_key(app)
        others = [
            other for key, other in self._address_registry.get(addr_key, {}).items()
            if key != own_key and self._organization_key(other) != own_org
        ]
        density_count = len({self._organization_key(o) for o in others}) + 1

        if density_count >= self.config.unrelated_provider_density_threshold:
            return [EvidenceItem(
                code="ADDR-HIGH-DENSITY-CLUSTER",
                description=(
                    f"Address has {density_count} unrelated provider organizations registered (threshold is "
                    f"{self.config.unrelated_provider_density_threshold}). Potential virtual office or shell cluster."
                ),
                source_layer="ADDRESS",
                severity=EvidenceSeverity.HIGH,
                verified_fact=False,
                fact_key=f"ADDR:{addr_key}:DENSITY",
                family="ADDRESS",
                details={
                    "address": addr_key,
                    "provider_count": density_count,
                    "co_located_npis": sorted({o.npi for o in others if o.npi}),
                    # Earlier arrivals looked unremarkable when they applied; re-score them now
                    "linked_applications": sorted({o.application_id for o in others}),
                }
            )]

        return []

