"""Graph Node and Edge schema definitions with temporal validity for Relationship Graph."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from ..models.dates import period_covers


class NodeType(str, Enum):
    PROVIDER = "PROVIDER"
    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    ADDRESS = "ADDRESS"
    EFT_ACCOUNT = "EFT_ACCOUNT"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    DEVICE = "DEVICE"
    SEED = "SEED"


class EdgeType(str, Enum):
    DIRECT_OWNERSHIP = "DIRECT_OWNERSHIP"     # Person or Org owns Child Org (carries ownership_pct)
    MANAGING_EMPLOYEE = "MANAGING_EMPLOYEE"   # Person manages Provider
    AUTHORIZED_OFFICIAL = "AUTHORIZED_OFFICIAL"
    CLINICIAN = "CLINICIAN"                   # Rendering or supervising clinician
    USES_ADDRESS = "USES_ADDRESS"
    USES_EFT = "USES_EFT"
    USES_PHONE = "USES_PHONE"
    USES_EMAIL = "USES_EMAIL"
    SUBMITTED_FROM = "SUBMITTED_FROM"         # Device ID or IP
    LINKED_SEED = "LINKED_SEED"               # Directly linked to an exclusion / CAF seed


@dataclass
class GraphNode:
    """A node in the relationship intelligence graph."""
    node_id: str
    node_type: NodeType
    label: str
    is_seed: bool = False
    seed_source: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def is_seed_active_on(self, as_of_date: Optional[str]) -> bool:
        """True when this is a seed with a sanction in force on the date (any date when None)."""
        if not self.is_seed:
            return False
        if not as_of_date:
            return True
        # One identifier can carry several sanction records, for example an expired and a current one
        periods = self.attributes.get("sanction_periods") or [
            (self.attributes.get("effective_date"), self.attributes.get("end_date"))
        ]
        return any(period_covers(start, end, as_of_date) for start, end in periods)


@dataclass
class GraphEdge:
    """A directed, weighted, temporally bounded edge in the relationship graph."""
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    ownership_percentage: float = 0.0 # Used for indirect ownership calculation
    effective_start: str = "2020-01-01"
    effective_end: Optional[str] = None

