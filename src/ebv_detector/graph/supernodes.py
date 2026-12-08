"""Supernode Detection and Damping Engine.

Mitigates artificial false positives caused by high-degree legitimate entities:
- Commercial registered agent services (e.g., CT Corporation, CSC)
- Academic medical centers / large hospital campuses (thousands of affiliated clinicians)
- Shared email provider domains (e.g., matching @gmail.com domain instead of full email)
- Centralized billing/management organizations

PageRank lets a hub pass on only damping_factor of the risk that reaches it, so one sanctioned
provider at a busy address does not raise the score of everyone else there.
"""

from typing import Dict, List, Optional, Set

from .schema import NodeType
from .store import GraphStore


class SupernodeManager:
    """Detects and adjusts graph weights for high-degree supernodes."""

    def __init__(self, store: GraphStore, degree_threshold: int = 30, damping_factor: float = 0.1):
        self.store = store
        self.degree_threshold = degree_threshold
        self.damping_factor = damping_factor
        self._supernodes: Set[str] = set()

    def scan_for_supernodes(self, as_of_date: Optional[str] = None) -> Set[str]:
        """Identify nodes linked to at least degree_threshold distinct neighbors.

        Neighbors are counted once each, so the same link filed again with a new date does not make a
        node look busier. With as_of_date, only links in force on that date count.
        """
        with self.store.lock:
            cur = self.store.conn.cursor()
            cur.execute("""
                WITH active AS (
                    SELECT source_id, target_id FROM graph_edges
                    WHERE source_id <> target_id
                      AND (? IS NULL OR (effective_start <= ? AND (effective_end IS NULL OR effective_end >= ?)))
                )
                SELECT node_id FROM (
                    SELECT source_id AS node_id, target_id AS neighbor_id FROM active
                    UNION
                    SELECT target_id AS node_id, source_id AS neighbor_id FROM active
                )
                GROUP BY node_id
                HAVING COUNT(DISTINCT neighbor_id) >= ?
            """, (as_of_date, as_of_date, as_of_date, self.degree_threshold))

            self._supernodes = {r[0] for r in cur.fetchall()}
            return self._supernodes

    def is_supernode(self, node_id: str, as_of_date: Optional[str] = None) -> bool:
        """True when the node has at least degree_threshold distinct neighbors (as of the date, if given)."""
        return node_id in self.scan_for_supernodes(as_of_date)

