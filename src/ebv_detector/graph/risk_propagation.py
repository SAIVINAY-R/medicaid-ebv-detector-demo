"""Personalized PageRank (PPR) Seed Risk Propagation Engine.

Propagates risk scores from known-bad seeds (LEIE, SAM, terminations, CAF suspensions)
through the relationship network. Nodes closely linked or topologically proximate to bad seeds
accumulate high PageRank mass, providing an advisory proximity score.
"""

from collections import defaultdict
import math
from typing import Dict, List, Optional, Set

from .schema import NodeType
from .store import GraphStore
from .supernodes import SupernodeManager


class SeedRiskPropagator:
    """Computes Personalized PageRank starting strictly from known-bad seeds."""

    def __init__(
        self,
        store: GraphStore,
        supernode_mgr: Optional[SupernodeManager] = None,
        restart_prob: float = 0.15,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
        score_floor: float = 1e-3
    ):
        self.store = store
        self.supernode_mgr = supernode_mgr or SupernodeManager(store)
        self.restart_prob = restart_prob
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.score_floor = score_floor

    def compute_personalized_pagerank(self, as_of_date: Optional[str] = None) -> Dict[str, float]:
        """Execute Personalized PageRank power iteration localized to seed nodes.

        Each seed starts with one unit of mass of its own, so a node's value is the sum of its proximity
        to each seed. Adding sanction records elsewhere in the graph does not change it. (Sharing one
        unit among all seeds would shrink every value as the sanction list grows.)

        With as_of_date, only sanctions and relationships in force on that date count.
        
        Returns:
            Dict[node_id, ppr_risk_score]
        """
        all_nodes = self.store.get_all_nodes()
        if not all_nodes:
            return {}

        seed_nodes = [s for s in self.store.get_all_seeds() if s.is_seed_active_on(as_of_date)]
        if not seed_nodes:
            # If no sanction is in force, no risk propagates
            return {nid: 0.0 for nid in all_nodes}

        seed_ids = {s.node_id for s in seed_nodes}
        restart_vector: Dict[str, float] = {nid: (1.0 if nid in seed_ids else 0.0) for nid in all_nodes}

        # Hubs (busy shared addresses, registered agents, vendor devices) as of the same date
        supernodes = self.supernode_mgr.scan_for_supernodes(as_of_date)
        hub_pass_through = self.supernode_mgr.damping_factor

        edge_type_weights = {
            "DIRECT_OWNERSHIP": 1.5,
            "LINKED_SEED": 1.5,
            "USES_EFT": 1.2,
            "MANAGING_EMPLOYEE": 1.2,
            "AUTHORIZED_OFFICIAL": 1.0,
            "USES_ADDRESS": 0.7,
            "CLINICIAN": 0.7,
            "USES_PHONE": 0.5,
            "USES_EMAIL": 0.4,
            "SUBMITTED_FROM": 0.4,
        }

        # Build adjacency graph with edge-type-calibrated weights. Hubs are handled in the walk below,
        # not by scaling their edges: scaling every edge of a hub by the same factor cancels out once
        # the edges are turned into shares of 1, so it would change nothing.
        adj: Dict[str, Dict[str, float]] = defaultdict(dict)
        with self.store.lock:
            cur = self.store.conn.cursor()
            # One edge per relationship: the same link filed again with a new date is not a stronger link
            cur.execute("""
                SELECT source_id, target_id, edge_type, MAX(weight) AS weight
                FROM graph_edges
                WHERE ? IS NULL OR (effective_start <= ? AND (effective_end IS NULL OR effective_end >= ?))
                GROUP BY source_id, target_id, edge_type
            """, (as_of_date, as_of_date, as_of_date))
            for r in cur.fetchall():
                u, v, base_w = r["source_id"], r["target_id"], r["weight"]
                if u == v:
                    continue
                type_mult = edge_type_weights.get(r["edge_type"], 1.0)
                eff_w = base_w * type_mult
                adj[u][v] = adj[u].get(v, 0.0) + eff_w
                adj[v][u] = adj[v].get(u, 0.0) + eff_w

        # Compute out-degree total weights for transition probability
        out_weight_sum: Dict[str, float] = {}
        for nid in all_nodes:
            out_weight_sum[nid] = sum(adj[nid].values())

        # Initialize probability vector p with restart vector
        p: Dict[str, float] = restart_vector.copy()

        # Power iteration
        for _ in range(self.max_iterations):
            p_next: Dict[str, float] = defaultdict(float)

            # Distribute mass from neighbors
            for u in all_nodes:
                p_u = p[u]
                if p_u <= 0.0:
                    continue
                deg = out_weight_sum.get(u, 0.0)
                if deg > 0.0:
                    # A hub passes on only damping_factor of what reaches it; the rest is absorbed, so
                    # risk does not spread from one provider to everyone sharing a busy address
                    walk_mass = (1.0 - self.restart_prob) * p_u
                    if u in supernodes:
                        walk_mass *= hub_pass_through
                    for v, w in adj[u].items():
                        p_next[v] += walk_mass * (w / deg)
                else:
                    # Only a seed with no links can hold mass here; it keeps it, so that unlinked
                    # seeds never add to the mass of linked ones
                    p_next[u] += (1.0 - self.restart_prob) * p_u

            # Add restart component
            for nid in all_nodes:
                p_next[nid] += self.restart_prob * restart_vector[nid]

            # Check convergence per node, which does not depend on the number of seeds or nodes
            max_diff = max(abs(p_next[nid] - p[nid]) for nid in all_nodes)
            p = p_next
            if max_diff < self.tolerance:
                break

        return dict(p)

    def get_risk_score(self, node_id: str, ppr_scores: Optional[Dict[str, float]] = None) -> float:
        """Map a node's PageRank value to 0.0 - 1.0 on a log scale: score_floor and below is 0, one unit is 1.

        In a large connected network every provider is faintly linked to some sanction. The floor keeps
        that background out, leaving links up to about six hops.
        """
        scores = self.compute_personalized_pagerank() if ppr_scores is None else ppr_scores
        raw_val = scores.get(node_id, 0.0)
        if raw_val <= self.score_floor:
            return 0.0
        return round(min(1.0, 1.0 - math.log10(raw_val) / math.log10(self.score_floor)), 4)

    def get_percentile_risk(self, node_id: str, ppr_scores: Optional[Dict[str, float]] = None) -> float:
        """Compute empirical percentile rank [0.0, 1.0] of node_id among non-seed graph nodes."""
        scores = self.compute_personalized_pagerank() if ppr_scores is None else ppr_scores
        target_val = scores.get(node_id, 0.0)
        if target_val <= 0.0:
            return 0.0
        with self.store.lock:
            cur = self.store.conn.cursor()
            cur.execute("SELECT node_id FROM graph_nodes WHERE is_seed = 0")
            non_seed_ids = [r["node_id"] for r in cur.fetchall()]
        if not non_seed_ids:
            return 0.0
        below = sum(1 for nid in non_seed_ids if scores.get(nid, 0.0) < target_val)
        return round(below / len(non_seed_ids), 4)

