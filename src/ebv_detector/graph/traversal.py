"""Recursive CTE Path Traversal and Indirect Ownership Engine.

Implements:
- 2-3 hop recursive CTE path queries from applicant to known-bad seeds
- Bidirectional relationship traversal (shared address, phone, EFT, clinician)
- Indirect Ownership multiplication down corporate holding trees (42 CFR 455.104)
- Verification of 5%+ indirect ownership statutory threshold
"""

from collections import defaultdict
from dataclasses import dataclass, field
import sqlite3
from typing import Dict, List, Optional, Set, Tuple

from ..models.entities import sanction_fact_key
from .schema import EdgeType, NodeType
from .store import GraphStore


# Node types too widely shared (buildings, staffing clinicians, vendor devices/emails) for a path
# through them to count as a Layer 1 fact. They still contribute to the advisory score.
WEAK_LINK_PREFIXES = ("ADDR-", "CLINICIAN-", "DEV-", "EMAIL-")


@dataclass
class PathResult:
    """Represents a discovered relationship path between two nodes."""
    start_node_id: str
    target_node_id: str
    hops: int
    path_nodes: List[str]
    path_description: str
    is_seed_path: bool = False
    target_seed_source: Optional[str] = None
    target_seed_reason: Optional[str] = None

    @property
    def is_verifiable_link(self) -> bool:
        """True when every intermediate node is a person, organization/provider, bank account, or phone."""
        return not any(n.startswith(WEAK_LINK_PREFIXES) for n in self.path_nodes[1:-1])

    @property
    def fact_key(self) -> str:
        """Fact key of the sanction record the path leads to.

        Shared with the direct Layer 1 match and the ownership chain on the same record, so one
        sanction is counted once in the score however many routes lead to it.
        """
        return sanction_fact_key(self.target_node_id)


@dataclass
class IndirectOwnershipResult:
    """Result of indirect ownership calculation."""
    upstream_entity_id: str
    downstream_provider_id: str
    effective_indirect_pct: float     # e.g. 0.48 = 48%
    meets_5pct_statutory_threshold: bool
    is_upstream_excluded_seed: bool
    seed_reason: Optional[str] = None
    # The sanction record that makes the owner excluded: the owner's own node, or the record its
    # person or company is linked to (for example an excluded owner's SSN/DOB or a company's tax ID)
    seed_node_id: Optional[str] = None
    ownership_paths: List[List[Tuple[str, float]]] = field(default_factory=list)


class GraphTraversalEngine:
    """Executes CTE queries and indirect ownership analysis against GraphStore."""

    def __init__(self, store: GraphStore, max_hops: int = 3, ownership_threshold: float = 0.05):
        self.store = store
        self.max_hops = max_hops
        self.ownership_threshold = ownership_threshold

    def find_paths_to_seeds(
        self, start_node_id: str, as_of_date: Optional[str] = None, verifiable_only: bool = False
    ) -> List[PathResult]:
        """Find the shortest path from start_node_id to each known-bad seed within max_hops.

        With verifiable_only, paths through weak links are skipped before the shortest is chosen, so a
        shared address cannot hide a shared owner leading to the same seed.
        """
        with self.store.lock:
            cur = self.store.conn.cursor()
            
            # SQLite recursive CTE traversing undirected edges up to max_hops with delimiter-safe cycle check
            # and optional point-in-time date filtering.
            query = """
            WITH RECURSIVE traversal_cte(current_id, path_str, hops) AS (
                -- Base case
                SELECT ?, ?, 0
                
                UNION ALL
                
                -- Outgoing edges
                SELECT e.target_id, t.path_str || '->' || e.target_id, t.hops + 1
                FROM traversal_cte t
                JOIN graph_edges e ON t.current_id = e.source_id
                WHERE t.hops < ?
                  AND instr('->' || t.path_str || '->', '->' || e.target_id || '->') = 0
                  AND (? IS NULL OR (e.effective_start <= ? AND (e.effective_end IS NULL OR e.effective_end >= ?)))
                
                UNION ALL
                
                -- Incoming edges
                SELECT e.source_id, t.path_str || '->' || e.source_id, t.hops + 1
                FROM traversal_cte t
                JOIN graph_edges e ON t.current_id = e.target_id
                WHERE t.hops < ?
                  AND instr('->' || t.path_str || '->', '->' || e.source_id || '->') = 0
                  AND (? IS NULL OR (e.effective_start <= ? AND (e.effective_end IS NULL OR e.effective_end >= ?)))
            )
            SELECT 
                t.current_id,
                t.path_str,
                t.hops,
                n.is_seed,
                n.seed_source,
                n.label
            FROM traversal_cte t
            JOIN graph_nodes n ON t.current_id = n.node_id
            WHERE n.is_seed = 1 AND t.current_id != ?
            ORDER BY t.hops ASC;
            """
            
            params = (
                start_node_id, start_node_id,
                self.max_hops, as_of_date, as_of_date, as_of_date,
                self.max_hops, as_of_date, as_of_date, as_of_date,
                start_node_id
            )
            cur.execute(query, params)
            rows = cur.fetchall()
        
        results = []
        seen_targets: Set[str] = set()
        
        for r in rows:
            target_id = r["current_id"]
            if target_id in seen_targets:
                continue

            seed_node = self.store.get_node(target_id)
            if not seed_node or not seed_node.is_seed_active_on(as_of_date):
                continue

            node_seq = r["path_str"].split("->")
            reason = seed_node.attributes.get("reason") if seed_node else None

            path = PathResult(
                start_node_id=start_node_id,
                target_node_id=target_id,
                hops=r["hops"],
                path_nodes=node_seq,
                path_description="",
                is_seed_path=True,
                target_seed_source=r["seed_source"],
                target_seed_reason=reason
            )
            if verifiable_only and not path.is_verifiable_link:
                continue

            seen_targets.add(target_id)
            path.path_description = self._format_path_description(node_seq)
            results.append(path)
            
        return results

    def _format_path_description(self, node_ids: List[str]) -> str:
        """Create human-readable chain of hops."""
        labels = []
        for nid in node_ids:
            node = self.store.get_node(nid)
            label = f"{node.node_type.value}:{node.label}" if node else nid
            labels.append(label)
        return " -> ".join(labels)

    def _active_sanction_for(self, entity_id: str, as_of_date: Optional[str]):
        """The sanction record in force for an owner, or None.

        The owner's own node may be the record (a holding company listed by its ID). More often the
        owner is a person or company node linked to a record: a person by SSN/DOB, a company by tax ID
        or NPI. Both count, so an excluded owner is found however they are identified.
        """
        node = self.store.get_node(entity_id)
        if node is not None and node.is_seed_active_on(as_of_date):
            return node
        with self.store.lock:
            cur = self.store.conn.cursor()
            cur.execute("""
                SELECT CASE WHEN source_id = ? THEN target_id ELSE source_id END AS other_id
                FROM graph_edges
                WHERE edge_type = 'LINKED_SEED' AND (source_id = ? OR target_id = ?)
                  AND (? IS NULL OR (effective_start <= ? AND (effective_end IS NULL OR effective_end >= ?)))
                ORDER BY other_id
            """, (entity_id, entity_id, entity_id, as_of_date, as_of_date, as_of_date))
            linked_ids = [r["other_id"] for r in cur.fetchall()]
        for other_id in linked_ids:
            other = self.store.get_node(other_id)
            if other is not None and other.is_seed and other.is_seed_active_on(as_of_date):
                return other
        return None

    def calculate_indirect_ownership(
        self, target_provider_id: str, as_of_date: Optional[str] = None
    ) -> List[IndirectOwnershipResult]:
        """Calculate indirect ownership for target_provider_id along ownership chains.
        
        Multiplies ownership percentages along directed ownership chains:
        (e.g., Parent owns 80% of Child, Grandparent owns 60% of Parent -> Grandparent has 48% indirect ownership).
        Checks against 5% statutory threshold (42 CFR 455.104).
        """
        with self.store.lock:
            cur = self.store.conn.cursor()
            
            # Recursive CTE tracking incoming ownership chains and multiplying percentages
            query = """
            WITH RECURSIVE ranked_stakes AS (
                SELECT source_id, target_id, ownership_percentage, effective_end,
                       ROW_NUMBER() OVER (
                           PARTITION BY source_id, target_id ORDER BY effective_start DESC, edge_id DESC
                       ) AS recency
                FROM graph_edges
                WHERE edge_type = 'DIRECT_OWNERSHIP'
                  AND (? IS NULL OR effective_start <= ?)
            ),
            -- One current stake per owner and company: the latest report that has started replaces every
            -- earlier one. If that latest report has ended, the owner holds nothing on the date; an older
            -- open-ended report it replaced never comes back.
            stakes AS (
                SELECT source_id, target_id, ownership_percentage
                FROM ranked_stakes
                WHERE recency = 1 AND ownership_percentage > 0.0
                  AND (? IS NULL OR effective_end IS NULL OR effective_end >= ?)
            ),
            ownership_cte(upstream_id, downstream_id, cumulative_pct, depth, path_str) AS (
                -- Base step: direct parents of target provider
                SELECT 
                    source_id AS upstream_id,
                    target_id AS downstream_id,
                    ownership_percentage AS cumulative_pct,
                    1 AS depth,
                    source_id || '->' || target_id AS path_str
                FROM stakes
                WHERE target_id = ?

                UNION ALL
                
                -- Recursive step: parents of upstream entities
                SELECT 
                    e.source_id AS upstream_id,
                    o.downstream_id AS downstream_id,
                    o.cumulative_pct * e.ownership_percentage AS cumulative_pct,
                    o.depth + 1 AS depth,
                    e.source_id || '->' || o.path_str AS path_str
                FROM ownership_cte o
                JOIN stakes e ON o.upstream_id = e.target_id
                WHERE o.depth < 5
                  AND instr('->' || o.path_str || '->', '->' || e.source_id || '->') = 0
            )
            SELECT upstream_id, cumulative_pct, path_str, depth
            FROM ownership_cte
            ORDER BY depth ASC;
            """
            
            params = (
                as_of_date, as_of_date,
                as_of_date, as_of_date,
                target_provider_id,
            )
            cur.execute(query, params)
            rows = cur.fetchall()
            
            # Aggregate cumulative percentages per upstream entity (in case of multiple paths)
            entity_totals: Dict[str, float] = defaultdict(float)
            entity_paths: Dict[str, List[List[Tuple[str, float]]]] = defaultdict(list)
            
            for r in rows:
                upstream_id = r["upstream_id"]
                pct = r["cumulative_pct"]
                entity_totals[upstream_id] += pct
                path_nodes = r["path_str"].split("->")
                entity_paths[upstream_id].append([(nid, pct) for nid in path_nodes])
                
            results = []
            for upstream_id, total_pct in entity_totals.items():
                seed_node = self._active_sanction_for(upstream_id, as_of_date)
                is_seed = seed_node is not None
                seed_reason = seed_node.attributes.get("reason") if seed_node else None
                
                # Statutory threshold: 5% (0.05). Compare the exact share; rounding 4.996% to 5% would
                # wrongly turn a review into possible grounds. The tiny tolerance absorbs float error only.
                meets_5pct = total_pct >= self.ownership_threshold - 1e-9
                clamped_pct = min(1.0, round(total_pct, 4))
                
                results.append(IndirectOwnershipResult(
                    upstream_entity_id=upstream_id,
                    downstream_provider_id=target_provider_id,
                    effective_indirect_pct=clamped_pct,
                    meets_5pct_statutory_threshold=meets_5pct,
                    is_upstream_excluded_seed=is_seed,
                    seed_reason=seed_reason,
                    ownership_paths=entity_paths[upstream_id],
                    seed_node_id=seed_node.node_id if seed_node else None,
                ))
                
            return sorted(results, key=lambda x: x.effective_indirect_pct, reverse=True)
