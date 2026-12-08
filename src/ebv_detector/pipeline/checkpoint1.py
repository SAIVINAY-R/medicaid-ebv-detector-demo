"""Checkpoint 1 Enrollment & Maintenance Pipeline.

Integrates:
- Fellegi-Sunter Entity Resolution & Near-Match Queue
- Address Hygiene, Prohibited Address Types, and Density Clustering
- Relationship Graph Recursive CTE, Indirect Ownership, and Seed Risk Propagation
- Submission Velocity and MinHash Template Detection
- Layer 1 Deterministic Screening Gate (42 CFR 455.416, 455.436 & 455.450)
- Layer 2 Assistive Scorer & Reviewer Evidence Panel
- Tamper-evident audit logging
"""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from ..address.clustering import AddressClusterEngine
from ..anomaly.application import ApplicationVelocityTracker
from ..anomaly.template import MinHashTemplateDetector
from ..config import SystemConfig
from ..entity_resolution.comparators import phone_key
from ..entity_resolution.fellegi_sunter import FellegiSunterResolver
from ..entity_resolution.near_match_queue import AdjudicationAction, NearMatchQueue
from ..graph.risk_propagation import SeedRiskPropagator
from ..graph.schema import EdgeType, GraphEdge, GraphNode, NodeType
from ..graph.store import GraphStore
from ..graph.supernodes import SupernodeManager
from ..graph.traversal import GraphTraversalEngine, IndirectOwnershipResult, PathResult
from ..models.address_format import canonical_address
from ..models.dates import parse_date
from ..models.entities import OwnershipEdge, ProviderApplication, SeedRecord
from ..models.results import (
    AdvisoryScore, AuditRecord, DecisionStatus, EvidenceItem, EvidenceSeverity, Layer1Decision,
)
from .audit import WormAuditLogger
from .layer1_rules import Layer1RulesEngine
from .layer2_advisory import Layer2AdvisoryEngine


@dataclass
class Checkpoint1EvaluationPackage:
    """Complete unified output of Checkpoint 1 processing."""
    application_id: str
    layer1_decision: Layer1Decision
    advisory_score: AdvisoryScore
    audit_record: AuditRecord
    graph_paths_to_seeds: List[PathResult] = field(default_factory=list)
    indirect_ownership: List[IndirectOwnershipResult] = field(default_factory=list)
    near_matches: List[Any] = field(default_factory=list)


class Checkpoint1Pipeline:
    """Full-featured enrollment checkpoint engine."""

    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        seeds: Optional[List[SeedRecord]] = None
    ):
        self.config = config or SystemConfig()
        self.seeds = seeds or []
        
        # Subsystems
        self.graph_store = GraphStore(db_path=self.config.graph.sqlite_db_path)
        self.supernode_mgr = SupernodeManager(
            self.graph_store,
            degree_threshold=self.config.graph.supernode_degree_threshold,
            damping_factor=self.config.graph.supernode_damping_factor
        )
        self.graph_traversal = GraphTraversalEngine(
            self.graph_store,
            max_hops=self.config.graph.max_traversal_hops,
            ownership_threshold=self.config.graph.indirect_ownership_threshold,
        )
        self.seed_propagator = SeedRiskPropagator(
            self.graph_store,
            self.supernode_mgr,
            restart_prob=self.config.graph.ppr_restart_prob,
            max_iterations=self.config.graph.ppr_max_iterations,
            tolerance=self.config.graph.ppr_tolerance,
            score_floor=self.config.graph.ppr_score_floor
        )
        
        self.resolver = FellegiSunterResolver(self.config.entity_resolution)
        self.near_match_queue = NearMatchQueue()
        self.address_cluster_engine = AddressClusterEngine(self.config.address)
        self.velocity_tracker = ApplicationVelocityTracker(self.config.anomaly)
        self.template_detector = MinHashTemplateDetector(self.config.anomaly)
        
        self.layer1_engine = Layer1RulesEngine(self.seeds, self.config)
        self.layer2_engine = Layer2AdvisoryEngine(self.config)
        self.audit_logger = WormAuditLogger(self.config.model_version, config=self.config)
        
        # Internal application cohort and stateful indices
        self._application_cohort: List[ProviderApplication] = []
        self._latest_apps: Dict[str, ProviderApplication] = {}
        self._latest_evaluations: Dict[str, Checkpoint1EvaluationPackage] = {}
        self._clinician_orgs: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self._snapshot_seq: int = 0
        # provider NPI -> (date of its newest filing, the provider's own links written from its filings)
        self._provider_links: Dict[str, Tuple[Optional[date], Set[Tuple[str, str, str, str]]]] = {}
        self._left_behind_peers: List[str] = []
        
        # Ingest initial seeds into graph store
        self._ingest_seeds_into_graph()

    @staticmethod
    def _seed_attributes(seeds: List[SeedRecord]) -> Dict[str, Any]:
        """Graph attributes for all sanction records on one identifier; the newest supplies the reason."""
        newest = max(seeds, key=lambda s: s.effective_date or "")
        return {
            "reason": newest.reason,
            "identifier_type": newest.identifier_type,
            "value": newest.identifier_value,
            "effective_date": newest.effective_date,
            "end_date": newest.end_date,
            "sanction_periods": [[s.effective_date, s.end_date] for s in seeds],
        }

    def _ingest_seeds_into_graph(self):
        """Register all known-bad seed nodes in graph store."""
        seeds_by_node: Dict[str, List[SeedRecord]] = defaultdict(list)
        for s in self.seeds:
            seeds_by_node[s.graph_node_id].append(s)
        for node_id, seeds in seeds_by_node.items():
            newest = max(seeds, key=lambda s: s.effective_date or "")
            self.graph_store.add_node(GraphNode(
                node_id=node_id,
                node_type=NodeType.SEED,
                label=f"Seed: {newest.identifier_type}={newest.identifier_value}",
                is_seed=True,
                seed_source=newest.source,
                attributes=self._seed_attributes(seeds)
            ))

    def ingest_ownership_edges(self, edges: List[OwnershipEdge]):
        """Ingest corporate holding company hierarchy for indirect ownership."""
        for e in edges:
            # Check if parent is a seed
            parent_seeds = [s for s in self.seeds if s.identifier_value == e.parent_entity_id]
            is_parent_seed = bool(parent_seeds)
            seed_source = max(parent_seeds, key=lambda s: s.effective_date or "").source if parent_seeds else None
            seed_attributes = self._seed_attributes(parent_seeds) if parent_seeds else {}

            existing_parent = self.graph_store.get_node(e.parent_entity_id)
            if not existing_parent:
                self.graph_store.add_node(GraphNode(
                    node_id=e.parent_entity_id,
                    node_type=NodeType.SEED if is_parent_seed else NodeType.ORGANIZATION,
                    label=f"Org: {e.parent_entity_id}",
                    is_seed=is_parent_seed,
                    seed_source=seed_source,
                    attributes=seed_attributes
                ))
            elif is_parent_seed and not existing_parent.is_seed:
                existing_parent.is_seed = True
                existing_parent.seed_source = seed_source
                existing_parent.attributes.update(seed_attributes)
                self.graph_store.add_node(existing_parent)

            if not self.graph_store.get_node(e.child_entity_id):
                self.graph_store.add_node(GraphNode(
                    node_id=e.child_entity_id,
                    node_type=NodeType.PROVIDER,
                    label=f"Org: {e.child_entity_id}"
                ))
            # Direct ownership edge
            self.graph_store.add_edge(GraphEdge(
                source_id=e.parent_entity_id,
                target_id=e.child_entity_id,
                edge_type=EdgeType.DIRECT_OWNERSHIP,
                ownership_percentage=e.ownership_percentage,
                effective_start=e.effective_date,
                effective_end=e.end_date
            ))

    def _sync_application_to_graph(self, app: ProviderApplication) -> Set[Tuple[str, str, str, str]]:
        """Map provider application entities and identifiers into graph store.

        Returns the provider's own links written for this application, as
        (source_id, target_id, edge_type, effective_start), so a later filing can end the ones it drops.
        """
        p_node_id = app.npi
        provider_links: Set[Tuple[str, str, str, str]] = set()

        def link(edge: GraphEdge) -> None:
            self.graph_store.add_edge(edge)
            if p_node_id in (edge.source_id, edge.target_id):
                provider_links.add((edge.source_id, edge.target_id, edge.edge_type.value, edge.effective_start))

        # Links start on the application date. Without a readable one they count on every date.
        app_day = parse_date(app.application_date)
        app_eff_date = app_day.isoformat() if app_day else "0001-01-01"
        self.graph_store.add_node(GraphNode(
            node_id=p_node_id,
            node_type=NodeType.PROVIDER,
            label=app.legal_business_name,
            attributes={"npi": app.npi, "tin": app.tin, "service_category": app.service_category}
        ))

        # Direct TIN seed link if applicable
        clean_tin = re.sub(r"\D", "", app.tin or "")
        for s in self.seeds:
            if s.identifier_type == "TIN":
                s_clean_tin = re.sub(r"\D", "", s.identifier_value)
                if clean_tin and s_clean_tin and clean_tin == s_clean_tin:
                    link(GraphEdge(
                        source_id=p_node_id,
                        target_id=s.identifier_value,
                        edge_type=EdgeType.LINKED_SEED,
                        effective_start=s.effective_date,
                        effective_end=s.end_date
                    ))

        # Primary Address & Secondary Practice Locations
        all_addrs = []
        if app.primary_address:
            all_addrs.append(app.primary_address)
        all_addrs.extend(app.practice_locations or [])

        for addr in all_addrs:
            norm_addr = addr.normalized_single_line
            if not norm_addr:  # No street line: nothing to link on
                continue
            addr_id = f"ADDR-{norm_addr}"
            self.graph_store.add_node(GraphNode(
                node_id=addr_id,
                node_type=NodeType.ADDRESS,
                label=addr.address_line1,
                attributes={"zip5": addr.zip5, "is_cmra": addr.is_cmra}
            ))
            link(GraphEdge(
                source_id=p_node_id,
                target_id=addr_id,
                edge_type=EdgeType.USES_ADDRESS,
                effective_start=app_eff_date
            ))
            # Check if this address matches any known address seed
            for s in self.seeds:
                if s.identifier_type == "ADDRESS" and canonical_address(s.identifier_value) == norm_addr:
                    seed_node_id = s.graph_node_id
                    link(GraphEdge(
                        source_id=addr_id,
                        target_id=seed_node_id,
                        edge_type=EdgeType.LINKED_SEED,
                        effective_start=s.effective_date,
                        effective_end=s.end_date
                    ))

        # EFT Account (skip blank EFT placeholders)
        if app.eft_account and app.eft_account.routing_number and app.eft_account.account_number:
            eft_id = f"EFT-{app.eft_account.account_key}"
            self.graph_store.add_node(GraphNode(
                node_id=eft_id,
                node_type=NodeType.EFT_ACCOUNT,
                label=f"EFT:{app.eft_account.routing_number}"
            ))
            link(GraphEdge(
                source_id=p_node_id,
                target_id=eft_id,
                edge_type=EdgeType.USES_EFT,
                effective_start=app_eff_date
            ))
            # Check seed link
            for s in self.seeds:
                if s.identifier_type == "EFT" and s.identifier_value == app.eft_account.account_key:
                    seed_node_id = s.graph_node_id
                    link(GraphEdge(
                        source_id=eft_id,
                        target_id=seed_node_id,
                        edge_type=EdgeType.LINKED_SEED,
                        effective_start=s.effective_date,
                        effective_end=s.end_date
                    ))

        # Phone
        clean_p = phone_key(app.phone)
        if clean_p:  # Placeholders such as "N/A" must not join unrelated applicants
            phone_id = f"PHONE-{clean_p}"
            self.graph_store.add_node(GraphNode(
                node_id=phone_id,
                node_type=NodeType.PHONE,
                label=app.phone
            ))
            link(GraphEdge(
                source_id=p_node_id,
                target_id=phone_id,
                edge_type=EdgeType.USES_PHONE,
                effective_start=app_eff_date
            ))
            # Check phone seed link (Item 3.7)
            for s in self.seeds:
                s_phone_clean = phone_key(s.identifier_value)
                if s.identifier_type == "PHONE" and (s.identifier_value == app.phone or (clean_p and clean_p == s_phone_clean)):
                    seed_node_id = s.graph_node_id
                    link(GraphEdge(
                        source_id=phone_id,
                        target_id=seed_node_id,
                        edge_type=EdgeType.LINKED_SEED,
                        effective_start=s.effective_date,
                        effective_end=s.end_date
                    ))

        # Email
        if app.email:
            email_norm = app.email.strip().lower()
            email_id = f"EMAIL-{email_norm}"
            self.graph_store.add_node(GraphNode(
                node_id=email_id,
                node_type=NodeType.EMAIL,
                label=email_norm
            ))
            link(GraphEdge(
                source_id=p_node_id,
                target_id=email_id,
                edge_type=EdgeType.USES_EMAIL,
                effective_start=app_eff_date
            ))

        # Device
        if app.device_fingerprint_id:
            dev_id = f"DEV-{app.device_fingerprint_id}"
            self.graph_store.add_node(GraphNode(
                node_id=dev_id,
                node_type=NodeType.DEVICE,
                label=app.device_fingerprint_id
            ))
            link(GraphEdge(
                source_id=p_node_id,
                target_id=dev_id,
                edge_type=EdgeType.SUBMITTED_FROM,
                effective_start=app_eff_date
            ))

        # Disclosed Persons
        for person in app.disclosed_persons:
            if person.ssn_last4 and person.date_of_birth:
                person_id = f"PERSON-{person.ssn_dob_key}"
            else:
                # Incomplete identity: keep the node private to this application so unrelated
                # applicants with missing SSN/DOB are not joined through one shared person.
                person_id = f"PERSON-UNVERIFIED-{app.application_id}-{person.full_name}"
            self.graph_store.add_node(GraphNode(
                node_id=person_id,
                node_type=NodeType.PERSON,
                label=person.full_name,
                attributes={"role": person.role, "ssn_last4": person.ssn_last4}
            ))
            # Ownership or role edge
            if person.direct_ownership_pct > 0.0:
                link(GraphEdge(
                    source_id=person_id,
                    target_id=p_node_id,
                    edge_type=EdgeType.DIRECT_OWNERSHIP,
                    ownership_percentage=person.direct_ownership_pct,
                    effective_start=app_eff_date
                ))
            else:
                link(GraphEdge(
                    source_id=person_id,
                    target_id=p_node_id,
                    edge_type=EdgeType.MANAGING_EMPLOYEE,
                    effective_start=app_eff_date
                ))
            # Seed link
            for s in self.seeds:
                if s.identifier_type == "SSN4_DOB" and s.identifier_value == person.ssn_dob_key:
                    seed_node_id = s.graph_node_id
                    link(GraphEdge(
                        source_id=person_id,
                        target_id=seed_node_id,
                        edge_type=EdgeType.LINKED_SEED,
                        effective_start=s.effective_date,
                        effective_end=s.end_date
                    ))

        # Rendering & Supervising Clinicians
        for clin_npi in (list(app.rendering_clinician_npis or []) + list(app.supervising_clinician_npis or [])):
            if not clin_npi:
                continue
            c_id = f"CLINICIAN-{clin_npi}"
            self.graph_store.add_node(GraphNode(
                node_id=c_id,
                node_type=NodeType.PERSON,
                label=f"Clinician NPI {clin_npi}"
            ))
            link(GraphEdge(
                source_id=c_id,
                target_id=p_node_id,
                edge_type=EdgeType.CLINICIAN,
                effective_start=app_eff_date
            ))
            # Join the clinician to the sanction record on the same NPI, so graph paths and
            # PageRank see an excluded clinician just as Layer 1 does.
            for s in self.seeds:
                if s.identifier_type == "NPI" and s.identifier_value.strip().upper() == clin_npi.strip().upper():
                    link(GraphEdge(
                        source_id=c_id,
                        target_id=s.graph_node_id,
                        edge_type=EdgeType.LINKED_SEED,
                        effective_start=s.effective_date,
                        effective_end=s.end_date
                    ))

        return provider_links

    def _end_dropped_provider_links(self, app: ProviderApplication, links: Set[Tuple[str, str, str, str]]) -> None:
        """End the provider's links that its newest filing no longer reports.

        A provider that changes bank account, address, phone, owner or clinician replaces the old fact; the
        old link closes the day before the new filing's date, so it no longer counts from then on. Only
        links this pipeline wrote from the provider's own applications are closed, never ownership records
        loaded separately or a sanction record's own links. A filing dated before the one already on file
        changes nothing.
        """
        app_day = parse_date(app.application_date)
        previous = self._provider_links.get(app.npi)
        if previous is not None and app_day is not None:
            prev_day, prev_links = previous
            if prev_day is not None and app_day < prev_day:
                return
            still_reported = {key[:3] for key in links}
            end_date = (app_day - timedelta(days=1)).isoformat()
            for source_id, target_id, edge_type, start in prev_links - links:
                if (source_id, target_id, edge_type) not in still_reported:
                    self.graph_store.end_edge(source_id, target_id, edge_type, start, end_date)
            links = links | {key for key in prev_links if key[:3] in still_reported}
        self._provider_links[app.npi] = (app_day, links)

    def ingest_application(self, app: ProviderApplication) -> str:
        """Persist application into graph, cohort, clinician, velocity, and template registries."""
        self._snapshot_seq += 1
        links = self._sync_application_to_graph(app)
        self._end_dropped_provider_links(app, links)
        # Providers left behind at an address this one moved away from: their co-location count fell
        self._left_behind_peers = self.address_cluster_engine.register_provider(app)
        self.velocity_tracker.record_and_evaluate(app, record=True)
        self.template_detector.register_and_evaluate(app, record=True)

        clean_tin = re.sub(r"\D", "", app.tin or "")
        clin_npis = sorted(set((app.rendering_clinician_npis or []) + (app.supervising_clinician_npis or [])))
        for c_npi in clin_npis:
            if not c_npi:
                continue
            entries = [e for e in self._clinician_orgs[c_npi] if e[0] != app.application_id]
            entries.append((app.application_id, clean_tin))
            self._clinician_orgs[c_npi] = entries

        self._application_cohort = [a for a in self._application_cohort if a.application_id != app.application_id]
        self._application_cohort.append(app)
        self._latest_apps[app.application_id] = app
        return f"SNAP-{self._snapshot_seq:06d}"

    def get_latest_evaluation(self, application_id: str) -> Optional[Checkpoint1EvaluationPackage]:
        """Return most recent (possibly ring re-scored) Checkpoint 1 package for an application."""
        return self._latest_evaluations.get(application_id)

    def score_application(
        self,
        app: ProviderApplication,
        *,
        record_audit: bool = False,
        enqueue_near_matches: bool = False,
        parent_record_id: Optional[str] = None,
        graph_as_of_date: Optional[str] = None
    ) -> Checkpoint1EvaluationPackage:
        """Score an application against current state without storing it.

        An application that was never ingested has no graph node, so its own links are not visible
        here. Use preview_application() for a what-if on a new application.

        graph_as_of_date (used when re-scoring a ring) reads the advisory graph evidence, paths and
        PageRank, as of a later date, so links filed by ring members who applied afterwards are seen,
        as they already are by the device, template, and address checks. Layer 1 graph inputs stay at
        the application date: possible grounds are judged as of the date the application was filed.
        """
        collected_evidence: List[EvidenceItem] = []
        snapshot_id = f"SNAP-{max(1, self._snapshot_seq):06d}"
        # Graph evidence counts only if in force on this date; with no readable date, every date counts
        app_day = parse_date(app.application_date)
        as_of_date = app_day.isoformat() if app_day else None
        advisory_as_of = as_of_date
        later_day = parse_date(graph_as_of_date)
        if as_of_date and later_day and later_day > app_day:
            advisory_as_of = later_day.isoformat()

        # 1. Entity Resolution against cohort (respecting human adjudications: LINK, VOID and END_DATE
        #    confirm one entity, DECOUPLE keeps the pair apart)
        matches = self.resolver.find_matches_in_cohort(app, self._application_cohort)
        near_matches = []
        confirmed_link_peers: Set[str] = set()
        for m in matches:
            if self.near_match_queue.is_decoupled(app.application_id, m.candidate_id_b):
                continue
            is_human_link = self.near_match_queue.is_confirmed_link(app.application_id, m.candidate_id_b)
            if m.same_organization:
                # Extra sites and re-submissions by one organization are expected, not a risk signal.
                # Uncertain pairs still go to the queue so duplicate records can be tidied up.
                confirmed_link_peers.add(m.candidate_id_b)
                q_item = None
                if not m.is_match and not is_human_link:
                    q_item = (
                        self.near_match_queue.enqueue(m)
                        if enqueue_near_matches
                        else self.near_match_queue.get_existing(app.application_id, m.candidate_id_b)
                    )
                    if q_item:
                        near_matches.append(q_item)
                collected_evidence.append(EvidenceItem(
                    code="RESOLVER-SAME-ORGANIZATION",
                    description=(
                        f"Same tax ID as existing application '{m.candidate_id_b}', backed by matching "
                        "organization details. Treated as one organization; adds no priority points."
                    ),
                    source_layer="RESOLVER",
                    severity=EvidenceSeverity.INFO,
                    verified_fact=False,
                    fact_key=f"SAME_ORG:{m.candidate_id_b}",
                    family="IDENTITY",
                    details={
                        "match_score": m.match_score,
                        "queue_item_id": q_item.item_id if q_item else None,
                    }
                ))
            elif m.is_match or is_human_link:
                confirmed_link_peers.add(m.candidate_id_b)
                collected_evidence.append(EvidenceItem(
                    code="RESOLVER-HIGH-CONFIDENCE-LINK",
                    description=(
                        f"Entity Resolution matched application with existing provider '{m.candidate_id_b}' "
                        f"(Fellegi-Sunter score: {m.match_score:.1f}, posterior prob: {m.posterior_prob:.1%})."
                    ),
                    source_layer="RESOLVER",
                    severity=EvidenceSeverity.HIGH,
                    verified_fact=bool(is_human_link),
                    fact_key=f"LINK:{m.candidate_id_b}",
                    family="IDENTITY",
                    details={
                        "posterior_prob": m.posterior_prob,
                        "match_score": m.match_score,
                        "field_comparisons": m.field_level_comparisons,
                        "linked_applications": [m.candidate_id_b],
                    }
                ))
            elif m.is_near_match:
                q_item = (
                    self.near_match_queue.enqueue(m)
                    if enqueue_near_matches
                    else self.near_match_queue.get_existing(app.application_id, m.candidate_id_b)
                )
                if q_item:
                    near_matches.append(q_item)
                collected_evidence.append(EvidenceItem(
                    code="RESOLVER-NEAR-MATCH-ENQUEUED",
                    description=(
                        f"Near-match candidate found with '{m.candidate_id_b}' (Score: {m.match_score:.1f}). "
                        "Enqueued to human reviewer for adjudication."
                    ),
                    source_layer="RESOLVER",
                    severity=EvidenceSeverity.MEDIUM,
                    verified_fact=False,
                    fact_key=f"NEAR_MATCH:{m.candidate_id_b}",
                    family="IDENTITY",
                    details={
                        "queue_item_id": q_item.item_id if q_item else None,
                        "score": m.match_score,
                        "linked_applications": [m.candidate_id_b],
                    }
                ))

        # Include human-linked peers even if cohort re-comparison score drifted below near-match
        for cand in self._application_cohort:
            if (
                cand.application_id != app.application_id
                and cand.application_id not in confirmed_link_peers
                and self.near_match_queue.is_confirmed_link(app.application_id, cand.application_id)
            ):
                collected_evidence.append(EvidenceItem(
                    code="RESOLVER-HIGH-CONFIDENCE-LINK",
                    description=f"Human-adjudicated LINK confirmed with provider '{cand.application_id}'.",
                    source_layer="RESOLVER",
                    severity=EvidenceSeverity.HIGH,
                    verified_fact=True,
                    fact_key=f"LINK:{cand.application_id}",
                    family="IDENTITY",
                    details={"posterior_prob": 0.99, "linked_applications": [cand.application_id]}
                ))

        # 2. Address Risk and Co-Location Clustering (read-only)
        density_evidence = self.address_cluster_engine.evaluate_density(app)
        collected_evidence.extend(density_evidence)

        # 3. Graph Traversal: Paths to Seeds & Indirect Ownership (point-in-time filtered)
        paths_to_seeds = self.graph_traversal.find_paths_to_seeds(app.npi, as_of_date=advisory_as_of)
        for p in paths_to_seeds:
            collected_evidence.append(EvidenceItem(
                code="GRAPH-PATH-TO-SANCTIONED-SEED",
                description=(
                    f"Relationship graph discovered {p.hops}-hop path to sanctioned seed '{p.target_node_id}' "
                    f"({p.target_seed_source}: {p.target_seed_reason}). Path: {p.path_description}."
                ),
                source_layer="GRAPH",
                severity=EvidenceSeverity.CRITICAL if p.hops <= 2 else EvidenceSeverity.HIGH,
                verified_fact=True,
                fact_key=p.fact_key,
                family="AFFILIATION",
                details={
                    "hops": p.hops, "seed_source": p.target_seed_source, "path": p.path_nodes,
                    "graph_as_of_date": advisory_as_of,
                }
            ))

        indirect_ownership = self.graph_traversal.calculate_indirect_ownership(
            app.npi, as_of_date=as_of_date
        )

        # 3b. Shared Clinicians Across Unrelated TINs
        clean_tin = re.sub(r"\D", "", app.tin or "")
        clin_npis = sorted(set((app.rendering_clinician_npis or []) + (app.supervising_clinician_npis or [])))
        for c_npi in clin_npis:
            if not c_npi:
                continue
            peers = self._clinician_orgs.get(c_npi, [])
            unrelated_peers = [
                pid for pid, ptin in peers
                if pid != app.application_id and (not clean_tin or not ptin or ptin != clean_tin)
            ]
            if unrelated_peers:
                distinct_tins = {ptin for _, ptin in peers if ptin}
                if clean_tin:
                    distinct_tins.add(clean_tin)
                total_orgs = max(len(distinct_tins), len(unrelated_peers) + 1)
                collected_evidence.append(EvidenceItem(
                    code="SHARED-CLINICIAN-ACROSS-TINS",
                    description=(
                        f"Clinician NPI '{c_npi}' is associated with {total_orgs} distinct provider entities/TINs "
                        f"({', '.join(sorted(set(unrelated_peers))[:5])})."
                    ),
                    source_layer="GRAPH",
                    severity=EvidenceSeverity.MEDIUM,
                    verified_fact=False,
                    fact_key=f"CLINICIAN:{c_npi}",
                    family="AFFILIATION",
                    details={
                        "clinician_npi": c_npi,
                        "unrelated_org_count": total_orgs,
                        "linked_applications": sorted(set(unrelated_peers)),
                    }
                ))

        # 4. Personalized PageRank Risk Propagation (only compute if node exists in graph)
        ppr_score = 0.0
        if self.graph_store.get_node(app.npi) is not None:
            ppr_scores = self.seed_propagator.compute_personalized_pagerank(advisory_as_of)
            ppr_score = self.seed_propagator.get_risk_score(app.npi, ppr_scores)
            if not paths_to_seeds and ppr_score >= self.config.graph.ppr_alert_threshold:
                collected_evidence.append(EvidenceItem(
                    code="PPR-SEED-PROXIMITY-ALERT",
                    description=(
                        f"Personalized PageRank seed risk propagation score is {ppr_score:.2f} "
                        f"(alert threshold >= {self.config.graph.ppr_alert_threshold}). High topological proximity to fraud rings."
                    ),
                    source_layer="GRAPH",
                    severity=EvidenceSeverity.HIGH,
                    verified_fact=False,
                    fact_key="PPR:SEED_PROXIMITY",
                    family="AFFILIATION",
                    details={"ppr_score": ppr_score}
                ))

        # 5. Velocity & Template Detection (strictly read-only against stored histories)
        velocity_evidence = self.velocity_tracker.record_and_evaluate(
            app, record=False, as_of_date=advisory_as_of
        )
        collected_evidence.extend(velocity_evidence)

        template_evidence = self.template_detector.register_and_evaluate(app, record=False)
        collected_evidence.extend(template_evidence)

        # 6. Layer 1 Authoritative Rules Gate
        verifiable_seed_paths = self.graph_traversal.find_paths_to_seeds(
            app.npi, as_of_date=as_of_date, verifiable_only=True
        )
        layer1_decision = self.layer1_engine.evaluate_application(
            app=app,
            graph_seed_paths=verifiable_seed_paths,
            indirect_ownership_results=indirect_ownership
        )

        # 7. Layer 2 Assistive Advisory Scorer
        combined_evidence = collected_evidence + layer1_decision.verified_facts
        advisory_score = self.layer2_engine.compute_advisory_package(
            app=app,
            layer1_decision=layer1_decision,
            evidence_items=combined_evidence,
            ppr_risk_score=ppr_score
        )

        # 7b. Combined gate. Layer 1 decides without the advisory score, so an application with no
        # Layer 1 facts can still have a high score (ring, template, device signals). Such an
        # application is never auto-approve eligible: it goes to a person. This only adds review;
        # the score never denies anything or changes the tier.
        self._apply_advisory_hold(layer1_decision, advisory_score)

        # 8. Audit trail (skipped during dry-run/read-only evaluation)
        if record_audit:
            audit_rec = self.audit_logger.log_decision_event(
                app=app,
                layer1_decision=layer1_decision,
                advisory_score=advisory_score,
                snapshot_id=snapshot_id,
                parent_record_id=parent_record_id,
            )
        else:
            feat_sha = self.audit_logger.compute_feature_vector_sha256(app, advisory_score.evidence_items)
            audit_rec = AuditRecord(
                record_id="DRY-RUN",
                application_id=app.application_id,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                feature_vector_sha256=feat_sha,
                model_version=self.config.model_version,
                snapshot_id=snapshot_id,
                layer1_status=layer1_decision.status.value,
                advisory_priority_score=advisory_score.priority_score,
                verified_fact_codes=[e.code for e in layer1_decision.verified_facts],
                evidence_signatures=self.audit_logger.evidence_signatures(advisory_score.evidence_items),
                feature_contributions=dict(advisory_score.feature_contributions),
                event_type="DRY_RUN_EVALUATION",
                parent_record_id=parent_record_id,
                config_weights_sha256=self.audit_logger.config_weights_sha256,
                audit_hash="",
            )

        return Checkpoint1EvaluationPackage(
            application_id=app.application_id,
            layer1_decision=layer1_decision,
            advisory_score=advisory_score,
            audit_record=audit_rec,
            graph_paths_to_seeds=paths_to_seeds,
            indirect_ownership=indirect_ownership,
            near_matches=near_matches
        )

    def _apply_advisory_hold(self, layer1_decision: Layer1Decision, advisory_score: AdvisoryScore) -> None:
        """Route an otherwise auto-approve eligible application to review when its score is high."""
        limit = self.config.scoring.auto_approve_max_priority
        if layer1_decision.can_auto_approve and advisory_score.priority_score >= limit:
            layer1_decision.status = DecisionStatus.REVIEW_REQUIRED
            layer1_decision.can_auto_approve = False
            layer1_decision.screening_actions_required.append(
                f"HUMAN_REVIEW_ADVISORY_PRIORITY (Layer 2 priority {advisory_score.priority_score:.1f} "
                f"is at or above {limit:.0f}; not eligible for auto-approval)"
            )

    def preview_application(
        self, app: ProviderApplication, ownership_edges: Optional[List[OwnershipEdge]] = None
    ) -> Checkpoint1EvaluationPackage:
        """Dry run: return what evaluate_application() would decide, and keep nothing.

        The application and its ownership edges are added to the graph inside a transaction that is
        always rolled back, so their links count for this result and for no other application.
        """
        with self.graph_store.what_if():
            self.ingest_ownership_edges(ownership_edges or [])
            self._sync_application_to_graph(app)
            return self.score_application(app, record_audit=False, enqueue_near_matches=False)

    def _discover_linked_peer_ids(self, pkg: Checkpoint1EvaluationPackage) -> List[str]:
        """Collect peer application IDs connected via device/IP/email, templates, clinicians, or identity links."""
        peer_ids: Set[str] = set()
        for ev in pkg.advisory_score.evidence_items:
            for lid in ev.details.get("linked_applications", []) or []:
                if isinstance(lid, str) and lid != pkg.application_id:
                    peer_ids.add(lid)
            for m_item in ev.details.get("matched_applications", []) or []:
                if isinstance(m_item, dict) and m_item.get("app_id") and m_item["app_id"] != pkg.application_id:
                    peer_ids.add(m_item["app_id"])
        return sorted(peer_ids)

    def _rescore_peer_ids(
        self, peer_ids: List[str], trigger_app: Optional[ProviderApplication] = None
    ) -> Dict[str, Checkpoint1EvaluationPackage]:
        """Re-score affected peers after graph/ring updates and append chained audit records when scores change.

        The advisory graph evidence is read as of the newest application date among the peers and the
        application that triggered the re-score, so every member sees the links the others filed.
        """
        ring_apps = [self._latest_apps[pid] for pid in peer_ids if pid in self._latest_apps]
        if trigger_app is not None:
            ring_apps.append(trigger_app)
        ring_days = [d for d in (parse_date(a.application_date) for a in ring_apps) if d]
        ring_as_of = max(ring_days).isoformat() if ring_days else None

        updated: Dict[str, Checkpoint1EvaluationPackage] = {}
        for pid in peer_ids:
            peer_app = self._latest_apps.get(pid)
            if not peer_app:
                continue
            prior_pkg = self._latest_evaluations.get(pid)
            probe_pkg = self.score_application(
                peer_app, record_audit=False, enqueue_near_matches=False, graph_as_of_date=ring_as_of
            )
            changed = (
                prior_pkg is None
                or probe_pkg.advisory_score.priority_score != prior_pkg.advisory_score.priority_score
                or probe_pkg.layer1_decision.status != prior_pkg.layer1_decision.status
            )
            if changed:
                parent_rec_id = prior_pkg.audit_record.record_id if prior_pkg else None
                new_pkg = self.score_application(
                    peer_app,
                    record_audit=True,
                    enqueue_near_matches=False,
                    parent_record_id=parent_rec_id,
                    graph_as_of_date=ring_as_of,
                )
                self._latest_evaluations[pid] = new_pkg
                updated[pid] = new_pkg
        return updated

    def adjudicate_near_match(
        self,
        item_id: str,
        action: AdjudicationAction,
        reviewer_id: str,
        notes: str = ""
    ) -> Dict[str, Any]:
        """Adjudicate a near-match queue item and feed the decision back into ring scores.

        LINK, VOID and END_DATE confirm the pair as one entity; DECOUPLE keeps them apart.
        """
        q_item = self.near_match_queue.adjudicate(item_id, action, reviewer_id, notes)
        affected = [q_item.match_result.candidate_id_a, q_item.match_result.candidate_id_b]
        updated = self._rescore_peer_ids(affected)
        return {"queue_item": q_item, "updated_evaluations": updated}

    def evaluate_application(self, app: ProviderApplication) -> Checkpoint1EvaluationPackage:
        """Ingest application, evaluate Checkpoint 1, and trigger ring re-scoring on newly linked peers."""
        self.ingest_application(app)
        pkg = self.score_application(app, record_audit=True, enqueue_near_matches=True)
        self._latest_evaluations[app.application_id] = pkg

        linked_peers = sorted(set(self._discover_linked_peer_ids(pkg)) | set(self._left_behind_peers))
        self._left_behind_peers = []
        if linked_peers:
            self._rescore_peer_ids(linked_peers, trigger_app=app)

        return pkg
