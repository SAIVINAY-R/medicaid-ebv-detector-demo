"""Regression tests: PageRank must respect dates and not depend on sanction list size."""

import unittest

from ebv_detector.graph.risk_propagation import SeedRiskPropagator
from ebv_detector.graph.schema import EdgeType, GraphEdge, GraphNode, NodeType
from ebv_detector.graph.store import GraphStore
from ebv_detector.models.entities import AddressRecord, OwnershipEdge, ProviderApplication, SeedRecord
from ebv_detector.pipeline.checkpoint1 import Checkpoint1Pipeline

SEED_NPI = "1999999999"


def seed(value=SEED_NPI, start="2024-01-01", end=None, n=0, id_type="NPI"):
    return SeedRecord(f"S-{n}", id_type, value, "OIG_LEIE", "test sanction", start, end)


def evaluate(seeds, link_start="2024-06-01", link_end=None, application_date="2026-02-01", hops=4):
    """Screen a clean applicant connected to SEED_NPI by a chain of companies, one more hop than paths cover."""
    cp1 = Checkpoint1Pipeline(seeds=seeds)
    app = ProviderApplication(
        "APP-1", "1900001001", "Alder Practice", "56-1000001", service_category="FAMILY_PRACTICE",
        formation_date="2015-01-01", application_date=application_date, phone="555-555-1001",
        primary_address=AddressRecord("101 Oak St", city="Riverton", state="XX", zip5="00101"),
    )
    chain = [SEED_NPI] + [f"ORG-{i}" for i in range(1, hops)] + [app.npi]
    cp1.ingest_ownership_edges([
        # 1% stakes: nothing here reaches the 5% ownership rule
        OwnershipEdge(a, b, 0.01, link_start, link_end if a == SEED_NPI else None) for a, b in zip(chain, chain[1:])
    ])
    return cp1.evaluate_application(app)


def ppr_points(pkg):
    return [e.details["ppr_score"] for e in pkg.advisory_score.evidence_items if "PPR" in e.code]


class TestSanctionProximityDates(unittest.TestCase):
    def test_active_sanction_beyond_path_range_is_scored(self):
        pkg = evaluate([seed()])
        self.assertEqual(pkg.graph_paths_to_seeds, [])
        self.assertEqual(len(ppr_points(pkg)), 1)
        self.assertGreater(pkg.advisory_score.priority_score, 0.0)

    def test_sanction_or_link_not_in_force_adds_nothing(self):
        for name, pkg in {
            "expired sanction": evaluate([seed(end="2025-01-01")]),
            "future sanction": evaluate([seed(start="2026-06-01")]),
            "ended link": evaluate([seed()], link_end="2025-01-01"),
            "future link": evaluate([seed()], link_start="2026-06-01"),
        }.items():
            self.assertEqual(ppr_points(pkg), [], name)
            self.assertEqual(pkg.advisory_score.priority_score, 0.0, name)

    def test_current_sanction_counts_beside_an_expired_one_in_any_order(self):
        old, current = seed(start="2010-01-01", end="2015-01-01", n=1), seed(n=2)
        for seeds in ([old, current], [current, old]):
            self.assertEqual(len(ppr_points(evaluate(seeds))), 1)
            self.assertEqual(len(evaluate(seeds, hops=2).graph_paths_to_seeds), 1)

    def test_expired_owner_known_only_by_person_key_is_not_a_current_seed(self):
        cp1 = Checkpoint1Pipeline(seeds=[seed("1234_1970-01-01", end="2025-01-01", id_type="SSN4_DOB")])
        cp1.ingest_ownership_edges([OwnershipEdge("1234_1970-01-01", "1900001001", 0.5)])
        results = cp1.graph_traversal.calculate_indirect_ownership("1900001001", "2026-02-01")
        self.assertEqual([r.is_upstream_excluded_seed for r in results], [False])

    def test_missing_application_date_does_not_hide_links(self):
        self.assertEqual(len(ppr_points(evaluate([seed()], application_date=""))), 1)


class TestSanctionListSize(unittest.TestCase):
    def test_unrelated_sanctions_do_not_change_the_score(self):
        alone = evaluate([seed()])
        crowded = evaluate([seed()] + [seed(str(1800000000 + i), n=i) for i in range(1, 500)])
        self.assertEqual(ppr_points(alone), ppr_points(crowded))
        self.assertEqual(alone.advisory_score.priority_score, crowded.advisory_score.priority_score)

    def graph(self, hops, restated=False):
        store = GraphStore()
        store.add_node(GraphNode("S", NodeType.SEED, "seed", is_seed=True))
        prev = "S"
        for h in range(hops):
            store.add_node(GraphNode(f"N{h}", NodeType.PROVIDER, ""))
            for start in ("2024-01-01", "2025-01-01") if restated and h == 0 else ("2024-01-01",):
                store.add_edge(GraphEdge(prev, f"N{h}", EdgeType.USES_EFT, effective_start=start))
            for k in range(5):
                store.add_node(GraphNode(f"N{h}-{k}", NodeType.PHONE, ""))
                store.add_edge(GraphEdge(f"N{h}", f"N{h}-{k}", EdgeType.USES_PHONE))
            prev = f"N{h}"
        return SeedRiskPropagator(store), prev

    def test_score_falls_with_distance_and_background_is_zero(self):
        scores = []
        for hops in (1, 2, 4, 6, 9):
            prop, last = self.graph(hops)
            scores.append(prop.get_risk_score(last))
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(scores[3], 0.0)
        self.assertEqual(scores[4], 0.0)

    def test_relationship_filed_twice_is_not_stronger(self):
        once, last = self.graph(3)
        twice, _ = self.graph(3, restated=True)
        self.assertAlmostEqual(
            once.compute_personalized_pagerank("2026-01-01")[last],
            twice.compute_personalized_pagerank("2026-01-01")[last],
        )


if __name__ == "__main__":
    unittest.main()
