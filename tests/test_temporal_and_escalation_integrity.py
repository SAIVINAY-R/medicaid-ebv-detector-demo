"""Regression tests for time and escalation fixes: ownership recency, sanction periods in patient
migration, the program integrity referral, API defaults, superseded application links, the claims
window, undated claims, decision-time velocity, and re-scoring providers left behind after a move."""

from datetime import date
import gc
import unittest
import warnings

from ebv_detector.anomaly.application import ApplicationVelocityTracker
from ebv_detector.api.server import EBVServer, MissingFieldError
from ebv_detector.claims.billing_rules import evaluate_hard_billing_edits
from ebv_detector.claims.patient_sharing import PatientMigrationDetector
from ebv_detector.graph.schema import EdgeType, GraphEdge, GraphNode, NodeType
from ebv_detector.graph.store import GraphStore
from ebv_detector.graph.traversal import GraphTraversalEngine
from ebv_detector.models.entities import AddressRecord, ClaimRecord, EFTAccount, SeedRecord
from ebv_detector.pipeline.checkpoint1 import Checkpoint1Pipeline
from ebv_detector.pipeline.checkpoint2 import Checkpoint2Pipeline

from test_scoring_integrity import make_app


def visit(claim_id, npi, patient, day, paid=100.0, clinician="1800000050", hours=1.0):
    return ClaimRecord(claim_id, npi, clinician, patient, day, "T1019", 1.0, paid, hours)


class TestOwnershipRecency(unittest.TestCase):
    """DEV-01: the latest reported stake replaces older ones, even after it has ended."""

    def setUp(self):
        self.store = GraphStore()
        for node in ("OWNER", "ORG"):
            self.store.add_node(GraphNode(node_id=node, node_type=NodeType.ORGANIZATION, label=node))
        self.engine = GraphTraversalEngine(self.store)

    def tearDown(self):
        self.store.close()

    def stake(self, pct, start, end=None):
        self.store.add_edge(GraphEdge(
            source_id="OWNER", target_id="ORG", edge_type=EdgeType.DIRECT_OWNERSHIP,
            ownership_percentage=pct, effective_start=start, effective_end=end,
        ))

    def shares(self, as_of):
        return {r.upstream_entity_id: r.effective_indirect_pct
                for r in self.engine.calculate_indirect_ownership("ORG", as_of)}

    def test_ended_replacement_does_not_bring_back_the_superseded_stake(self):
        self.stake(0.6, "2020-01-01")
        self.stake(0.2, "2025-01-01", "2025-12-31")
        self.assertEqual(self.shares("2026-06-01"), {})
        self.assertEqual(self.shares("2025-06-01"), {"OWNER": 0.2})
        self.assertEqual(self.shares("2024-06-01"), {"OWNER": 0.6})

    def test_latest_open_stake_counts(self):
        self.stake(0.6, "2020-01-01")
        self.stake(0.3, "2025-01-01")
        self.assertEqual(self.shares("2026-06-01"), {"OWNER": 0.3})


class TestMigrationSanctionPeriod(unittest.TestCase):
    """DEV-02: a move counts only while the sanction is in force and soon after it starts."""

    SANCTIONED, TARGET = "1700000777", "1800000777"

    def run_move(self, effective, end=None, last_there="2026-01-01", arrived="2026-03-01"):
        det = PatientMigrationDetector()
        det.register_sanctioned_provider(self.SANCTIONED, effective, end)
        claims = []
        for i in range(12):
            claims += [
                visit(f"S1-{i}", self.SANCTIONED, f"B{i}", "2025-09-01"),
                visit(f"S2-{i}", self.SANCTIONED, f"B{i}", last_there),
                visit(f"T-{i}", self.TARGET, f"B{i}", arrived),
            ]
        det.ingest_claims(claims)
        return det.evaluate_patient_migration(self.TARGET)

    def test_move_soon_after_an_active_sanction_counts(self):
        ev = self.run_move("2025-12-01")
        self.assertEqual([e.code for e in ev], ["CP2-PATIENT-COHORT-MIGRATION"])
        self.assertIsNone(ev[0].details["sanction_end_date"])

    def test_move_after_the_sanction_ended_does_not_count(self):
        self.assertEqual(self.run_move("2025-12-01", end="2026-01-31"), [])

    def test_move_years_after_an_old_sanction_does_not_count(self):
        self.assertEqual(self.run_move("2020-01-01", last_there="2026-01-01"), [])

    def test_undated_entry_gives_way_to_a_dated_period(self):
        det = PatientMigrationDetector()
        det.register_sanctioned_provider(self.SANCTIONED)
        det.register_sanctioned_provider(self.SANCTIONED, "2020-01-01", "2020-06-30")
        det.register_sanctioned_provider(self.SANCTIONED)
        self.assertEqual(det._sanctioned_providers[self.SANCTIONED], [(date(2020, 1, 1), date(2020, 6, 30))])


class TestProgramIntegrityReferral(unittest.TestCase):
    """DEV-03: a referral rests on a sanction-record ground, not on a shared phone."""

    def actions(self, seed, **overrides):
        cp1 = Checkpoint1Pipeline(None, [seed])
        try:
            pkg = cp1.evaluate_application(make_app(1, **overrides))
        finally:
            cp1.graph_store.close()
        return [a.split(" ")[0] for a in pkg.advisory_score.recommended_review_actions]

    def test_shared_phone_alone_asks_to_verify_not_refer(self):
        seed = SeedRecord("S-P", "PHONE", "555-555-0201", "OIG_LEIE", "Excluded", "2020-01-01")
        actions = self.actions(seed)
        self.assertIn("VERIFY_SANCTIONED_AFFILIATION", actions)
        self.assertNotIn("REFER_TO_PROGRAM_INTEGRITY", actions)

    def test_shared_bank_account_is_referred(self):
        seed = SeedRecord("S-E", "EFT", "999000196_2001", "STATE_CAF", "Terminated", "2020-01-01")
        actions = self.actions(seed)
        self.assertIn("REFER_TO_PROGRAM_INTEGRITY", actions)
        self.assertNotIn("VERIFY_SANCTIONED_AFFILIATION", actions)


class TestApiDefaults(unittest.TestCase):
    """DEV-05: no made-up identifiers, tier or ownership share."""

    @classmethod
    def setUpClass(cls):
        cls.server = EBVServer()

    def test_missing_npi_is_rejected(self):
        with self.assertRaises(MissingFieldError):
            self.server.evaluate_enrollment({"legal_business_name": "No NPI LLC", "dry_run": True})

    def test_missing_fields_are_left_blank_and_sent_to_review(self):
        res = self.server.evaluate_enrollment({
            "npi": "1907770099", "legal_business_name": "Sparse Clinic", "dry_run": True,
            "disclosed_persons": [{"first_name": "Ann", "last_name": "Lee", "ssn_last4": "1234",
                                   "date_of_birth": "1980-01-01"}],
        })
        codes = {e["code"] for e in res["advisory_score"]["evidence_items"]}
        self.assertIn("L1-UNCLASSIFIED-SERVICE-CATEGORY", codes)
        self.assertNotEqual(res["layer1_decision"]["status"], "AUTO_APPROVE_ELIGIBLE")
        self.assertNotIn("RESOLVER-SAME-ORGANIZATION", codes)

    def test_undisclosed_share_is_not_full_ownership(self):
        captured = {}
        original = self.server.cp1.preview_application

        def capture(app, *args, **kwargs):
            captured["app"] = app
            return original(app, *args, **kwargs)

        self.server.cp1.preview_application = capture
        try:
            self.server.evaluate_enrollment({
                "npi": "1907770098", "dry_run": True,
                "disclosed_persons": [{"first_name": "Bo", "last_name": "Ray", "ssn_last4": "4321"}],
            })
        finally:
            del self.server.cp1.preview_application
        self.assertEqual(captured["app"].disclosed_persons[0].direct_ownership_pct, 0.0)
        self.assertEqual(captured["app"].tin, "")


class TestSupersededApplicationLinks(unittest.TestCase):
    """DEV-10: a new filing ends the links it no longer reports."""

    def setUp(self):
        self.seed = SeedRecord("S-E", "EFT", "999000196_9999", "STATE_CAF", "Terminated", "2020-01-01")
        self.cp1 = Checkpoint1Pipeline(None, [self.seed])

    def tearDown(self):
        self.cp1.graph_store.close()

    def test_new_bank_account_closes_the_old_link(self):
        first = make_app(1, application_date="2026-01-01", eft_account=EFTAccount("999000196", "9999"))
        self.assertNotEqual(
            self.cp1.evaluate_application(first).layer1_decision.status.value, "AUTO_APPROVE_ELIGIBLE"
        )
        second = make_app(1, application_id="APP-R1-B", application_date="2026-06-01")
        pkg = self.cp1.evaluate_application(second)
        codes = {e.code for e in pkg.advisory_score.evidence_items}
        self.assertNotIn("GRAPH-PATH-TO-SANCTIONED-SEED", codes)
        self.assertEqual(pkg.layer1_decision.status.value, "AUTO_APPROVE_ELIGIBLE")
        # The old link still holds for dates before the change
        paths = self.cp1.graph_traversal.find_paths_to_seeds(first.npi, as_of_date="2026-03-01")
        self.assertTrue(paths)

    def test_earlier_dated_filing_closes_nothing(self):
        self.cp1.evaluate_application(make_app(1, application_date="2026-06-01",
                                               eft_account=EFTAccount("999000196", "9999")))
        self.cp1.evaluate_application(make_app(1, application_id="APP-R1-OLD", application_date="2026-01-01"))
        paths = self.cp1.graph_traversal.find_paths_to_seeds("1800000001", as_of_date="2026-07-01")
        self.assertTrue(paths)


class TestClaimsWindowAndUndatedClaims(unittest.TestCase):
    """DEV-11 and DEV-12: score only claims from the early-billing window; undated claims are a note."""

    def setUp(self):
        self.cp2 = Checkpoint2Pipeline()
        self.cp2.register_peer_volumes([("FAMILY_PRACTICE", 3, v) for v in (20_000, 22_000, 25_000, 18_000)])
        self.app = make_app(1)

    def test_old_claims_are_not_scored(self):
        old = [visit(f"O-{i}", self.app.npi, f"B{i}", f"2018-05-{i + 1:02d}", paid=30_000.0) for i in range(12)]
        res = self.cp2.evaluate_provider_early_billing(self.app, 3, old)
        self.assertFalse(res.ramp_result.is_ramp_anomaly)
        self.assertEqual(res.ramp_result.claims_outside_window, 12)
        self.assertEqual(res.ramp_result.claims_evaluated, 0)
        self.assertEqual(res.recommended_action, "CONTINUE_STANDARD_MONITORING")

    def test_claims_in_window_are_scored(self):
        new = [visit(f"N-{i}", self.app.npi, f"B{i}", f"2026-03-{i + 1:02d}", paid=30_000.0) for i in range(12)]
        res = self.cp2.evaluate_provider_early_billing(self.app, 3, new)
        self.assertTrue(res.ramp_result.is_ramp_anomaly)
        self.assertEqual(res.ramp_result.claims_outside_window, 0)

    def test_undated_claims_are_a_note_not_an_audit(self):
        undated = [visit(f"U-{i}", self.app.npi, f"B{i}", "", paid=30_000.0) for i in range(12)]
        res = self.cp2.evaluate_provider_early_billing(self.app, 3, undated)
        self.assertFalse(res.ramp_result.is_ramp_anomaly)
        self.assertEqual(res.ramp_result.undated_claims, 12)
        self.assertEqual([e.code for e in res.total_evidence_items], ["CP2-DATA-QUALITY-UNDATED-CLAIMS"])
        self.assertEqual(res.recommended_action, "CONTINUE_STANDARD_MONITORING")

    def test_undated_hours_are_not_one_day(self):
        claims = [visit(f"H-{i}", self.app.npi, f"B{i}", "", hours=8.0) for i in range(5)]
        _, impossible, _, _ = evaluate_hard_billing_edits(claims)
        self.assertEqual(impossible, 0)


class TestDecisionTimeVelocity(unittest.TestCase):
    """DEV-13: a decision never counts submissions filed after it; re-scoring may."""

    def setUp(self):
        self.tracker = ApplicationVelocityTracker()
        for i in range(4):
            self.tracker.record_and_evaluate(make_app(
                1, application_id=f"LATER-{i}", npi=f"190000010{i}", tin=f"33-00000{i}",
                application_date="2026-02-10", submission_ip_address="10.0.0.9",
            ))
        self.early = make_app(2, application_date="2026-02-05", submission_ip_address="10.0.0.9")

    def test_later_filings_do_not_count_at_decision_time(self):
        self.assertEqual(self.tracker.record_and_evaluate(self.early, record=False), [])

    def test_re_scoring_as_of_a_later_date_counts_them(self):
        ev = self.tracker.record_and_evaluate(self.early, record=False, as_of_date="2026-02-10")
        self.assertEqual([e.code for e in ev], ["ANOMALY-IP-VELOCITY"])


class TestLeftBehindProvidersRescored(unittest.TestCase):
    """DEV-24: when a provider moves away, the providers left at the old address are scored again."""

    def test_density_finding_clears_after_a_move(self):
        cp1 = Checkpoint1Pipeline()
        try:
            shared = AddressRecord("77 Shared Plaza", city="Riverton", state="XX", zip5="00277")
            apps = [
                make_app(1, application_id=f"CO-{i}", npi=f"190000020{i}", tin=f"44-00000{i}",
                         phone=f"555-555-03{i}0", eft_account=EFTAccount("999000196", f"30{i}"),
                         legal_business_name=f"Clinic {name}", primary_address=shared)
                for i, name in enumerate(["Alder", "Bay", "Cove", "Dune"])
            ]
            for app in apps:
                cp1.evaluate_application(app)
            density = lambda aid: "ADDR-HIGH-DENSITY-CLUSTER" in {
                e.code for e in cp1.get_latest_evaluation(aid).advisory_score.evidence_items
            }
            self.assertTrue(density("CO-0"))
            moved = make_app(1, application_id="CO-3-MOVE", npi=apps[3].npi, tin=apps[3].tin,
                             phone=apps[3].phone, eft_account=apps[3].eft_account,
                             legal_business_name=apps[3].legal_business_name, application_date="2026-02-02",
                             primary_address=AddressRecord("9 Far Road", city="Riverton", state="XX", zip5="00299"))
            cp1.evaluate_application(moved)
            self.assertFalse(density("CO-0"))
        finally:
            cp1.graph_store.close()


class TestStoreReleasesConnection(unittest.TestCase):
    """DEV-31: a discarded store closes its database."""

    def test_no_resource_warning_when_store_is_discarded(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            store = GraphStore()
            del store
            gc.collect()
        self.assertFalse([w for w in caught if issubclass(w.category, ResourceWarning)])


if __name__ == "__main__":
    unittest.main()
