"""Regression tests: name codes, phones, linked owners, PageRank hubs, ring re-scoring, and claims timing."""

from dataclasses import replace
from datetime import date, timedelta
import unittest

from ebv_detector.claims.patient_sharing import PatientMigrationDetector
from ebv_detector.config import ClaimsSignalConfig, EntityResolutionConfig, SystemConfig
from ebv_detector.entity_resolution.comparators import double_metaphone, phone_key
from ebv_detector.entity_resolution.fellegi_sunter import FellegiSunterResolver
from ebv_detector.entity_resolution.near_match_queue import AdjudicationAction, NearMatchQueue
from ebv_detector.graph.risk_propagation import SeedRiskPropagator
from ebv_detector.graph.schema import EdgeType, GraphEdge, GraphNode, NodeType
from ebv_detector.graph.store import GraphStore
from ebv_detector.graph.supernodes import SupernodeManager
from ebv_detector.models.entities import (
    ClaimRecord,
    EFTAccount,
    OwnershipEdge,
    PersonDisclosure,
    ProviderApplication,
    SeedRecord,
)
from ebv_detector.models.results import DecisionStatus, Layer1Decision, MatchResult
from ebv_detector.pipeline.checkpoint1 import Checkpoint1Pipeline
from ebv_detector.pipeline.checkpoint2 import Checkpoint2Pipeline
from ebv_detector.pipeline.layer2_advisory import Layer2AdvisoryEngine

from test_scoring_integrity import make_app


def codes(pkg):
    return {e.code for e in pkg.layer1_decision.verified_facts}


class TestNameCodes(unittest.TestCase):
    """The sound-alike code used for blocking must keep R and H."""

    def test_r_and_h_are_encoded(self):
        self.assertEqual(double_metaphone("Ray")[0], "R")
        self.assertEqual(double_metaphone("Harry")[0], "HR")
        self.assertEqual(double_metaphone("Hughes")[0][0], "H")

    def test_different_surnames_get_different_codes(self):
        found = {double_metaphone(n)[0] for n in ("Parker", "Baker", "Brook", "Pike")}
        self.assertEqual(len(found), 4)

    def test_sound_alike_spellings_still_agree(self):
        self.assertEqual(double_metaphone("Smith"), double_metaphone("Smyth"))
        self.assertEqual(double_metaphone("Bennett"), double_metaphone("Benet"))
        self.assertEqual(double_metaphone("Knight")[0], double_metaphone("Night")[0])

    def test_silent_h(self):
        self.assertEqual(double_metaphone("Shah")[0], "S")
        self.assertNotIn("H", double_metaphone("Johnson")[0])


class TestBlocking(unittest.TestCase):
    def person(self, last):
        return PersonDisclosure("Ray", last, "1111", "1970-01-01", "OWNER", 0.5)

    def test_both_codes_are_blocking_keys(self):
        keys = FellegiSunterResolver().generate_blocking_keys(make_app(1, disclosed_persons=[self.person("Smith")]))
        self.assertIn("SM0_RA", keys["person_phonetic"])
        self.assertIn("SMT_RA", keys["person_phonetic"])

    def test_configured_blocking_keys_are_used(self):
        a = make_app(1, device_fingerprint_id="DEV-1")
        b = make_app(2, device_fingerprint_id="DEV-1")
        on = FellegiSunterResolver()
        self.assertIn("device_id", on.generate_blocking_keys(a))
        off_cfg = replace(EntityResolutionConfig(), blocking_keys=["npi", "tin"])
        off = FellegiSunterResolver(off_cfg)
        self.assertNotIn("device_id", off.generate_blocking_keys(a))
        self.assertEqual(off.find_matches_in_cohort(a, [b]), [])

    def test_unused_settings_are_gone(self):
        cfg = EntityResolutionConfig()
        self.assertFalse(hasattr(cfg, "non_match_threshold"))
        self.assertFalse(hasattr(cfg, "levenshtein_max_dist"))

    def test_owner_names_with_nothing_in_common_count_against_the_match(self):
        resolver = FellegiSunterResolver()
        a = make_app(1, disclosed_persons=[PersonDisclosure("Ab", "Cd", "1111", "1970-01-01", "OWNER", 1.0)])
        b = make_app(2, disclosed_persons=[PersonDisclosure("Xy", "Zq", "2222", "1980-01-01", "OWNER", 1.0)])
        res = resolver.compare_pair(a, b, "test")
        self.assertIn("disclosed_person_name", res.field_level_comparisons)


class TestPhones(unittest.TestCase):
    """A leading country code must not hide a sanctioned phone."""

    def test_phone_key(self):
        self.assertEqual(phone_key("1-555-555-0299"), "5555550299")
        self.assertEqual(phone_key("+1 (555) 555-0299"), "5555550299")
        self.assertEqual(phone_key("12345"), "12345")
        self.assertEqual(phone_key(None), "")

    def test_country_code_still_matches_seed_in_layer1_and_graph(self):
        seed = SeedRecord("S-P", "PHONE", "555-555-0299", "STATE_CAF", "Excluded", "2024-01-01")
        for phone in ("555-555-0299", "1-555-555-0299", "+1 (555) 555-0299"):
            cp = Checkpoint1Pipeline(seeds=[seed])
            pkg = cp.evaluate_application(make_app(1, phone=phone))
            self.assertIn("L1-SEED-PHONE-MATCH", codes(pkg), phone)
            self.assertTrue(pkg.graph_paths_to_seeds, phone)


class TestLinkedExcludedOwner(unittest.TestCase):
    """An excluded person or company behind a holding company is an excluded owner."""

    def setUp(self):
        self.owner = PersonDisclosure("Dana", "Holt", "4321", "1970-05-05", "OWNER", 1.0)
        self.seed = SeedRecord("S-SSN", "SSN4_DOB", self.owner.ssn_dob_key, "OIG_LEIE", "Excluded", "2020-01-01")

    def test_person_linked_to_sanction_record_is_found_upstream(self):
        cp = Checkpoint1Pipeline(seeds=[self.seed])
        holdco = make_app(2, disclosed_persons=[self.owner], application_date="2026-01-01")
        cp.evaluate_application(holdco)
        cp.ingest_ownership_edges([OwnershipEdge(holdco.npi, "1800000001", 0.6, "2025-01-01")])
        pkg = cp.evaluate_application(make_app(1))
        self.assertIn("L1-INDIRECT-OWNERSHIP-EXCLUDED", codes(pkg))
        self.assertEqual(pkg.layer1_decision.status, DecisionStatus.GROUNDS_PENDING_HUMAN_DECISION)
        fact = next(e for e in pkg.layer1_decision.verified_facts if e.code == "L1-INDIRECT-OWNERSHIP-EXCLUDED")
        self.assertEqual(fact.fact_key, self.seed.sanction_fact_key)

    def test_company_linked_by_tax_id_is_found_upstream(self):
        tin_seed = SeedRecord("S-TIN", "TIN", "22-0000002", "SAM_GOV", "Debarred", "2020-01-01")
        cp = Checkpoint1Pipeline(seeds=[tin_seed])
        cp.evaluate_application(make_app(2, application_date="2026-01-01"))
        cp.ingest_ownership_edges([OwnershipEdge("1800000002", "1800000001", 0.3, "2025-01-01")])
        pkg = cp.evaluate_application(make_app(1))
        self.assertIn("L1-INDIRECT-OWNERSHIP-EXCLUDED", codes(pkg))

    def test_ended_sanction_does_not_count(self):
        ended = replace(self.seed, end_date="2025-06-30")
        cp = Checkpoint1Pipeline(seeds=[ended])
        holdco = make_app(2, disclosed_persons=[self.owner], application_date="2026-01-01")
        cp.evaluate_application(holdco)
        cp.ingest_ownership_edges([OwnershipEdge(holdco.npi, "1800000001", 0.6, "2025-01-01")])
        pkg = cp.evaluate_application(make_app(1))
        self.assertNotIn("L1-INDIRECT-OWNERSHIP-EXCLUDED", codes(pkg))

    def test_direct_owner_match_is_not_a_second_ground(self):
        cp = Checkpoint1Pipeline(seeds=[self.seed])
        pkg = cp.evaluate_application(make_app(1, disclosed_persons=[self.owner]))
        self.assertIn("L1-SEED-PERSON-EXCLUDED", codes(pkg))
        self.assertNotIn("L1-INDIRECT-OWNERSHIP-EXCLUDED", codes(pkg))
        self.assertEqual(len(pkg.layer1_decision.statutory_grounds), 1)


class TestLayer1AndLayer2Agree(unittest.TestCase):
    """Layer 2 must never suggest streamlined processing for an application Layer 1 sends to review."""

    def test_disclosed_prior_termination_has_points_and_an_action(self):
        pkg = Checkpoint1Pipeline().evaluate_application(make_app(1, prior_termination_disclosed=True))
        self.assertIn("L1-PRIOR-TERMINATION-DISCLOSED", codes(pkg))
        self.assertGreater(pkg.advisory_score.priority_score, 0.0)
        actions = pkg.advisory_score.recommended_review_actions
        self.assertTrue(any(a.startswith("VERIFY_PRIOR_TERMINATION") for a in actions))
        self.assertNotIn("STANDARD_STREAMLINED_PROCESSING", actions)
        self.assertIn("Layer 1 status: REVIEW_REQUIRED", pkg.advisory_score.explanation_summary)

    def test_review_with_no_scored_evidence_is_not_streamlined(self):
        engine = Layer2AdvisoryEngine(SystemConfig())
        decision = Layer1Decision("APP-1", DecisionStatus.REVIEW_REQUIRED, "HIGH",
                                  screening_actions_required=["UNANNOUNCED_PRE_ENROLLMENT_SITE_VISIT (42 CFR 455.432)"])
        pkg = engine.compute_advisory_package(make_app(1), decision, [])
        self.assertEqual(pkg.priority_score, 0.0)
        self.assertTrue(pkg.recommended_review_actions[0].startswith("COMPLETE_LAYER1_REVIEW"))
        self.assertIn("UNANNOUNCED_PRE_ENROLLMENT_SITE_VISIT", pkg.explanation_summary)

    def test_clean_application_is_still_streamlined(self):
        pkg = Checkpoint1Pipeline().evaluate_application(make_app(1))
        self.assertEqual(pkg.advisory_score.recommended_review_actions, ["STANDARD_STREAMLINED_PROCESSING"])
        self.assertNotIn("Layer 1 status", pkg.advisory_score.explanation_summary)


class TestPageRank(unittest.TestCase):

    def test_score_below_alert_threshold_adds_no_points(self):
        engine = Layer2AdvisoryEngine(SystemConfig())
        decision = Layer1Decision("APP-1", DecisionStatus.AUTO_APPROVE_ELIGIBLE, "LIMITED", can_auto_approve=True)
        low = engine.compute_advisory_package(make_app(1), decision, [], ppr_risk_score=0.01)
        self.assertEqual(low.priority_score, 0.0)
        high = engine.compute_advisory_package(make_app(1), decision, [], ppr_risk_score=0.3)
        self.assertGreater(high.priority_score, 0.0)

    def hub_graph(self):
        """A sanctioned record reachable only through a busy shared address; each client has its own phone."""
        store = GraphStore()
        store.add_node(GraphNode("SEED-1", NodeType.SEED, "Seed", is_seed=True, seed_source="OIG_LEIE"))
        store.add_node(GraphNode("HUB", NodeType.ADDRESS, "Busy suite"))
        store.add_edge(GraphEdge("SEED-1", "HUB", EdgeType.USES_ADDRESS))
        for i in range(8):
            store.add_node(GraphNode(f"P{i}", NodeType.PROVIDER, f"Client {i}"))
            store.add_node(GraphNode(f"PH{i}", NodeType.PHONE, f"Phone {i}"))
            store.add_edge(GraphEdge(f"P{i}", "HUB", EdgeType.USES_ADDRESS))
            store.add_edge(GraphEdge(f"P{i}", f"PH{i}", EdgeType.USES_PHONE))
        return store

    def test_hub_damping_lowers_risk_for_its_other_clients(self):
        store = self.hub_graph()
        plain = SeedRiskPropagator(store, SupernodeManager(store, degree_threshold=5, damping_factor=1.0))
        damped = SeedRiskPropagator(store, SupernodeManager(store, degree_threshold=5, damping_factor=0.1))
        before = plain.compute_personalized_pagerank()["P0"]
        after = damped.compute_personalized_pagerank()["P0"]
        self.assertLess(after, before * 0.2)
        store.close()

    def test_refiled_links_do_not_make_a_hub(self):
        store = GraphStore()
        mgr = SupernodeManager(store, degree_threshold=5)
        for i in range(3):
            for day in ("2025-01-01", "2025-06-01"):
                store.add_edge(GraphEdge(f"P{i}", "ADDR", EdgeType.USES_ADDRESS, effective_start=day))
        self.assertFalse(mgr.is_supernode("ADDR"))
        for i in range(3, 6):
            store.add_edge(GraphEdge(f"P{i}", "ADDR", EdgeType.USES_ADDRESS, effective_start="2026-03-01"))
        self.assertTrue(mgr.is_supernode("ADDR"))
        self.assertFalse(mgr.is_supernode("ADDR", as_of_date="2026-01-01"))
        store.close()


class TestRingRescoring(unittest.TestCase):
    """Re-scoring an earlier ring member must see the graph links later members filed."""

    def test_rescored_member_sees_later_members_links(self):
        tin_seed = SeedRecord("S-TIN", "TIN", "22-0000002", "SAM_GOV", "Debarred", "2020-01-01")
        cp = Checkpoint1Pipeline(seeds=[tin_seed])
        shared = dict(eft_account=EFTAccount("999000196", "777"), phone="555-555-0777")
        first = make_app(1, application_date="2026-02-01", **shared)
        cp.evaluate_application(first)
        self.assertFalse(cp.get_latest_evaluation(first.application_id).graph_paths_to_seeds)

        cp.evaluate_application(make_app(2, application_date="2026-03-01", **shared))
        rescored = cp.get_latest_evaluation(first.application_id)
        self.assertTrue(rescored.graph_paths_to_seeds)
        path_ev = next(e for e in rescored.advisory_score.evidence_items
                       if e.fact_key == tin_seed.sanction_fact_key)
        self.assertEqual(path_ev.details.get("graph_as_of_date"), "2026-03-01")
        # Possible grounds are still judged as of the member's own application date
        self.assertEqual(rescored.layer1_decision.statutory_grounds, [])


class TestCusum(unittest.TestCase):
    """A sustained climb raises its own alarm even when no single month is a ramp."""

    NPI = "1900000888"

    def setUp(self):
        self.cp2 = Checkpoint2Pipeline()
        for month in range(1, 7):
            for paid in (80_000.0, 90_000.0, 100_000.0):
                self.cp2.ramp_detector.register_peer_monthly_volume("FAMILY_PRACTICE", month, paid)

    def claims(self, months, paid):
        return [
            ClaimRecord(f"C-{m}-{i}", self.NPI, f"CLIN-{i}", f"BEN-{i}", f"2026-{m:02d}-{i + 1:02d}",
                        "99213", 1.0, paid / 10, 1.0)
            for m in months for i in range(10)
        ]

    def evaluate(self, claims):
        app = ProviderApplication("APP-C", self.NPI, "Drift Clinic", "56-1230009", service_category="FAMILY_PRACTICE")
        return self.cp2.evaluate_provider_early_billing(app, 4, claims)

    def test_four_months_at_z_about_2_5_alarm(self):
        sig = self.evaluate(self.claims(range(1, 5), 127_000.0))
        self.assertFalse(sig.ramp_result.is_ramp_anomaly)
        self.assertTrue(sig.ramp_result.cusum_alarm)
        ev = next(e for e in sig.total_evidence_items if e.code == "CP2-CUSUM-SUSTAINED-DRIFT")
        self.assertEqual(ev.details["drift_months"], ["2026-01", "2026-02", "2026-03", "2026-04"])
        self.assertEqual(sig.recommended_action, "RECOMMEND_ENHANCED_OVERSIGHT_DESK_AUDIT")

    def test_steady_billing_at_median_does_not_alarm(self):
        sig = self.evaluate(self.claims(range(1, 5), 90_000.0))
        self.assertFalse(sig.ramp_result.cusum_alarm)
        self.assertEqual(sig.total_evidence_items, [])


class TestPatientMigration(unittest.TestCase):
    SANCTIONED, TARGET = "1700000999", "1800000999"

    def run_detector(self, last_visit_at_sanctioned):
        det = PatientMigrationDetector(ClaimsSignalConfig())
        det.register_sanctioned_provider(self.SANCTIONED, "2026-01-01")
        claims = []
        for i in range(10):
            claims.append(ClaimRecord(f"S-{i}", self.SANCTIONED, "C", f"B-{i}", "2018-05-01", "T1019", 1, 50, 1))
            if last_visit_at_sanctioned:
                claims.append(ClaimRecord(f"S2-{i}", self.SANCTIONED, "C", f"B-{i}", last_visit_at_sanctioned,
                                          "T1019", 1, 50, 1))
            claims.append(ClaimRecord(f"T-{i}", self.TARGET, "C", f"B-{i}", "2026-01-20", "T1019", 1, 50, 1))
        det.ingest_claims(claims)
        det.ingest_claims(claims)  # Loading the same batch twice changes nothing
        return det.evaluate_patient_migration(self.TARGET)

    def test_one_old_visit_is_not_a_migration(self):
        self.assertEqual(self.run_detector(None), [])

    def test_patients_active_up_to_the_sanction_are_a_migration(self):
        ev = self.run_detector("2025-12-15")
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0].details["shared_patient_count"], 10)


class TestAdjudication(unittest.TestCase):

    @staticmethod
    def pair():
        return MatchResult("APP-A", "APP-B", match_score=6.0, posterior_prob=0.6, is_match=False,
                           is_near_match=True, blocking_key_matched="phone_clean")

    def test_void_and_end_date_confirm_one_entity(self):
        for action in (AdjudicationAction.VOID, AdjudicationAction.END_DATE, AdjudicationAction.LINK):
            queue = NearMatchQueue()
            item = queue.enqueue(self.pair())
            queue.adjudicate(item.item_id, action, "REV-1")
            self.assertTrue(queue.is_confirmed_link("APP-A", "APP-B"), action)
        queue = NearMatchQueue()
        item = queue.enqueue(self.pair())
        queue.adjudicate(item.item_id, AdjudicationAction.DECOUPLE, "REV-1")
        self.assertFalse(queue.is_confirmed_link("APP-A", "APP-B"))


if __name__ == "__main__":
    unittest.main()
