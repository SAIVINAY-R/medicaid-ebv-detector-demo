"""Regression tests: ACA tier coverage, Layer 1 graph links, and near-match corroboration."""

import unittest

from ebv_detector.entity_resolution.fellegi_sunter import FellegiSunterResolver
from ebv_detector.evaluation.harness import EvaluationHarness
from ebv_detector.models.entities import (
    AddressRecord,
    EFTAccount,
    OwnershipEdge,
    PersonDisclosure,
    ProviderApplication,
    SeedRecord,
)
from ebv_detector.models.results import DecisionStatus
from ebv_detector.pipeline.checkpoint1 import Checkpoint1Pipeline
from ebv_detector.pipeline.layer1_rules import Layer1RulesEngine
from ebv_detector.synthetic.generator import SyntheticEBVGenerator

NAMES = ["", "Zebra Pediatrics", "Quartz Orthopedics", "Maple Family Doctors"]


def make_app(i, **overrides):
    """Clean, established, limited-tier provider sharing nothing with other values of i."""
    fields = dict(
        application_id=f"APP-{i}",
        npi=f"170000000{i}",
        legal_business_name=NAMES[i],
        tin=f"11-000000{i}",
        service_category="FAMILY_PRACTICE",
        formation_date="2010-01-01",
        application_date="2026-02-01",
        phone=f"555-555-010{i}",
        primary_address=AddressRecord(
            f"{i}{i}{i} {NAMES[i]} Road", city=["", "Riverton", "Ashford", "Harborview"][i], state="XX", zip5=f"0010{i}"
        ),
        eft_account=EFTAccount("999000196", f"100{i}"),
    )
    fields.update(overrides)
    return ProviderApplication(**fields)


def owner(first="Alex", last="Morgan", ssn="1234", dob="1970-01-01"):
    return PersonDisclosure(first, last, ssn, dob, "OWNER", 1.0)


class TestAcaTierCoverage(unittest.TestCase):

    def setUp(self):
        self.engine = Layer1RulesEngine()

    def evaluate(self, category):
        return self.engine.evaluate_application(make_app(1, service_category=category))

    def test_target_services_are_never_auto_approved(self):
        expected = {
            "NEMT": "HIGH",
            "Non-Emergency Medical Transportation": "HIGH",
            "HCBS": "HIGH",
            "PERSONAL_CARE_SERVICES": "HIGH",
            "INTENSIVE_OUTPATIENT": "MODERATE",
            "PARTIAL_HOSPITALIZATION": "MODERATE",
            "CRISIS_STABILIZATION_CENTER": "MODERATE",
            "ADULT_DAY": "MODERATE",
            "ADULT_DAY_CARE": "MODERATE",
            "substance use": "MODERATE",
            "PEER_SUPPORT": "MODERATE",
            "HOUSING_STABILIZATION": "MODERATE",
            "AUTISM_ABA": "MODERATE",
        }
        for category, tier in expected.items():
            with self.subTest(category=category):
                dec = self.evaluate(category)
                self.assertEqual(dec.assigned_aca_risk_tier, tier)
                self.assertEqual(dec.status, DecisionStatus.REVIEW_REQUIRED)
                self.assertFalse(dec.can_auto_approve)

    def test_unrecognized_category_goes_to_review_without_score_points(self):
        for category in ("SOMETHING_NEW", "", "LABATORY"):  # "LABATORY" contains "ABA" but is not ABA
            with self.subTest(category=category):
                dec = self.evaluate(category)
                self.assertEqual(dec.status, DecisionStatus.REVIEW_REQUIRED)
                self.assertFalse(dec.can_auto_approve)
                self.assertIn("L1-UNCLASSIFIED-SERVICE-CATEGORY", [e.code for e in dec.verified_facts])

        pkg = Checkpoint1Pipeline().evaluate_application(make_app(1, service_category="SOMETHING_NEW"))
        self.assertEqual(pkg.advisory_score.priority_score, 0.0)

    def test_known_limited_category_stays_auto_approve_eligible(self):
        dec = self.evaluate("Family Practice")
        self.assertEqual(dec.assigned_aca_risk_tier, "LIMITED")
        self.assertTrue(dec.can_auto_approve)


class TestLayer1GraphLinks(unittest.TestCase):

    def evaluate_against_excluded_provider(self, excluded_overrides, applicant_overrides, **seed_overrides):
        seed = SeedRecord(
            seed_id="SEED-X", identifier_type="NPI", identifier_value="1700000002", source="OIG_LEIE",
            reason="Excluded", effective_date="2020-01-01", **seed_overrides
        )
        cp1 = Checkpoint1Pipeline(seeds=[seed])
        cp1.evaluate_application(make_app(2, **excluded_overrides))
        return cp1.evaluate_application(make_app(1, **applicant_overrides))

    def assert_review_from_link(self, pkg):
        dec = pkg.layer1_decision
        self.assertEqual(dec.status, DecisionStatus.REVIEW_REQUIRED)
        self.assertFalse(dec.can_auto_approve)
        self.assertEqual(dec.statutory_grounds, [])  # A link is a review trigger, not a denial ground
        self.assertIn("L1-GRAPH-LINK-TO-SANCTIONED-SEED", [e.code for e in dec.verified_facts])

    def test_shared_owner_bank_or_phone_with_excluded_provider_requires_review(self):
        links = {
            "owner": {"disclosed_persons": [owner()]},
            "bank": {"eft_account": EFTAccount("999000196", "SHARED")},
            "phone": {"phone": "555-555-7777"},
        }
        for name, shared in links.items():
            with self.subTest(link=name):
                self.assert_review_from_link(self.evaluate_against_excluded_provider(shared, shared))

    def test_shared_address_does_not_hide_longer_owner_path(self):
        addr = AddressRecord("500 Shared Plaza", city="Riverton", state="XX", zip5="00101")
        seed = SeedRecord("SEED-X", "NPI", "1700000002", "OIG_LEIE", "Excluded", "2020-01-01")
        cp1 = Checkpoint1Pipeline(seeds=[seed])
        # 3 hops via common ownership (applicant, parent, top company, excluded) vs 2 hops via the address
        cp1.ingest_ownership_edges([
            OwnershipEdge("ORG-PARENT", "1700000001", 0.5),
            OwnershipEdge("ORG-TOP", "ORG-PARENT", 0.5),
            OwnershipEdge("ORG-TOP", "1700000002", 0.5),
        ])
        cp1.evaluate_application(make_app(2, primary_address=addr))
        pkg = cp1.evaluate_application(make_app(1, primary_address=addr))
        self.assertEqual(pkg.graph_paths_to_seeds[0].hops, 2)
        self.assert_review_from_link(pkg)

    def test_shared_address_alone_stays_advisory(self):
        shared = {"primary_address": AddressRecord("500 Shared Plaza", city="Riverton", state="XX", zip5="00101")}
        pkg = self.evaluate_against_excluded_provider(shared, shared)
        dec = pkg.layer1_decision
        # Not a Layer 1 fact and not a ground...
        self.assertEqual(dec.statutory_grounds, [])
        self.assertNotIn("L1-GRAPH-LINK-TO-SANCTIONED-SEED", [e.code for e in dec.verified_facts])
        # ...but the score is in the HIGH band, so it is not auto-approved either
        self.assertGreaterEqual(pkg.advisory_score.priority_score, 40.0)
        self.assertEqual(dec.status, DecisionStatus.REVIEW_REQUIRED)
        self.assertFalse(dec.can_auto_approve)
        self.assertTrue(any(a.startswith("HUMAN_REVIEW_ADVISORY_PRIORITY") for a in dec.screening_actions_required))

    def test_ended_sanction_does_not_create_link(self):
        shared = {"disclosed_persons": [owner()]}
        pkg = self.evaluate_against_excluded_provider(shared, shared, end_date="2022-01-01")
        self.assertEqual(pkg.layer1_decision.status, DecisionStatus.AUTO_APPROVE_ELIGIBLE)

    def test_missing_identity_data_does_not_link_unrelated_applicants(self):
        pkg = self.evaluate_against_excluded_provider(
            {"disclosed_persons": [owner("Robin", "Vance", "", "")], "phone": "N/A"},
            {"disclosed_persons": [owner("Casey", "Holt", "", "")], "phone": "N/A"},
        )
        self.assertEqual(pkg.graph_paths_to_seeds, [])
        self.assertEqual(pkg.layer1_decision.status, DecisionStatus.AUTO_APPROVE_ELIGIBLE)

    def test_layer1_link_does_not_add_points_on_top_of_graph_path(self):
        shared = {"eft_account": EFTAccount("999000196", "SHARED")}
        pkg = self.evaluate_against_excluded_provider(shared, shared)
        link_items = [e for e in pkg.advisory_score.evidence_items if e.fact_key == "SANCTION:1700000002"]
        self.assertEqual([e.code for e in link_items], ["GRAPH-PATH-TO-SANCTIONED-SEED"])
        self.assertEqual(link_items[0].details["also_supported_by"], ["L1-GRAPH-LINK-TO-SANCTIONED-SEED"])


class TestNearMatchCorroboration(unittest.TestCase):

    def setUp(self):
        self.resolver = FellegiSunterResolver()

    def test_similar_owner_name_and_street_is_not_a_near_match(self):
        a = make_app(
            1, disclosed_persons=[owner(ssn="1111", dob="1965-03-15")],
            primary_address=AddressRecord("1000 Medical Arts Way", "Suite 200", "Riverton", "XX", "00110"),
        )
        b = make_app(
            2, disclosed_persons=[owner(ssn="2222", dob="1980-07-15")],
            primary_address=AddressRecord("2200 Medical Arts Way", "Suite 240", "Riverton", "XX", "00110"),
        )
        res = self.resolver.compare_pair(a, b, "person_phonetic")
        self.assertGreater(res.field_level_comparisons["address"], 0.88)  # The fuzzy match that used to trigger it
        self.assertFalse(res.is_near_match)
        self.assertEqual(res.recommended_action, "DO_NOT_LINK")

    def test_clean_synthetic_clinics_score_zero_and_queue_nothing(self):
        ds = SyntheticEBVGenerator(seed=42).generate_benchmark_suite()
        cp1 = Checkpoint1Pipeline()
        legit = [a for a in ds.applications if a.ground_truth_label == "LEGITIMATE"]
        for app in legit:
            cp1.evaluate_application(app)
        self.assertEqual(cp1.near_match_queue.get_pending_items(), [])
        for app in legit:
            self.assertEqual(cp1.get_latest_evaluation(app.application_id).advisory_score.priority_score, 0.0)

    def test_reentry_with_new_ids_is_still_queued(self):
        addr = AddressRecord("77 Harbor Street", "Suite 5", "Riverton", "XX", "00101")
        cases = {
            "same bank account and owner name": (
                dict(eft_account=EFTAccount("999000196", "SHARED"), disclosed_persons=[owner(ssn="1111")]),
                dict(eft_account=EFTAccount("999000196", "SHARED"), disclosed_persons=[owner(ssn="2222")]),
            ),
            "same business name and address": (
                dict(legal_business_name="Harbor Recovery LLC", primary_address=addr),
                dict(legal_business_name="Harbor Recovery Inc", primary_address=addr),
            ),
            "same owner name at identical address": (
                dict(primary_address=addr, disclosed_persons=[owner(ssn="1111")]),
                dict(primary_address=addr, disclosed_persons=[owner(ssn="2222")]),
            ),
        }
        for name, (first, second) in cases.items():
            with self.subTest(case=name):
                res = self.resolver.compare_pair(make_app(1, **first), make_app(2, **second), "test")
                self.assertTrue(res.hard_conflict)
                self.assertFalse(res.is_match)
                self.assertTrue(res.is_near_match)

    def test_benchmark_catches_every_target_without_false_positives(self):
        report = EvaluationHarness().run_benchmark()
        self.assertEqual(report.true_positives + report.detected_after_rescoring, report.total_fraud_entities)
        self.assertEqual(report.false_positives, 0)


if __name__ == "__main__":
    unittest.main()
