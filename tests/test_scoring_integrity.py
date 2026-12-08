"""Scoring integrity tests: dates, categories, benchmark honesty, the combined auto-approve gate,
fact keys, claims scope, and clinician exclusion checks."""

import copy
import unittest

from ebv_detector.claims.billing_rules import evaluate_hard_billing_edits
from ebv_detector.claims.ramp_detector import BillingRampDetector, monthly_paid_totals
from ebv_detector.config import SystemConfig
from ebv_detector.entity_resolution.fellegi_sunter import FellegiSunterResolver
from ebv_detector.evaluation.harness import EvaluationHarness
from ebv_detector.models.dates import normalize_date, parse_date
from ebv_detector.models.entities import (
    AddressRecord,
    ClaimRecord,
    EFTAccount,
    OwnershipEdge,
    ProviderApplication,
    SeedRecord,
)
from ebv_detector.models.results import (
    AdvisoryScore,
    DecisionStatus,
    EvidenceItem,
    EvidenceSeverity,
    Layer1Decision,
)
from ebv_detector.pipeline.checkpoint1 import Checkpoint1Pipeline
from ebv_detector.pipeline.checkpoint2 import Checkpoint2Pipeline
from ebv_detector.pipeline.layer1_rules import Layer1RulesEngine
from ebv_detector.pipeline.layer2_advisory import Layer2AdvisoryEngine
from ebv_detector.synthetic.generator import SyntheticEBVGenerator


def make_app(i=1, **overrides):
    """Clean, established, Limited-tier provider."""
    fields = dict(
        application_id=f"APP-R{i}",
        npi=f"180000000{i}",
        legal_business_name=["", "Cedar Family Clinic", "Pine Pediatrics", "Birch Internal Medicine"][i],
        tin=f"22-000000{i}",
        service_category="FAMILY_PRACTICE",
        formation_date="2010-01-01",
        application_date="2026-02-01",
        phone=f"555-555-020{i}",
        primary_address=AddressRecord(f"{i}0 Cedar Road", city="Riverton", state="XX", zip5=f"0020{i}"),
        eft_account=EFTAccount("999000196", f"200{i}"),
    )
    fields.update(overrides)
    return ProviderApplication(**fields)


def npi_seed(npi="1800000099", effective="2025-01-01", end=None, source="OIG_LEIE"):
    return SeedRecord("SEED-R", "NPI", npi, source, "Excluded", effective, end)


def claim(i, npi="1800000001", clinician="1800000050", hours=1.0, paid=100.0, day="2026-03-10", claim_id=None):
    return ClaimRecord(
        claim_id=claim_id or f"C-{npi}-{i}", billing_provider_npi=npi, rendering_clinician_npi=clinician,
        beneficiary_id=f"B-{i}", service_date=day, procedure_code="T1019", units_billed=1.0,
        paid_amount=paid, service_hours=hours,
    )


class TestDates(unittest.TestCase):
    """dates compared as text could hide an active exclusion."""

    def test_common_formats_become_iso(self):
        for raw in ("2026-11-01", "11/01/2026", "2026/11/01", "20261101", "2026-11-01T09:30:00Z", "2026-11-01 09:30"):
            with self.subTest(raw=raw):
                self.assertEqual(normalize_date(raw), "2026-11-01")
        self.assertIsNone(parse_date("not a date"))
        self.assertEqual(normalize_date("not a date"), "not a date")

    def test_us_format_application_date_still_finds_active_exclusion(self):
        engine = Layer1RulesEngine([npi_seed(npi="1800000001")])
        dec = engine.evaluate_application(make_app(1, application_date="11/01/2026"))
        self.assertEqual(dec.status, DecisionStatus.GROUNDS_PENDING_HUMAN_DECISION)
        self.assertIn("L1-SEED-NPI-MATCH", [e.code for e in dec.verified_facts])

    def test_us_format_end_date_expires_the_sanction(self):
        engine = Layer1RulesEngine([npi_seed(npi="1800000001", effective="01/01/2020", end="12/31/2020")])
        dec = engine.evaluate_application(make_app(1, application_date="2026-02-01"))
        self.assertNotIn("L1-SEED-NPI-MATCH", [e.code for e in dec.verified_facts])

    def test_unreadable_application_date_fails_closed_and_is_flagged(self):
        engine = Layer1RulesEngine([npi_seed(npi="1800000001", effective="2030-01-01")])
        dec = engine.evaluate_application(make_app(1, application_date="sometime"))
        codes = [e.code for e in dec.verified_facts]
        self.assertIn("L1-INVALID-APPLICATION-DATE", codes)
        self.assertIn("L1-SEED-NPI-MATCH", codes)  # Treated as active rather than skipped
        self.assertFalse(dec.can_auto_approve)

    def test_ten_year_lookback_uses_real_dates(self):
        ended_9_years_ago = npi_seed(npi="1800000001", effective="2010-01-01", end="02/01/2017")
        ended_11_years_ago = npi_seed(npi="1800000001", effective="2010-01-01", end="02/01/2015")
        for seed, expected in ((ended_9_years_ago, "HIGH"), (ended_11_years_ago, "LIMITED")):
            with self.subTest(end=seed.end_date):
                tier, _ = Layer1RulesEngine([seed]).assign_aca_risk_tier(make_app(1))
                self.assertEqual(tier, expected)

    def test_claim_dates_are_grouped_by_real_month(self):
        totals = monthly_paid_totals([claim(1, day="03/15/2026", paid=10.0), claim(2, day="2026-03-20", paid=5.0)])
        self.assertEqual(totals, {"2026-03": 15.0})


class TestServiceCategory(unittest.TestCase):
    """the tier, the facility address rule, and ramp peers must read a category the same way."""

    def test_facility_rule_and_tier_agree_on_spelling(self):
        home = AddressRecord("12 Elm Street", city="Riverton", state="XX", zip5="00201", rdi="RESIDENTIAL")
        for spelling in ("Adult Day Care", "ADULT_DAY_CARE", "adult-day care"):
            with self.subTest(spelling=spelling):
                dec = Layer1RulesEngine().evaluate_application(
                    make_app(1, service_category=spelling, primary_address=home)
                )
                self.assertEqual(dec.assigned_aca_risk_tier, "MODERATE")
                self.assertIn("L1-ADDR-FACILITY-RESIDENTIAL-MISMATCH", [e.code for e in dec.verified_facts])

    def test_ramp_peers_are_found_whatever_the_spelling(self):
        detector = BillingRampDetector()
        for paid in (50_000.0, 60_000.0, 70_000.0):
            detector.register_peer_monthly_volume("HOME_HEALTH", 3, paid)
        res = detector.evaluate_provider_claims("1800000001", "Home Health", 3, [claim(1, paid=60_000.0)])
        self.assertFalse(res.insufficient_cohort)


class TestBenchmarkHonesty(unittest.TestCase):
    """labels must not feed scoring, and tier review is not detection."""

    def test_flipping_a_label_does_not_change_any_score(self):
        ds = SyntheticEBVGenerator(seed=42).generate_benchmark_suite()
        flipped = copy.deepcopy(ds)
        for app_id, label in flipped.ground_truth.items():
            flipped.ground_truth[app_id] = "LEGITIMATE" if label == "EBV_FRAUD" else "EBV_FRAUD"
        scores = lambda report: {r["application_id"]: r["unified_priority_score"] for r in report.detailed_results}
        self.assertEqual(
            scores(EvaluationHarness().run_benchmark(ds)), scores(EvaluationHarness().run_benchmark(flipped))
        )

    def test_tier_review_is_reported_apart_from_detection(self):
        report = EvaluationHarness().run_benchmark()
        clean_moderate = [
            r for r in report.detailed_results
            if r["ground_truth"] == "LEGITIMATE" and r["aca_risk_tier"] == "MODERATE"
        ]
        self.assertTrue(clean_moderate)
        for row in clean_moderate:
            self.assertEqual(row["layer1_status"], DecisionStatus.REVIEW_REQUIRED.value)  # Tier review
            self.assertFalse(row["is_flagged"])                                         # Not detection

    def test_scores_are_taken_at_decision_time(self):
        report = EvaluationHarness().run_benchmark()
        late = [r for r in report.detailed_results if not r["is_flagged"] and r["flagged_after_rescoring"]]
        self.assertEqual(len(late), report.detected_after_rescoring)
        self.assertTrue(all(r["ground_truth"] == "EBV_FRAUD" for r in late))


class TestCombinedGate(unittest.TestCase):
    """a high advisory score must stop auto-approval."""

    def gate(self, priority):
        dec = Layer1Decision("APP-G", DecisionStatus.AUTO_APPROVE_ELIGIBLE, "LIMITED", can_auto_approve=True)
        Checkpoint1Pipeline()._apply_advisory_hold(dec, AdvisoryScore("APP-G", priority, "HIGH"))
        return dec

    def test_high_band_score_goes_to_review(self):
        dec = self.gate(40.0)
        self.assertEqual(dec.status, DecisionStatus.REVIEW_REQUIRED)
        self.assertFalse(dec.can_auto_approve)
        self.assertEqual(dec.statutory_grounds, [])  # The score never creates a ground

    def test_lower_score_keeps_auto_approval(self):
        dec = self.gate(39.9)
        self.assertEqual(dec.status, DecisionStatus.AUTO_APPROVE_ELIGIBLE)
        self.assertTrue(dec.can_auto_approve)


class TestFactKeys(unittest.TestCase):
    """one sanction reached several ways counts once; different address reasons count separately."""

    def test_sanctioned_indirect_owner_counts_once(self):
        seed = SeedRecord("SEED-OWN", "NPI", "1800000099", "OIG_LEIE", "Excluded owner", "2020-01-01")
        cp1 = Checkpoint1Pipeline(seeds=[seed])
        cp1.ingest_ownership_edges([
            OwnershipEdge("1800000099", "ORG-HOLDING", 0.6),
            OwnershipEdge("ORG-HOLDING", "1800000001", 1.0),
        ])
        pkg = cp1.evaluate_application(make_app(1))
        items = [e for e in pkg.advisory_score.evidence_items if e.fact_key == "SANCTION:1800000099"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].code, "L1-INDIRECT-OWNERSHIP-EXCLUDED")
        self.assertIn("GRAPH-PATH-TO-SANCTIONED-SEED", items[0].details["also_supported_by"])
        # Only the ownership fact scores; the graph path adds nothing on top
        self.assertEqual(set(pkg.advisory_score.feature_contributions), {"ownership"})

    def test_mailbox_and_crowded_address_are_separate_facts(self):
        def item(code, reason, weight_family="ADDRESS"):
            return EvidenceItem(code, code, "ADDRESS", EvidenceSeverity.HIGH, True, f"ADDR:1 MAIN ST:{reason}",
                                weight_family, {"provider_count": 5})
        score = Layer2AdvisoryEngine().compute_advisory_package(
            make_app(1), Layer1Decision("APP-R1", DecisionStatus.REVIEW_REQUIRED, "LIMITED"),
            [item("L1-ADDR-CMRA-PROHIBITED", "CMRA"), item("ADDR-HIGH-DENSITY-CLUSTER", "DENSITY")],
        )
        self.assertEqual(len(score.evidence_items), 2)

    def test_mailbox_types_on_one_address_count_once(self):
        mailbox = AddressRecord("5 Main St", "PMB 101", "Riverton", "XX", "00201", is_cmra=True, is_pmb=True)
        pkg = Checkpoint1Pipeline().evaluate_application(make_app(1, primary_address=mailbox))
        keys = [e.fact_key for e in pkg.advisory_score.evidence_items if e.fact_key.endswith(":MAILBOX")]
        self.assertEqual(len(keys), 1)

    def test_ownership_just_under_five_percent_is_not_rounded_up(self):
        seed = SeedRecord("SEED-OWN", "NPI", "1800000099", "OIG_LEIE", "Excluded owner", "2020-01-01")
        cp1 = Checkpoint1Pipeline(seeds=[seed])
        cp1.ingest_ownership_edges([
            OwnershipEdge("1800000099", "ORG-HOLDING", 0.0999),
            OwnershipEdge("ORG-HOLDING", "1800000001", 0.5),  # 4.995% in total
        ])
        pkg = cp1.evaluate_application(make_app(1))
        owner = [r for r in pkg.indirect_ownership if r.upstream_entity_id == "1800000099"][0]
        self.assertFalse(owner.meets_5pct_statutory_threshold)
        self.assertEqual(pkg.layer1_decision.statutory_grounds, [])


class TestClaimsScope(unittest.TestCase):
    """only the provider's own claims count, once each; blank clinician IDs are not one person."""

    def test_other_providers_claims_and_duplicates_are_dropped(self):
        batch = [claim(1, paid=100.0), claim(1, paid=100.0), claim(2, npi="1800000002", paid=900_000.0)]
        res = BillingRampDetector().evaluate_provider_claims("1800000001", "HCBS", 3, batch)
        self.assertEqual(res.total_paid_30d, 100.0)
        self.assertEqual(res.claims_evaluated, 1)
        self.assertEqual(res.other_provider_claims_dropped, 1)
        self.assertEqual(res.duplicate_claims_dropped, 1)

    def test_checkpoint2_ignores_another_providers_hard_edits(self):
        other = [claim(i, npi="1800000002", clinician="X", hours=30.0) for i in range(5)]
        pkg = Checkpoint2Pipeline().evaluate_provider_early_billing(make_app(1), 3, [claim(1)] + other)
        self.assertEqual(pkg.ramp_result.impossible_hours_count, 0)
        self.assertEqual(pkg.recommended_action, "CONTINUE_STANDARD_MONITORING")

    def test_aides_without_rendering_npi_are_not_added_together(self):
        aides = [claim(i, clinician="", hours=6.0) for i in range(6)]  # 36 hours, six people
        _, impossible, _, _ = evaluate_hard_billing_edits(aides)
        self.assertEqual(impossible, 0)
        res = BillingRampDetector().evaluate_provider_claims("1800000001", "HCBS", 3, aides)
        self.assertEqual(res.unattributed_hours_claims, 6)

    def test_one_named_clinician_over_24_hours_is_still_caught(self):
        _, impossible, _, _ = evaluate_hard_billing_edits([claim(i, hours=10.0) for i in range(3)])
        self.assertEqual(impossible, 1)


class TestClinicianExclusions(unittest.TestCase):
    """rendering and supervising clinicians are checked against sanction records."""

    def test_excluded_rendering_or_supervising_clinician_is_a_possible_ground(self):
        for field_name in ("rendering_clinician_npis", "supervising_clinician_npis"):
            with self.subTest(field=field_name):
                cp1 = Checkpoint1Pipeline(seeds=[npi_seed()])
                pkg = cp1.evaluate_application(make_app(1, **{field_name: ["1800000099"]}))
                dec = pkg.layer1_decision
                self.assertEqual(dec.status, DecisionStatus.GROUNDS_PENDING_HUMAN_DECISION)
                self.assertFalse(dec.can_auto_approve)
                self.assertIn("L1-SEED-CLINICIAN-NPI-MATCH", [e.code for e in dec.verified_facts])
                self.assertGreater(pkg.advisory_score.priority_score, 0.0)
                # The graph now links the clinician to the record; the path shares the fact key
                keys = [e.fact_key for e in pkg.advisory_score.evidence_items]
                self.assertEqual(keys.count("SANCTION:1800000099"), 1)

    def test_ended_clinician_exclusion_is_ignored(self):
        cp1 = Checkpoint1Pipeline(seeds=[npi_seed(end="2022-01-01")])
        pkg = cp1.evaluate_application(make_app(1, rendering_clinician_npis=["1800000099"]))
        self.assertEqual(pkg.layer1_decision.status, DecisionStatus.AUTO_APPROVE_ELIGIBLE)


class TestSharedVendorDevice(unittest.TestCase):
    """A single shared device (credentialing vendor) is not enough to queue two applicants as one identity."""

    def test_device_alone_does_not_queue(self):
        a = make_app(1, device_fingerprint_id="DEV-VENDOR",
                     primary_address=AddressRecord("4120 Willow Bend Rd", city="Riverton", state="XX", zip5="00411"))
        b = make_app(2, device_fingerprint_id="DEV-VENDOR",
                     primary_address=AddressRecord("77 Granite Mill St", city="Fairview", state="XX", zip5="00532"))
        res = FellegiSunterResolver().compare_pair(a, b, "device_id")
        self.assertFalse(res.is_match)
        self.assertFalse(res.is_near_match)


if __name__ == "__main__":
    unittest.main()
