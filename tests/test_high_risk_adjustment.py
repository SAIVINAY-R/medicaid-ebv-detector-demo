"""42 CFR 455.450(e)(1): sanctioned providers are raised to High risk whatever their service category."""

from pathlib import Path
import re
import unittest

import ebv_detector.api
from ebv_detector.models.entities import AddressRecord, PersonDisclosure, ProviderApplication, SeedRecord
from ebv_detector.models.results import DecisionStatus
from ebv_detector.pipeline.checkpoint1 import Checkpoint1Pipeline
from ebv_detector.pipeline.layer1_rules import Layer1RulesEngine
from ebv_detector.synthetic.generator import SyntheticEBVGenerator

CODE = "L1-ACA-TIER-RAISED-TO-HIGH"


def make_app(**kw):
    values = dict(
        application_id="APP-1", npi="1900001001", legal_business_name="Alder Practice", tin="56-1000001",
        service_category="FAMILY_PRACTICE", formation_date="2015-01-01", application_date="2026-02-01",
        primary_address=AddressRecord("101 Oak St", city="Riverton", state="XX", zip5="00101"),
    )
    values.update(kw)
    return ProviderApplication(**values)


def decide(id_type="NPI", value="1900001001", source="OIG_LEIE", start="2024-01-01", end=None, **kw):
    seed = SeedRecord("S-1", id_type, value, source, "test sanction", start, end)
    return Layer1RulesEngine([seed]).evaluate_application(make_app(**kw))


class TestHighRiskAdjustment(unittest.TestCase):
    def assert_raised(self, dec, raised=True):
        self.assertEqual(dec.assigned_aca_risk_tier, "HIGH" if raised else "LIMITED")
        self.assertEqual(CODE in [e.code for e in dec.verified_facts], raised)
        self.assertEqual(any("FINGERPRINT" in a for a in dec.screening_actions_required), raised)

    def test_any_of_the_providers_own_identifiers(self):
        self.assert_raised(decide())
        self.assert_raised(decide("TIN", "561000001"))
        self.assert_raised(decide(value="1777777777", prior_enrolled_npi="1777777777"))

    def test_each_sanction_type(self):
        for source in ("OIG_LEIE", "LEIE", "SAM_GOV", "FOR_CAUSE_TERMINATION", "CMS_REVOCATION", "STATE_CAF"):
            self.assert_raised(decide(source=source))

    def test_ended_exclusion_counts_for_ten_years(self):
        dec = decide(start="2010-01-01", end="2016-02-01")  # Exactly 10 years before the application
        self.assert_raised(dec)
        self.assertEqual(dec.statutory_grounds, [])
        self.assertEqual(dec.status, DecisionStatus.REVIEW_REQUIRED)

        dec = decide(start="2010-01-01", end="2016-01-31")
        self.assert_raised(dec, False)
        self.assertEqual(dec.status, DecisionStatus.AUTO_APPROVE_ELIGIBLE)

    def test_lifted_suspension_and_future_sanction_do_not_count(self):
        self.assert_raised(decide(source="STATE_CAF", end="2025-12-31"), False)
        self.assert_raised(decide(start="2026-03-01"), False)

    def test_sanctioned_owner_is_not_the_provider(self):
        owner = PersonDisclosure("Pat", "Lee", "1234", "1970-01-01", "OWNER", 1.0)
        dec = decide("SSN4_DOB", "1234_1970-01-01", disclosed_persons=[owner])
        self.assert_raised(dec, False)
        self.assertEqual(dec.status, DecisionStatus.GROUNDS_PENDING_HUMAN_DECISION)

    def test_tier_adds_no_priority_points_and_is_audited(self):
        ended = SeedRecord("S-1", "TIN", "56-1000001", "OIG_LEIE", "x", "2010-01-01", "2020-01-01")
        pkg = Checkpoint1Pipeline(seeds=[ended]).evaluate_application(make_app())
        self.assertEqual(pkg.advisory_score.priority_score, 0.0)
        self.assertIn(CODE, pkg.audit_record.verified_fact_codes)


class TestParentOrganizationWeight(unittest.TestCase):
    def test_sanctioned_parent_outranks_an_unverified_one(self):
        def score_with_parent(parent):
            seed = SeedRecord("S-1", "TIN", "82-9912345", "OIG_LEIE", "x", "2024-01-01")
            pkg = Checkpoint1Pipeline(seeds=[seed]).evaluate_application(make_app(parent_organizations=[parent]))
            return pkg.advisory_score.priority_score

        self.assertEqual(score_with_parent("82-9912345"), 71.3)  # 5 points
        self.assertEqual(score_with_parent("ORG-UNKNOWN"), 39.3)  # 2 points


class TestDashboardCategories(unittest.TestCase):
    def test_every_preset_category_has_a_label(self):
        html = (Path(ebv_detector.api.__file__).parent / "static" / "index.html").read_text("utf-8")
        select = html.split("value={formData.service_category}", 1)[1].split("</select>", 1)[0]
        options = set(re.findall(r'<option value="([A-Z_]+)"', select))
        listed = set(re.findall(r"'([A-Z_]+)'", select.split("{!", 1)[1])) - {"service_category"}
        self.assertEqual(options, listed)  # The fallback entry must appear only for unlisted categories
        fraud = [a for a in SyntheticEBVGenerator(seed=42).generate_benchmark_suite().applications
                 if a.ground_truth_label == "EBV_FRAUD"]
        self.assertLessEqual({a.service_category for a in fraud}, options)


if __name__ == "__main__":
    unittest.main()
