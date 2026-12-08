"""Regression tests: suspension-review thresholds, missing peers, and patient migration direction."""

import unittest

from ebv_detector.api.server import EBVServer
from ebv_detector.models.entities import ClaimRecord, ProviderApplication
from ebv_detector.models.results import EvidenceSeverity
from ebv_detector.pipeline.checkpoint2 import Checkpoint2Pipeline

NEW, BAD = "1900000777", "1999000001"


def claim(i, npi=NEW, patient=None, day="2026-03-10", paid=10.0, **flags):
    return ClaimRecord(f"C-{npi}-{i}-{day}", npi, f"CLIN-{i}", patient or f"BEN-{npi}-{i}", day, "99213", 1.0, paid, 1.0, **flags)


def evaluate(cp2, claims, category="BEHAVIORAL_HEALTH"):
    app = ProviderApplication("APP-X", NEW, "Test Clinic", "56-1230000", service_category=category)
    return cp2.evaluate_provider_early_billing(app, 3, claims)


class TestHardEditEscalation(unittest.TestCase):

    def run_edits(self, flag, bad, total):
        return evaluate(Checkpoint2Pipeline(), [claim(i, **({flag: True} if i < bad else {})) for i in range(total)])

    def test_isolated_edit_gets_desk_audit_not_suspension_review(self):
        for flag in ("inpatient_overlap", "beneficiary_deceased"):
            for bad, total in ((1, 5000), (1, 20), (3, 5000)):
                with self.subTest(flag=flag, bad=bad, total=total):
                    sig = self.run_edits(flag, bad, total)
                    self.assertFalse(sig.trigger_payment_suspension)
                    self.assertFalse(sig.trigger_unannounced_site_visit)
                    self.assertEqual(sig.recommended_action, "RECOMMEND_ENHANCED_OVERSIGHT_DESK_AUDIT")
                    self.assertTrue(sig.total_evidence_items[0].verified_fact)  # Still recorded as a fact

    def test_repeated_edits_trigger_suspension_review(self):
        for flag in ("inpatient_overlap", "beneficiary_deceased"):
            for bad, total in ((3, 50), (25, 20000)):
                with self.subTest(flag=flag, bad=bad, total=total):
                    self.assertTrue(self.run_edits(flag, bad, total).trigger_payment_suspension)

    def test_single_impossible_day_vs_repeated(self):
        def days(n):
            return [ClaimRecord(f"C{i}", NEW, "CLIN", f"B{i}", f"2026-03-{i + 1:02d}", "H0015", 1.0, 10.0, 30.0)
                    for i in range(n)]
        self.assertFalse(evaluate(Checkpoint2Pipeline(), days(1)).trigger_payment_suspension)
        self.assertTrue(evaluate(Checkpoint2Pipeline(), days(3)).trigger_payment_suspension)


class TestPeerCohort(unittest.TestCase):

    def test_no_same_category_peers_means_no_ramp_claim(self):
        cp2 = Checkpoint2Pipeline()
        cp2.register_peer_volumes([("HOSPICE", 3, 50_000.0)] * 5)  # Other categories are not peers
        sig = evaluate(cp2, [claim(i, paid=10_000.0) for i in range(100)])
        self.assertTrue(sig.ramp_result.insufficient_cohort)
        self.assertFalse(sig.ramp_result.is_ramp_anomaly)
        self.assertEqual(sig.ramp_result.robust_z_score, 0.0)
        self.assertEqual([e.code for e in sig.total_evidence_items], ["CP2-RAMP-INSUFFICIENT-COHORT"])
        self.assertFalse(sig.trigger_payment_suspension)

    def test_small_volume_without_peers_is_clean(self):
        sig = evaluate(Checkpoint2Pipeline(), [claim(i) for i in range(20)])
        self.assertEqual(sig.total_evidence_items, [])

    def test_ramp_alone_recommends_site_visit_not_suspension_review(self):
        cp2 = Checkpoint2Pipeline()
        cp2.register_peer_volumes([("BEHAVIORAL_HEALTH", 3, v) for v in (80_000.0, 90_000.0, 100_000.0)])
        sig = evaluate(cp2, [claim(i, paid=30_000.0) for i in range(100)])
        self.assertEqual(sig.total_evidence_items[0].severity, EvidenceSeverity.CRITICAL)
        self.assertTrue(sig.trigger_unannounced_site_visit)
        self.assertFalse(sig.trigger_payment_suspension)


class TestPatientMigration(unittest.TestCase):

    def migrate(self, n, bad_day, new_day, sanction=None, own=0):
        cp2 = Checkpoint2Pipeline()
        cp2.register_sanctioned_provider(BAD, sanction)
        cp2.ingest_claims([claim(i, BAD, f"P{i}", bad_day) for i in range(n)])
        new_claims = [claim(i, NEW, f"P{i}", new_day) for i in range(n)]
        return evaluate(cp2, new_claims + [claim(1000 + i, day=new_day) for i in range(own)])

    def assert_migration(self, sig, expected):
        self.assertEqual(bool(sig.patient_migration_evidence), expected)
        self.assertEqual(sig.trigger_payment_suspension, expected)

    def test_block_moving_after_sanction_is_flagged(self):
        self.assert_migration(self.migrate(30, "2026-01-10", "2026-03-10", "2026-02-01"), True)

    def test_block_moving_shortly_before_sanction_is_flagged(self):
        self.assert_migration(self.migrate(30, "2026-01-10", "2026-03-10", "2026-04-15"), True)

    def test_move_long_before_sanction_is_not_flagged(self):
        self.assert_migration(self.migrate(30, "2026-01-10", "2026-03-10", "2027-01-01"), False)

    def test_patients_leaving_new_provider_are_not_flagged(self):
        self.assert_migration(self.migrate(30, "2026-05-01", "2026-03-10", "2026-02-01"), False)

    def test_old_clinic_history_does_not_hide_direction(self):
        """The sanctioned provider has older claims, but the shared patients saw the new provider first."""
        cp2 = Checkpoint2Pipeline()
        cp2.register_sanctioned_provider(BAD, "2026-02-01")
        cp2.ingest_claims([claim(i, BAD, f"OLD{i}", "2025-01-01") for i in range(5)])
        cp2.ingest_claims([claim(i, BAD, f"P{i}", "2026-05-01") for i in range(30)])
        self.assert_migration(evaluate(cp2, [claim(i, NEW, f"P{i}", "2026-03-10") for i in range(30)]), False)

    def test_few_patients_or_small_share_are_not_flagged(self):
        self.assert_migration(self.migrate(1, "2026-01-10", "2026-03-10", "2026-02-01"), False)
        self.assert_migration(self.migrate(9, "2026-01-10", "2026-03-10", "2026-02-01"), False)
        self.assert_migration(self.migrate(10, "2026-01-10", "2026-03-10", "2026-02-01"), True)
        self.assert_migration(self.migrate(10, "2026-01-10", "2026-03-10", "2026-02-01", own=90), False)

    def test_undated_visits_are_not_counted(self):
        self.assert_migration(self.migrate(30, "", "2026-03-10", "2026-02-01"), False)


class TestClaimsScreen(unittest.TestCase):

    CLEAN = {"npi": NEW, "service_category": "BEHAVIORAL_HEALTH", "total_paid_30d": 80000, "max_daily_hours": 8,
             "inpatient_overlaps": 0, "post_mortem_claims": 0, "migrating_patients": 0}

    def test_one_run_does_not_affect_the_next(self):
        srv = EBVServer()
        self.assertTrue(srv.evaluate_claims(dict(self.CLEAN, migrating_patients=30))["trigger_payment_suspension"])
        after = srv.evaluate_claims(self.CLEAN)
        self.assertEqual(after["evidence_items"], [])
        self.assertEqual(after["surveillance_priority_score"], 0.0)

    def test_migrating_patients_do_not_create_impossible_hours(self):
        res = EBVServer().evaluate_claims(dict(self.CLEAN, migrating_patients=60))
        self.assertEqual(res["ramp_result"]["impossible_hours_count"], 0)

    def test_screen_uses_demo_peers(self):
        res = EBVServer().evaluate_claims(dict(self.CLEAN, total_paid_30d=3_000_000))
        self.assertFalse(res["ramp_result"]["insufficient_cohort"])
        self.assertTrue(res["ramp_result"]["is_ramp_anomaly"])


if __name__ == "__main__":
    unittest.main()
