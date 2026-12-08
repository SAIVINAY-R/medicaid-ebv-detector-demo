"""Regression tests: billing ramp compares each month, not the whole claims history, with monthly peers."""

import unittest

from ebv_detector.claims.ramp_detector import monthly_paid_totals
from ebv_detector.models.entities import ClaimRecord, ProviderApplication
from ebv_detector.pipeline.checkpoint2 import Checkpoint2Pipeline

NPI = "1900000777"


def month_claims(month, total, n=30):
    """n one-hour claims on separate days and clinicians, adding up to total."""
    return [
        ClaimRecord(f"C-{month}-{i}", NPI, f"CLIN-{i}", f"BEN-{i}", f"{month}-{i % 28 + 1:02d}" if month else "",
                    "99213", 1.0, total / n, 1.0)
        for i in range(n)
    ]


class TestMonthlyBillingRamp(unittest.TestCase):

    def setUp(self):
        self.cp2 = Checkpoint2Pipeline()
        for month in range(1, 7):
            for paid in (80_000.0, 90_000.0, 100_000.0):
                self.cp2.ramp_detector.register_peer_monthly_volume("FAMILY_PRACTICE", month, paid)

    def evaluate(self, claims, months_enrolled=6):
        app = ProviderApplication("APP-RAMP", NPI, "Steady Clinic", "56-1230000", service_category="FAMILY_PRACTICE")
        return self.cp2.evaluate_provider_early_billing(app, months_enrolled, claims)

    def test_six_months_at_peer_median_is_not_a_ramp(self):
        claims = [c for m in range(1, 7) for c in month_claims(f"2026-{m:02d}", 90_000.0)]
        sig = self.evaluate(claims)
        self.assertAlmostEqual(sig.ramp_result.total_paid_30d, 90_000.0, places=2)
        self.assertAlmostEqual(sig.ramp_result.robust_z_score, 0.0, places=2)
        self.assertFalse(sig.ramp_result.is_ramp_anomaly)
        self.assertFalse(sig.ramp_result.cusum_alarm)
        self.assertFalse(sig.trigger_payment_suspension)
        self.assertEqual(sig.surveillance_priority_score, 0.0)

    def test_single_spike_month_is_flagged_even_if_billing_then_drops(self):
        claims = (month_claims("2026-01", 90_000.0) + month_claims("2026-02", 900_000.0)
                  + month_claims("2026-03", 5_000.0))
        sig = self.evaluate(claims, months_enrolled=3)
        self.assertTrue(sig.ramp_result.is_ramp_anomaly)
        self.assertTrue(sig.ramp_result.cusum_alarm)
        self.assertAlmostEqual(sig.ramp_result.total_paid_30d, 900_000.0, places=2)
        details = sig.ramp_result.evidence_items[0].details
        self.assertEqual(details["service_month"], "2026-02")
        self.assertEqual(details["enrollment_month"], 2)

    def test_each_month_uses_peers_of_the_same_enrollment_age_across_year_end(self):
        for paid in (900_000.0, 950_000.0, 1_000_000.0):
            self.cp2.ramp_detector.register_peer_monthly_volume("HOSPICE", 2, paid)
        for paid in (80_000.0, 90_000.0, 100_000.0):
            self.cp2.ramp_detector.register_peer_monthly_volume("HOSPICE", 1, paid)
        app = ProviderApplication("APP-H", NPI, "Hospice", "56-1230001", service_category="HOSPICE")
        claims = month_claims("2025-12", 90_000.0) + month_claims("2026-01", 950_000.0)
        sig = self.cp2.evaluate_provider_early_billing(app, 2, claims)
        self.assertFalse(sig.ramp_result.is_ramp_anomaly)

    def test_rechecking_the_same_month_does_not_grow_cusum(self):
        claims = month_claims("2026-03", 900_000.0)
        stats = [self.evaluate(claims).ramp_result.evidence_items[0].details["cusum_stat"] for _ in range(4)]
        self.assertEqual(len(set(stats)), 1)

    def test_cusum_builds_across_separately_submitted_months(self):
        self.evaluate(month_claims("2026-01", 120_000.0), months_enrolled=1)
        self.evaluate(month_claims("2026-02", 120_000.0), months_enrolled=2)
        both = self.evaluate(month_claims("2026-03", 300_000.0), months_enrolled=3)
        alone = Checkpoint2Pipeline()
        alone.ramp_detector._cohort_history = self.cp2.ramp_detector._cohort_history
        app = ProviderApplication("APP-RAMP", NPI, "Steady Clinic", "56-1230000", service_category="FAMILY_PRACTICE")
        single = alone.evaluate_provider_early_billing(app, 3, month_claims("2026-03", 300_000.0))
        self.assertGreater(
            both.ramp_result.evidence_items[0].details["cusum_stat"],
            single.ramp_result.evidence_items[0].details["cusum_stat"],
        )

    def test_undated_claims_are_reported_not_scored_and_empty_claims_are_clean(self):
        # Undated dollars are not one month: pooled, they could come from any length of time
        self.assertEqual(monthly_paid_totals(month_claims("", 600_000.0)), {})
        undated = self.evaluate(month_claims("", 600_000.0)).ramp_result
        self.assertFalse(undated.is_ramp_anomaly)
        self.assertGreater(undated.undated_claims, 0)
        self.assertEqual(
            [e.code for e in undated.evidence_items], ["CP2-DATA-QUALITY-UNDATED-CLAIMS"]
        )
        empty = self.evaluate([])
        self.assertEqual(empty.ramp_result.total_paid_30d, 0.0)
        self.assertFalse(empty.ramp_result.is_ramp_anomaly)


if __name__ == "__main__":
    unittest.main()
