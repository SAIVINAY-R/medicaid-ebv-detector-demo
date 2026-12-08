"""Regression tests: address matching, dry run, API fields, audit log, citations."""

from dataclasses import FrozenInstanceError, asdict, replace
import json
import os
import tempfile
import unittest

from ebv_detector.api.server import EBVServer
from ebv_detector.config import SystemConfig
from ebv_detector.models.entities import (
    AddressRecord,
    EFTAccount,
    OwnershipEdge,
    PersonDisclosure,
    ProviderApplication,
    SeedRecord,
)
from ebv_detector.models.results import DecisionStatus
from ebv_detector.pipeline.audit import AuditLogError, WormAuditLogger
from ebv_detector.pipeline.checkpoint1 import Checkpoint1Pipeline
from ebv_detector.pipeline.layer1_rules import Layer1RulesEngine


def make_app(n, **kw):
    """An unremarkable Limited-tier applicant; each n is an unrelated organization."""
    values = dict(
        application_id=f"APP-{n}",
        npi=f"19000010{n:02d}",
        legal_business_name=["Alder", "Birchwood", "Cobalt", "Dunmore", "Evergreen", "Foxglove"][n % 6] + f" Practice {n}",
        tin=f"56-10000{n:02d}",
        service_category="FAMILY_PRACTICE",
        formation_date="2015-01-01",
        application_date="2026-02-01",
        phone=f"555-555-10{n:02d}",
        primary_address=AddressRecord(f"{100 + n} Oak St", city="Riverton", state="OH", zip5="00101"),
    )
    values.update(kw)
    return ProviderApplication(**values)


def make_seed(id_type, value, source="FOR_CAUSE_TERMINATION"):
    return SeedRecord("S-1", id_type, value, source, "test sanction", "2024-01-01")


def codes(pkg):
    return [e.code for e in pkg.advisory_score.evidence_items]


SAME_SUITE = [
    AddressRecord("100 Main Street", "Suite 200", "Riverton", "OH", "00101"),
    AddressRecord("100 MAIN ST STE 200", None, "Riverton", "OH", "00101"),
    AddressRecord("100 Main St.", "#200", "Riverton", "oh", "00101-1234"),
    AddressRecord("100 Main St, Unit 200", "", "RIVERTON", "O.H.", "00101"),
    AddressRecord("100  Main  Street", "Ste. #200", "Riverton", "Ohio", "00101"),
    AddressRecord("100 Main St", "Suite200", " Riverton ", "OH", "00101"),
]


class TestAddressMatching(unittest.TestCase):
    def test_spellings_of_one_suite_share_a_key(self):
        self.assertEqual({a.normalized_single_line for a in SAME_SUITE}, {"100 MAIN ST STE 200 RIVERTON OH 00101"})

    def test_different_places_stay_different(self):
        base = SAME_SUITE[0].normalized_single_line
        for other in (
            AddressRecord("100 Main St", "Suite 201", "Riverton", "OH", "00101"),
            AddressRecord("100 Main Ave", "Suite 200", "Riverton", "OH", "00101"),
            AddressRecord("100 N Main St", "Suite 200", "Riverton", "OH", "00101"),
            AddressRecord("100 Main St", "PMB 200", "Riverton", "OH", "00101"),
            AddressRecord("100 Main St", "Suite 200", "Riverton", "OH", "00102"),
        ):
            self.assertNotEqual(base, other.normalized_single_line)

    def test_missing_street_line_matches_nothing(self):
        cp1 = Checkpoint1Pipeline()
        blank = AddressRecord("", city="Riverton", state="OH", zip5="00101")
        self.assertEqual(blank.normalized_single_line, "")
        for n in range(5):
            pkg = cp1.evaluate_application(make_app(n, primary_address=blank))
        self.assertNotIn("ADDR-HIGH-DENSITY-CLUSTER", codes(pkg))

    def test_cluster_found_across_spellings_and_early_members_rescored(self):
        cp1 = Checkpoint1Pipeline()
        first = cp1.evaluate_application(make_app(0, primary_address=SAME_SUITE[0]))
        self.assertNotIn("ADDR-HIGH-DENSITY-CLUSTER", codes(first))
        for n in range(1, 4):
            last = cp1.evaluate_application(make_app(n, primary_address=SAME_SUITE[n]))
        self.assertIn("ADDR-HIGH-DENSITY-CLUSTER", codes(last))
        for n in range(3):
            self.assertIn("ADDR-HIGH-DENSITY-CLUSTER", codes(cp1.get_latest_evaluation(f"APP-{n}")))

    def test_sites_of_one_tax_id_are_one_organization(self):
        cp1 = Checkpoint1Pipeline()
        for n in range(5):
            pkg = cp1.evaluate_application(make_app(
                n, tin="56-7777777", legal_business_name="Alder Family Practice", primary_address=SAME_SUITE[0]
            ))
        self.assertNotIn("ADDR-HIGH-DENSITY-CLUSTER", codes(pkg))
        self.assertIn("RESOLVER-SAME-ORGANIZATION", codes(pkg))
        self.assertEqual(pkg.advisory_score.priority_score, 0.0)

    def test_tax_id_used_by_an_unrelated_party_is_still_scored(self):
        cp1 = Checkpoint1Pipeline()
        cp1.evaluate_application(make_app(1, tin="56-7777777", phone="555-555-0000"))
        pkg = cp1.evaluate_application(make_app(
            2, tin="56-7777777", phone="555-555-0000", legal_business_name="Zenith Quik Transport"
        ))
        self.assertNotIn("RESOLVER-SAME-ORGANIZATION", codes(pkg))
        self.assertGreater(pkg.advisory_score.priority_score, 0.0)

    def test_provider_that_moved_no_longer_counts_at_the_old_address(self):
        cp1 = Checkpoint1Pipeline()
        for n in range(3):
            cp1.evaluate_application(make_app(n, primary_address=SAME_SUITE[0]))
        cp1.evaluate_application(make_app(0, application_id="APP-0-MOVED"))
        pkg = cp1.evaluate_application(make_app(3, primary_address=SAME_SUITE[0]))
        self.assertNotIn("ADDR-HIGH-DENSITY-CLUSTER", codes(pkg))

    def test_address_seed_matches_other_spellings_and_secondary_locations(self):
        engine = Layer1RulesEngine([make_seed("ADDRESS", "100 MAIN ST, STE 200, RIVERTON, OH, 00101")])
        for app in (
            make_app(1, primary_address=SAME_SUITE[4]),
            make_app(1, practice_locations=[SAME_SUITE[2]]),
        ):
            dec = engine.evaluate_application(app)
            self.assertIn("L1-SEED-ADDRESS-MATCH", [e.code for e in dec.verified_facts])


class TestDryRun(unittest.TestCase):
    def state(self, cp1):
        conn = cp1.graph_store.conn
        return (
            [tuple(r) for r in conn.execute("SELECT * FROM graph_nodes ORDER BY node_id")],
            [tuple(r) for r in conn.execute("SELECT * FROM graph_edges ORDER BY edge_id")],
            len(cp1._application_cohort),
            len(cp1.audit_logger.get_all_records()),
            len(cp1.near_match_queue.get_pending_items()),
        )

    def test_dry_run_gives_the_real_answer_and_keeps_nothing(self):
        cp1 = Checkpoint1Pipeline(seeds=[make_seed("NPI", "1999999999")])
        cp1.ingest_ownership_edges([OwnershipEdge("1999999999", "ORG-MID", 0.9)])
        app = make_app(2)
        edges = [OwnershipEdge("ORG-MID", app.npi, 0.04)]  # 3.6%: below 5%, so only the graph link shows it
        before = self.state(cp1)

        dry = cp1.preview_application(app, edges)

        self.assertEqual(self.state(cp1), before)
        self.assertIsNone(cp1.graph_store.get_node(app.npi))
        self.assertEqual(dry.layer1_decision.status, DecisionStatus.REVIEW_REQUIRED)

        cp1.ingest_ownership_edges(edges)
        real = cp1.evaluate_application(app)
        self.assertEqual(real.layer1_decision.status, dry.layer1_decision.status)
        self.assertEqual(real.advisory_score.priority_score, dry.advisory_score.priority_score)
        self.assertEqual(codes(real), codes(dry))
        self.assertEqual(real.audit_record.feature_vector_sha256, dry.audit_record.feature_vector_sha256)

    def test_graph_is_restored_and_usable_after_an_error(self):
        cp1 = Checkpoint1Pipeline()
        before = self.state(cp1)
        with self.assertRaises(ValueError):
            with cp1.graph_store.what_if():
                cp1.ingest_ownership_edges([OwnershipEdge("A", "B", 0.5)])
                raise ValueError("boom")
        self.assertEqual(self.state(cp1), before)
        cp1.ingest_ownership_edges([OwnershipEdge("A", "B", 0.5)])
        self.assertIsNotNone(cp1.graph_store.get_node("A"))

    def test_api_dry_run_ownership_never_reaches_a_real_application(self):
        srv = EBVServer(port=0)
        clean = srv.get_sample_scenarios()["control"]
        claim = dict(
            holding_org_id="ORG-X", upstream_owner_id="PERSON-EXCLUDED-8821", upstream_pct=60
        )
        dry = srv.evaluate_enrollment(dict(clean, dry_run=True, **claim))
        self.assertEqual(dry["layer1_decision"]["status"], "GROUNDS_PENDING_HUMAN_DECISION")
        self.assertEqual(
            srv.evaluate_enrollment(clean)["layer1_decision"]["status"], "AUTO_APPROVE_ELIGIBLE"
        )

    def test_restated_ownership_is_not_counted_twice(self):
        cp1 = Checkpoint1Pipeline(seeds=[make_seed("NPI", "1999999999")])
        app = make_app(1)
        cp1.ingest_ownership_edges([
            OwnershipEdge("1999999999", app.npi, 0.03, "2025-01-01"),
            OwnershipEdge("1999999999", app.npi, 0.03, "2025-06-01"),
        ])
        res = cp1.graph_traversal.calculate_indirect_ownership(app.npi, "2026-02-01")
        self.assertEqual([(r.effective_indirect_pct, r.meets_5pct_statutory_threshold) for r in res], [(0.03, False)])


class TestApiFields(unittest.TestCase):
    def setUp(self):
        self.srv = EBVServer(port=0)
        self.clean = self.srv.get_sample_scenarios()["control"]

    def evaluate(self, **extra):
        res = self.srv.evaluate_enrollment(dict(self.clean, dry_run=True, **extra))
        return res["layer1_decision"]["status"], [e["code"] for e in res["advisory_score"]["evidence_items"]]

    def test_excluded_parent_organization_is_seen(self):
        self.assertEqual(self.evaluate()[0], "AUTO_APPROVE_ELIGIBLE")
        status, found = self.evaluate(parent_organizations=["82-9912345"])
        self.assertEqual(status, "GROUNDS_PENDING_HUMAN_DECISION")
        self.assertIn("L1-DISCLOSED-PARENT-ORG-EXCLUDED", found)

    def test_secondary_location_is_screened(self):
        mailbox = {"address_line1": "9 Elm St", "city": "Oakdale", "state": "OH", "zip5": "00301", "is_cmra": True}
        status, found = self.evaluate(practice_locations=[mailbox])
        self.assertEqual(status, "GROUNDS_PENDING_HUMAN_DECISION")
        self.assertIn("L1-ADDR-CMRA-PROHIBITED", found)

    def test_shared_clinician_is_seen(self):
        self.srv.evaluate_enrollment(dict(self.clean, rendering_clinician_npis=["1555555555"]))
        _, found = self.evaluate(
            npi="1900009999", tin="56-9090909", legal_business_name="Zenith Dental",
            rendering_clinician_npis=[], supervising_clinician_npis="1555555555",
        )
        self.assertIn("SHARED-CLINICIAN-ACROSS-TINS", found)

    def test_facility_type_reaches_the_density_allowlist(self):
        campus = dict(self.clean["primary_address"], facility_type="HOSPITAL_CAMPUS")
        self.assertIn("ADDR-ALLOWLIST-EXEMPT", self.evaluate(primary_address=campus)[1])

    def test_text_false_is_false(self):
        self.assertEqual(self.evaluate(prior_termination_disclosed="false")[0], "AUTO_APPROVE_ELIGIBLE")
        self.assertEqual(self.evaluate(prior_termination_disclosed="true")[0], "REVIEW_REQUIRED")

    def test_malformed_lists_do_not_crash(self):
        status, _ = self.evaluate(practice_locations="none", rendering_clinician_npis=1234567890, parent_organizations=None)
        self.assertEqual(status, "AUTO_APPROVE_ELIGIBLE")

    def test_scenarios_carry_every_field_and_no_labels(self):
        for sc in self.srv.get_sample_scenarios().values():
            for name in ("practice_locations", "parent_organizations", "rendering_clinician_npis", "email"):
                self.assertIn(name, sc)
            self.assertNotIn("ground_truth_label", sc)
            json.dumps(sc)


class TestAuditLog(unittest.TestCase):
    def filled_pipeline(self, **cfg):
        cp1 = Checkpoint1Pipeline(config=replace(SystemConfig(), **cfg))
        for n in range(3):
            cp1.evaluate_application(make_app(n))
        cp1.audit_logger.record_reviewer_override("AUDIT-000002", "REV-1", "APPROVED", "ok")
        return cp1

    def test_editing_any_field_is_detected(self):
        log = self.filled_pipeline().audit_logger
        self.assertTrue(log.verify_chain())
        with self.assertRaises(FrozenInstanceError):
            log.get_all_records()[0].layer1_status = "X"
        for idx in (0, 3):
            original = log._records[idx]
            for name, value in asdict(original).items():
                if isinstance(value, list):
                    changed = value + ["X"]
                elif isinstance(value, dict):
                    changed = dict(value, x=1.0)
                elif isinstance(value, float):
                    changed = value + 1.0
                else:
                    changed = f"{value}X"
                log._records[idx] = replace(original, **{name: changed})
                self.assertFalse(log.verify_chain(), f"record {idx} field {name}")
            log._records[idx] = original
        self.assertTrue(log.verify_chain())

    def test_removed_or_reordered_records_are_detected(self):
        for damage in (
            lambda r: r.pop(),            # newest record
            lambda r: r.pop(0),
            lambda r: r.clear(),
            lambda r: r.reverse(),
        ):
            log = self.filled_pipeline().audit_logger
            damage(log._records)
            self.assertFalse(log.verify_chain())

    def test_rebuilt_log_fails_against_a_saved_head_hash(self):
        log = self.filled_pipeline().audit_logger
        anchor = log.head_hash
        log.record_reviewer_override("AUDIT-000001", "REV-2", "APPROVED")
        self.assertTrue(log.verify_chain(anchor_hash=anchor))
        rebuilt = self.filled_pipeline().audit_logger
        self.assertTrue(rebuilt.verify_chain())
        self.assertFalse(rebuilt.verify_chain(anchor_hash=anchor))

    def test_config_hash_follows_every_threshold_but_not_storage(self):
        base = SystemConfig()
        sha = WormAuditLogger(config=base).config_weights_sha256
        for section, field_name, value in (
            ("address", "unrelated_provider_density_threshold", 9),
            ("graph", "ppr_alert_threshold", 0.5),
            ("anomaly", "template_similarity_threshold", 0.5),
            ("entity_resolution", "jaro_winkler_high", 0.5),
        ):
            changed = replace(base, **{section: replace(getattr(base, section), **{field_name: value})})
            self.assertNotEqual(sha, WormAuditLogger(config=changed).config_weights_sha256, field_name)
        moved = replace(base, graph=replace(base.graph, sqlite_db_path="other.db"))
        self.assertEqual(sha, WormAuditLogger(config=moved).config_weights_sha256)

    def test_feature_hash_covers_inputs_but_not_labels(self):
        log = WormAuditLogger()
        sha = log.compute_feature_vector_sha256(make_app(1), [])
        for change in (
            dict(parent_organizations=["ORG-1"]),
            dict(practice_locations=[SAME_SUITE[0]]),
            dict(rendering_clinician_npis=["1"]),
            dict(prior_termination_disclosed=True),
            dict(dba_name="Other"),
            dict(primary_address=replace(make_app(1).primary_address, is_cmra=True)),
        ):
            self.assertNotEqual(sha, log.compute_feature_vector_sha256(make_app(1, **change), []), change)
        self.assertEqual(sha, log.compute_feature_vector_sha256(make_app(1, ground_truth_label="EBV_FRAUD"), []))

    def test_file_log_survives_restart_and_refuses_damage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "audit.jsonl")
            log = self.filled_pipeline(audit_log_path=path).audit_logger
            reloaded = WormAuditLogger(log_path=path)
            self.assertEqual(reloaded.get_all_records(), log.get_all_records())
            rec = reloaded.record_reviewer_override("AUDIT-000004", "REV-2", "DENIED")
            self.assertEqual(rec.record_id, "AUDIT-000005")
            self.assertTrue(reloaded.verify_chain())

            # The first logger no longer matches the file, so it must not write over the second one's record
            with self.assertRaises(AuditLogError):
                log.record_reviewer_override("AUDIT-000001", "REV-1", "APPROVED")

            with open(path, "rb") as f:
                good = f.read()
            lines = good.splitlines(keepends=True)
            for bad in (
                b"".join(lines[:-1]),                          # newest record deleted
                b"".join(lines[1:]),
                good.replace(b"REV-1", b"REV-9"),
                good[:-10],
                b"",
            ):
                with open(path, "wb") as f:
                    f.write(bad)
                with self.assertRaises(AuditLogError):
                    WormAuditLogger(log_path=path)
            os.remove(path)
            with self.assertRaises(AuditLogError):
                WormAuditLogger(log_path=path)


class TestCitations(unittest.TestCase):
    def decide(self, seed, **kw):
        return Layer1RulesEngine([seed]).evaluate_application(make_app(1, **kw))

    def test_shared_phone_or_address_needs_review_but_is_not_a_ground(self):
        for seed, code in (
            (make_seed("PHONE", "5555551001"), "L1-SEED-PHONE-MATCH"),
            (make_seed("ADDRESS", "101 Oak Street, Riverton, OH 00101"), "L1-SEED-ADDRESS-MATCH"),
        ):
            dec = self.decide(seed)
            self.assertIn(code, [e.code for e in dec.verified_facts])
            self.assertEqual(dec.statutory_grounds, [])
            self.assertEqual(dec.status, DecisionStatus.REVIEW_REQUIRED)

    def test_shared_bank_account_is_queued_without_a_citation(self):
        dec = self.decide(make_seed("EFT", "999000196_111"), eft_account=EFTAccount("999000196", "111"))
        self.assertEqual(dec.status, DecisionStatus.GROUNDS_PENDING_HUMAN_DECISION)
        self.assertEqual(len(dec.statutory_grounds), 1)
        self.assertNotIn("CFR", dec.statutory_grounds[0])

    def test_citation_follows_the_type_of_sanction(self):
        for source, expected in (
            ("OIG_LEIE", "42 CFR 455.436"),
            ("SAM_GOV", "42 CFR 455.436"),
            ("FOR_CAUSE_TERMINATION", "42 CFR 455.416(c)"),
            ("CMS_REVOCATION", "42 CFR 455.416(c)"),
        ):
            self.assertTrue(self.decide(make_seed("TIN", "56-1000001", source)).statutory_grounds[0].startswith(expected))
        self.assertNotIn("CFR", self.decide(make_seed("TIN", "56-1000001", "STATE_CAF")).statutory_grounds[0])

    def test_conviction_rule_is_cited_only_for_five_percent_owners(self):
        seed = make_seed("SSN4_DOB", "1234_1970-01-01", "OIG_LEIE")
        for pct, cited in ((0.05, True), (0.0, False)):
            person = PersonDisclosure("Pat", "Lee", "1234", "1970-01-01", "DIRECTOR", pct)
            ground = self.decide(seed, disclosed_persons=[person]).statutory_grounds[0]
            self.assertEqual("455.416(b)" in ground, cited)

    def test_prohibited_address_cites_state_policy(self):
        mailbox = AddressRecord("9 Elm St", city="Oakdale", state="OH", zip5="00301", is_cmra=True)
        grounds = self.decide(make_seed("NPI", "1"), primary_address=mailbox).statutory_grounds
        self.assertEqual(len(grounds), 1)
        self.assertIn("State address policy", grounds[0])
        self.assertNotIn("CFR", grounds[0])


if __name__ == "__main__":
    unittest.main()
