"""Evaluation Harness & Benchmark Suite.

Evaluates the EBV detection pipeline against synthetic benchmark suites and keeps three questions apart:

1. Detection: did a signal (a possible ground, a Layer 1 fact, a HIGH or CRITICAL advisory score, or a
   claims finding) flag the application? Precision, recall, and F1 use this. Being in a Moderate or High
   tier is not detection: 42 CFR 455.450 requires review for every application in those tiers.
2. Tier workload: how many applications went to review only because of their tier.
3. Timing: each application is scored as of its own decision, with only the applications received
   before it. Evidence that appears later (for example, when more ring members apply) is reported
   separately as detection after re-scoring.

Peer billing groups come from the dataset's reference peer volumes only. Ground-truth labels are read
after scoring, to count results, and never while scoring.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple

from ..config import SystemConfig
from ..models.entities import ClaimRecord, ProviderApplication
from ..models.results import DecisionStatus, EvidenceSeverity
from ..pipeline.checkpoint1 import Checkpoint1Pipeline, Checkpoint1EvaluationPackage
from ..pipeline.checkpoint2 import Checkpoint2Pipeline, Checkpoint2SignalPackage
from ..synthetic.generator import SyntheticDataset, SyntheticEBVGenerator


def detection_reasons(
    cp1_out: Checkpoint1EvaluationPackage, cp2_out: Optional[Checkpoint2SignalPackage]
) -> List[str]:
    """Signals that flagged the application. Tier alone and data-quality notes are not signals."""
    dec = cp1_out.layer1_decision
    reasons = []
    if dec.statutory_grounds:
        reasons.append("possible_grounds")
    if any(e.severity != EvidenceSeverity.INFO for e in dec.verified_facts):
        reasons.append("layer1_facts")
    if cp1_out.advisory_score.composite_risk_level in ("HIGH", "CRITICAL"):
        reasons.append("advisory_score")
    if cp2_out is not None and (cp2_out.trigger_unannounced_site_visit or cp2_out.trigger_payment_suspension):
        reasons.append("claims")
    return reasons


def needs_human_work(cp1_out: Checkpoint1EvaluationPackage, cp2_out: Optional[Checkpoint2SignalPackage]) -> bool:
    """True when a person must act: any Layer 1 review, or any claims action beyond standard monitoring."""
    if cp1_out.layer1_decision.status != DecisionStatus.AUTO_APPROVE_ELIGIBLE:
        return True
    return cp2_out is not None and cp2_out.recommended_action != "CONTINUE_STANDARD_MONITORING"


@dataclass
class BenchmarkReport:
    """Summary metrics of an evaluation run. Detection metrics are as of each decision."""
    total_applications: int
    total_fraud_entities: int
    total_legitimate_entities: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    average_latency_ms: float
    review_burden_pct: float              # Share of clean applications that needed any human work
    scenario_detection_rates: Dict[str, bool] = field(default_factory=dict)
    detailed_results: List[Dict[str, Any]] = field(default_factory=list)
    precision_at_10: float = 0.0
    pr_auc: float = 0.0
    score_only_ablation_f1: float = 0.0
    tier_review_fraud: int = 0            # Fraud applications that would be reviewed for their tier alone
    tier_review_clean: int = 0            # Clean applications that would be reviewed for their tier alone
    tier_only_clean: int = 0              # Clean applications reviewed for their tier and nothing else
    moderate_or_high_clean: int = 0       # Clean applications in a Moderate or High tier
    moderate_or_high_clean_flagged: int = 0
    detected_after_rescoring: int = 0     # Fraud missed at decision time but flagged once later evidence arrived
    # Scenario -> every member flagged at decision time or after later re-scoring
    scenario_detection_with_rescoring: Dict[str, bool] = field(default_factory=dict)

    def print_summary(self):
        """Display formatted evaluation summary."""
        print("\n" + "=" * 70)
        print("          EBV DETECTION BENCHMARK EVALUATION REPORT")
        print("=" * 70)
        print(f"Total Cohort Evaluated:       {self.total_applications} providers")
        print(f"  - Fraud / Sham Targets:     {self.total_fraud_entities}")
        print(f"  - Legitimate Controls:      {self.total_legitimate_entities}"
              f" ({self.moderate_or_high_clean} in Moderate/High tiers)")
        print("-" * 70)
        print("DETECTION (signals only, scored as of each decision; tier alone does not count)")
        print(f"True Positives:               {self.true_positives}")
        print(f"False Positives:              {self.false_positives}")
        print(f"True Negatives:               {self.true_negatives}")
        print(f"False Negatives:              {self.false_negatives}")
        print(f"Precision:                    {self.precision:.1%}")
        print(f"Recall (Sensitivity):         {self.recall:.1%}")
        print(f"F1 Score:                     {self.f1_score:.3f}")
        print(f"Precision@10 / PR-AUC:        {self.precision_at_10:.1%} / {self.pr_auc:.3f}")
        print(f"Score-Only Ablation F1:       {self.score_only_ablation_f1:.3f}")
        print(f"False Positive Rate (FPR):    {self.false_positive_rate:.1%}")
        print(f"Clean Moderate/High flagged:  {self.moderate_or_high_clean_flagged} of {self.moderate_or_high_clean}")
        print(f"Caught Later by Re-scoring:   {self.detected_after_rescoring}")
        print("-" * 70)
        print("WORKLOAD")
        print(f"Tier Review (42 CFR 455.450): {self.tier_review_fraud} of {self.total_fraud_entities} fraud, "
              f"{self.tier_review_clean} of {self.total_legitimate_entities} clean")
        print(f"Clean Apps Reviewed for Tier Only: {self.tier_only_clean}")
        print(f"Review Burden on Clean Apps:  {self.review_burden_pct:.1%} (any human work, tier included)")
        print(f"Average Evaluation Latency:   {self.average_latency_ms:.2f} ms / app")
        print("-" * 70)
        print("SCENARIO-BY-SCENARIO DETECTION:")
        for scen, detected in self.scenario_detection_rates.items():
            if detected:
                status = "PASSED [DETECTED]"
            elif self.scenario_detection_with_rescoring.get(scen):
                status = "LATE [DETECTED AFTER RE-SCORING]"
            else:
                status = "FAILED [MISSED]"
            print(f"  * {scen[:65]}... -> {status}")
        print("=" * 70 + "\n")


class EvaluationHarness:
    """Runs end-to-end evaluation benchmark over synthetic or historical datasets."""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()

    def run_benchmark(self, dataset: Optional[SyntheticDataset] = None) -> BenchmarkReport:
        """Run benchmark evaluation over provided or freshly generated dataset."""
        if not dataset:
            generator = SyntheticEBVGenerator(seed=42)
            dataset = generator.generate_benchmark_suite()

        cp1 = Checkpoint1Pipeline(self.config, dataset.seed_records)
        cp2 = Checkpoint2Pipeline(self.config)

        # Ingest corporate holding edges for indirect ownership
        cp1.ingest_ownership_edges(dataset.ownership_edges)

        # Pre-seed CP2 with known suspended providers
        for s in dataset.seed_records:
            if s.identifier_type == "NPI":
                cp2.register_sanctioned_provider(s.identifier_value, s.effective_date, s.end_date)

        # Index claims by billing NPI
        claims_by_npi = {}
        for c in dataset.claims:
            claims_by_npi.setdefault(c.billing_provider_npi, []).append(c)

        # Ingest prior claims into CP2 for patient sharing
        cp2.ingest_claims(dataset.claims)

        # Peer billing groups come from reference volumes only, never from labelled applications
        cp2.register_peer_volumes(dataset.peer_monthly_volumes)

        total_time_ms = 0.0
        eval_rows: List[Tuple[Any, Any, Any, float]] = []

        for app in dataset.applications:
            start_t = time.perf_counter()

            # 1. Run Checkpoint 1
            cp1_out = cp1.evaluate_application(app)

            # 2. Run Checkpoint 2 if claims exist for provider
            p_claims = claims_by_npi.get(app.npi, [])
            cp2_out = None
            if p_claims:
                cp2_out = cp2.evaluate_provider_early_billing(app, months_enrolled=3, claims=p_claims)

            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            total_time_ms += elapsed_ms
            eval_rows.append((app, cp1_out, cp2_out, elapsed_ms))

        tp, fp, tn, fn = 0, 0, 0, 0
        ab_tp, ab_fp, ab_fn = 0, 0, 0
        tier_fraud = tier_clean = tier_only_clean = 0
        mod_clean = mod_clean_flagged = 0
        clean_with_work = 0
        later = 0
        scenario_results: Dict[str, bool] = {}
        scenario_later: Dict[str, bool] = {}
        detailed: List[Dict[str, Any]] = []

        for app, cp1_out, cp2_out, elapsed_ms in eval_rows:
            # Scored as of its own decision: cp1_out is the result returned when it was evaluated
            reasons = detection_reasons(cp1_out, cp2_out)
            is_flagged = bool(reasons)
            tier = cp1_out.layer1_decision.assigned_aca_risk_tier
            tier_review = tier in ("MODERATE", "HIGH")

            # Re-scored after later applications arrived (ring members, new co-located providers)
            latest = cp1.get_latest_evaluation(app.application_id) or cp1_out
            flagged_later = bool(detection_reasons(latest, cp2_out))

            # Labels are read only from here on, to count the results
            is_actual_fraud = (dataset.ground_truth.get(app.application_id) == "EBV_FRAUD")
            scen_desc = dataset.scenario_metadata.get(app.application_id, "Unknown Scenario")
            unified_score = max(
                cp1_out.advisory_score.priority_score,
                cp2_out.surveillance_priority_score if cp2_out is not None else 0.0
            )
            ablation_flagged = unified_score >= 50.0

            if is_actual_fraud:
                if is_flagged:
                    tp += 1
                else:
                    fn += 1
                    if flagged_later:
                        later += 1
                scenario_results[scen_desc] = scenario_results.get(scen_desc, True) and is_flagged
                scenario_later[scen_desc] = scenario_later.get(scen_desc, True) and (is_flagged or flagged_later)
                tier_fraud += tier_review
                if ablation_flagged:
                    ab_tp += 1
                else:
                    ab_fn += 1
            else:
                if is_flagged:
                    fp += 1
                else:
                    tn += 1
                tier_clean += tier_review
                tier_only_clean += tier_review and not is_flagged
                if tier_review:
                    mod_clean += 1
                    mod_clean_flagged += is_flagged
                clean_with_work += needs_human_work(cp1_out, cp2_out)
                if ablation_flagged:
                    ab_fp += 1

            detailed.append({
                "application_id": app.application_id,
                "npi": app.npi,
                "legal_business_name": app.legal_business_name,
                "ground_truth": dataset.ground_truth.get(app.application_id),
                "is_flagged": is_flagged,
                "flag_reasons": reasons,
                "flagged_after_rescoring": flagged_later,
                "aca_risk_tier": tier,
                "layer1_status": cp1_out.layer1_decision.status.value,
                "priority_score": cp1_out.advisory_score.priority_score,
                "unified_priority_score": round(unified_score, 1),
                "risk_level": cp1_out.advisory_score.composite_risk_level,
                "latency_ms": elapsed_ms
            })

        total_apps = len(dataset.applications)
        total_fraud = tp + fn
        total_legit = fp + tn

        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        fpr = fp / total_legit if total_legit > 0 else 0.0
        review_burden = clean_with_work / total_legit if total_legit > 0 else 0.0
        avg_lat = total_time_ms / total_apps if total_apps > 0 else 0.0

        # Ranking metrics: Precision@10, step-wise PR-AUC, and score-only ablation F1.
        # Ties are ranked clean-first, so equal scores never make the ranking look better than it is.
        ranked = sorted(
            detailed, key=lambda r: (-r["unified_priority_score"], r["ground_truth"] == "EBV_FRAUD")
        )
        top_k = min(10, len(ranked))
        p_at_10 = (
            sum(1 for r in ranked[:top_k] if r["ground_truth"] == "EBV_FRAUD") / top_k
            if top_k > 0 else 0.0
        )

        pr_auc = 0.0
        if total_fraud > 0:
            cum_tp = 0
            prev_rec = 0.0
            for idx, r in enumerate(ranked, start=1):
                if r["ground_truth"] == "EBV_FRAUD":
                    cum_tp += 1
                    cur_prec = cum_tp / idx
                    cur_rec = cum_tp / total_fraud
                    pr_auc += cur_prec * (cur_rec - prev_rec)
                    prev_rec = cur_rec

        ab_prec = ab_tp / (ab_tp + ab_fp) if (ab_tp + ab_fp) > 0 else 1.0
        ab_rec = ab_tp / (ab_tp + ab_fn) if (ab_tp + ab_fn) > 0 else 0.0
        ab_f1 = (2 * ab_prec * ab_rec) / (ab_prec + ab_rec) if (ab_prec + ab_rec) > 0 else 0.0

        return BenchmarkReport(
            total_applications=total_apps,
            total_fraud_entities=total_fraud,
            total_legitimate_entities=total_legit,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1_score=round(f1, 4),
            false_positive_rate=round(fpr, 4),
            average_latency_ms=round(avg_lat, 2),
            review_burden_pct=round(review_burden, 4),
            scenario_detection_rates=scenario_results,
            detailed_results=detailed,
            precision_at_10=round(p_at_10, 4),
            pr_auc=round(pr_auc, 4),
            score_only_ablation_f1=round(ab_f1, 4),
            tier_review_fraud=tier_fraud,
            tier_review_clean=tier_clean,
            tier_only_clean=tier_only_clean,
            moderate_or_high_clean=mod_clean,
            moderate_or_high_clean_flagged=mod_clean_flagged,
            detected_after_rescoring=later,
            scenario_detection_with_rescoring=scenario_later,
        )
