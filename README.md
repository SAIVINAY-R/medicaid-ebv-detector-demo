# Medicaid Provider Enrollment — "Enroll, Bill, Vanish" (EBV) Fraud Intelligence System

A working demo that helps Medicaid reviewers spot **"Enroll, Bill, Vanish" (EBV)** sham provider schemes. It screens applications before enrollment and watches claims in the first 90 days. It flags patterns for review; a person makes every adverse decision.

The demo uses synthetic data only. It is not connected to live federal, State, or claims feeds, and the API has no login.

Designed around:
- **Human decisions**: Fixed rules (Layer 1) set the tier and record possible grounds, scoring (Layer 2) only orders the queue, and a person makes every adverse decision.
- **42 CFR Part 455**: Mandatory categorical risk tiers (§455.450), denial/termination grounds (§455.416), exclusion checks (§455.436), ownership disclosure (§455.104), pre-enrollment site visits (§455.432), and credible allegation of fraud payment suspensions (§455.23).
- **Data-use limits**: Assistive-only scoring, NIST AI RMF practices, and no training on State data.
- **State address policy**: address prohibitions (CMRA mailbox stores, PMB, PO Box, virtual offices).

The rule citations and tier lists still need confirmation by State counsel.

---

## Architecture Overview

The system operates across two checkpoints:

```mermaid
flowchart TD
    subgraph CP1["Checkpoint 1: Enrollment & Maintenance Events"]
        APP["Provider Application / CHOW"] --> L1["Layer 1 Rules: ACA Tier, Exclusions, Address Type"]
        APP --> ER["Entity Resolution (Fellegi-Sunter)"]
        ER --> NQ["Near-Match Queue (Human Review)"]
        APP --> GR["Graph: Recursive CTE & Indirect Ownership"]
        GR --> L1
        GR --> ADV["Layer 2 Advisory: PPR Risk Propagation & Anomaly Scoring"]
        ADV --> EV["Reviewer Evidence Panel & Queue Priority"]
        L1 --> EV
        EV --> HU["Human Decision: Site Visit, Request Info, PI Referral, Deny"]
        HU --> WORM["Tamper-Evident Audit Trail (SHA-256)"]
    end
    subgraph CP2["Checkpoint 2: Early Billing Surveillance (MMIS / PI)"]
        PR["Enhanced Oversight Flag"] --> CL["Claims Rules & Billing Ramp Analytics"]
        CL --> BP["Bipartite Patient Cohort Migration Detector"]
        BP --> SIG["Post-Enrollment Risk Signal JSON"]
    end
    HU --> PR
    SIG --> L1
```

---

## Component Map & Specification Alignment

| Component | Code Location | Key Algorithms & Methods | What It Catches |
|---|---|---|---|
| **Synthetic Generator** | [`src/ebv_detector/synthetic/generator.py`](src/ebv_detector/synthetic/generator.py) | Federal fraud takedown simulation (DOJ 2026, CMS CRUSH) | Synthesizes legitimate controls & 6 distinct EBV fraud rings across all red flags |
| **Entity Resolution** | [`src/ebv_detector/entity_resolution/`](src/ebv_detector/entity_resolution/) | Fellegi-Sunter log2 weights, Jaro-Winkler and Levenshtein comparison, Double Metaphone for blocking | The same person or organization behind an earlier application, despite typos or a changed name |
| **Near-Match Queue** | [`src/ebv_detector/entity_resolution/near_match_queue.py`](src/ebv_detector/entity_resolution/near_match_queue.py) | Queue management with LINK, VOID, END_DATE, DECOUPLE actions | Human-in-the-loop triage for borderline candidate pairs |
| **Relationship Graph** | [`src/ebv_detector/graph/`](src/ebv_detector/graph/) | SQLite Recursive CTE (`WITH RECURSIVE`), temporal bounds | Paths of up to 3 hops, in force on the application date, between applicants and sanctioned seeds |
| **Indirect Ownership** | [`src/ebv_detector/graph/traversal.py`](src/ebv_detector/graph/traversal.py) | Recursive path multiplication along corporate holding trees | Hidden masterminds holding >= 5% indirect equity via holding companies. Each owner's latest reported stake replaces earlier ones, and counts only while it is in force |
| **Supernode Damping** | [`src/ebv_detector/graph/supernodes.py`](src/ebv_detector/graph/supernodes.py) | A node with 30 or more distinct neighbors in force on the date passes on only 0.1 of the PageRank risk that reaches it (PageRank only) | Keeps registered agents and large campuses from spreading risk to unrelated providers |
| **Personalized PageRank** | [`src/ebv_detector/graph/risk_propagation.py`](src/ebv_detector/graph/risk_propagation.py) | Random Walk with Restart (PPR) from sanctions in force on the application date | Network proximity to fraud rings |
| **Address Risk** | [`src/ebv_detector/address/`](src/ebv_detector/address/) | USPS CASS/DPV/CMRA hygiene, canonical address matching, facility-residential mismatch, density clustering, FQHC allowlist | Mailbox stores (UPS store/PMB), PO Boxes, virtual offices, 4 or more unrelated organizations in one suite |
| **Anomaly & MinHash** | [`src/ebv_detector/anomaly/`](src/ebv_detector/anomaly/) | Telemetry velocity tracking, MinHash over 3-word shingles | Rapid formation (<30 days), shared IP/device mills, templated policy manuals. A decision counts only submissions filed by its own date |
| **Checkpoint 2 Claims** | [`src/ebv_detector/claims/`](src/ebv_detector/claims/) | Robust median/MAD z-scores, CUSUM across months, hard billing edits | Zero-to-millions ramps, sustained climbs that no single month shows, >24h/day impossible clinician hours, inpatient/deceased overlaps. Only the provider's own claims count, once each, and only those dated from 30 days before to 365 days after the application date; claims with no rendering NPI are left out of the hours check, and undated claims are reported but not scored |
| **Patient Migration Network** | [`src/ebv_detector/claims/patient_sharing.py`](src/ebv_detector/claims/patient_sharing.py) | Timed provider-patient overlap (10 or more patients and 20% or more of the roster) | Groups of patients moved from a sanctioned provider to a new one; a patient counts only if still being seen there in the months before the move, and arrived while the sanction was in force, within 365 days of its start |
| **Layer 1 Authoritative Gate** | [`src/ebv_detector/pipeline/layer1_rules.py`](src/ebv_detector/pipeline/layer1_rules.py) | Deterministic rules (42 CFR 455.450, 455.416, 455.436) | Sets the ACA tier, raising it to High after a sanction; matches sanctioned NPIs (the applicant's and every listed clinician's), tax IDs, people, phones, and bank accounts; finds excluded owners behind holding companies, whether the owner is listed directly or linked by SSN/DOB or tax ID; flags a disclosed prior termination; records possible grounds for a person to decide |
| **Layer 2 Advisory Scorer** | [`src/ebv_detector/pipeline/layer2_advisory.py`](src/ebv_detector/pipeline/layer2_advisory.py) | Assistive queue scoring, explainable evidence panels | Queue triage priority (0-100), transparent reason codes, recommended actions. One sanction reached several ways (direct match, graph path, ownership chain) counts once. A score of 40 or more stops auto-approval and sends the application to a person. A program integrity referral is suggested only when Layer 1 matched the sanctioned party itself (NPI, tax ID, person, bank account or owner); a shared phone, address or graph link asks a person to verify the connection first |
| **Audit Logger** | [`src/ebv_detector/pipeline/audit.py`](src/ebv_detector/pipeline/audit.py) | SHA-256 feature vector hashing, cryptographic log chaining | Edits, deletions, and reordering of decision records (optional file storage: `EBV_AUDIT_LOG_PATH`) |
| **Evaluation Harness** | [`src/ebv_detector/evaluation/harness.py`](src/ebv_detector/evaluation/harness.py) | Precision, recall, F1, Precision@10, PR-AUC, score-only check, latency | Measures detection and review burden on the synthetic cohort |

---

## Benchmark Performance Results

Results on the synthetic cohort. They show that the detectors work on the scenarios they were built for, not how accurate the system would be on real providers. Latency varies by machine.

How the benchmark is scored:

- **Detection counts signals only.** An application is flagged when it has a possible ground, a Layer 1 fact, a HIGH or CRITICAL advisory score, or a claims finding. Being in a Moderate or High tier is not detection: every such application is reviewed under 42 CFR 455.450, so tier review is reported on its own as workload.
- **Each application is scored as of its own decision**, using only the applications received before it. The first Scenario 4 ring member applies alone, so it is missed at decision time and caught when later ring members arrive and it is re-scored. That is reported as "Caught Later by Re-scoring" and not counted as a true positive.
- **Labels are never used while scoring.** Peer billing groups come from reference volumes only, and flipping every label leaves every score unchanged.
- **Five legitimate Moderate-tier controls** each have one realistic feature that looks risky: a new LLC, aides billing without rendering NPIs, a hospital-campus tenant, a shared credentialing-vendor device, and an established clinic. They go to tier review, but no signal flags them.

```
======================================================================
          EBV DETECTION BENCHMARK EVALUATION REPORT
======================================================================
Total Cohort Evaluated:       28 providers
  - Fraud / Sham Targets:     8
  - Legitimate Controls:      20 (5 in Moderate/High tiers)
----------------------------------------------------------------------
DETECTION (signals only, scored as of each decision; tier alone does not count)
True Positives:               7
False Positives:              0
True Negatives:               20
False Negatives:              1
Precision:                    100.0%
Recall (Sensitivity):         87.5%
F1 Score:                     0.933
Precision@10 / PR-AUC:        80.0% / 1.000
Score-Only Ablation F1:       0.933
False Positive Rate (FPR):    0.0%
Clean Moderate/High flagged:  0 of 5
Caught Later by Re-scoring:   1
----------------------------------------------------------------------
WORKLOAD
Tier Review (42 CFR 455.450): 8 of 8 fraud, 5 of 20 clean
Clean Apps Reviewed for Tier Only: 5
Review Burden on Clean Apps:  25.0% (any human work, tier included)
Average Evaluation Latency:   3.72 ms / app
----------------------------------------------------------------------
SCENARIO-BY-SCENARIO DETECTION:
  * Scenario 1: Formed 8 days before applying; CMRA mailbox store add... -> PASSED [DETECTED]
  * Scenario 2: Straw owner fronting for holding company 60% owned by... -> PASSED [DETECTED]
  * Scenario 3: New LLC re-entering with identical EFT routing/accoun... -> PASSED [DETECTED]
  * Scenario 4: Multi-entity cluster formed in same week with identic... -> LATE [DETECTED AFTER RE-SCORING]
  * Scenario 5: 3-month ramp to $3.5M with 32h/day billed per clinici... -> PASSED [DETECTED]
  * Scenario 6: Sudden 85% patient cohort migration from suspended so... -> PASSED [DETECTED]
======================================================================
```

The cohort has only 8 targets, so 80% is the highest possible Precision@10. Tied scores are ranked with clean applications first, so ties never make the ranking look better than it is.

---

## Getting Started & Execution

Needs Python 3.9 or later. There are no packages to install.

### 1. Run All Unit & Integration Tests
```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

### 2. Run the Interactive CLI Demonstration
```bash
PYTHONPATH=src python3 demo.py
```

### 3. Run Benchmark Harness
```bash
PYTHONPATH=src python3 -c "
from ebv_detector.evaluation.harness import EvaluationHarness
report = EvaluationHarness().run_benchmark()
report.print_summary()
"
```

### 4. Run the API and Dashboard
```bash
python3 serve.py --host 127.0.0.1 --port 8080
```
Then open http://127.0.0.1:8080. The dashboard page loads React and Tailwind from public CDNs, so it needs internet access.

| Variable | Default | Purpose |
|---|---|---|
| `HOST` | `0.0.0.0` | Address to listen on. The default accepts connections from other machines. |
| `PORT` | `8080` | Port to listen on. |
| `EBV_DB_PATH` | in memory | File for the graph database. |
| `EBV_AUDIT_LOG_PATH` | in memory | File for the audit log. |

The API has no login. Keep it on `127.0.0.1` and do not give it real data.

To score an application without keeping it, send `"dry_run": true` to `/api/evaluate/enrollment`.
