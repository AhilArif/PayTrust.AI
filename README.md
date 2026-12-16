<div align="center">

# 🛡️ PayTrust AI — Governance, Fraud Risk Engineering & University Fee Gateway

**End-to-End AI Governance Pipeline aligned with NIST AI RMF 1.0 & a Unified 5-Pillar Risk Framework**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20imbalanced--learn-F7931E?logo=scikitlearn&logoColor=white)
![Framework](https://img.shields.io/badge/Framework-NIST%20AI%20RMF%201.0-0D9488)
![Release Status](https://img.shields.io/badge/Release%20Decision-NO--GO%20(Shadow%20Only)-DC2626)

*Case Study 1.1 (Exercises 1–4) + Hypothetical Pakistani University Admission-Fee Payment Gateway*

</div>

---

## 📖 Overview

**PayTrust AI** demonstrates why **headline model accuracy (e.g., 96%) cannot authorize automated AI deployment** in high-stakes financial systems. Set in a hypothetical payment processor in Pakistan and extended to a **University Admission-Fee Payment Gateway**, a false fraud block near an admission deadline can cost a student their enrollment—while a separate loan-approval model exhibits an unresolved **25 percentage-point group approval disparity (70% vs. 45%)**.

Rather than evaluating accuracy in isolation, this repository connects **ML experimentation**, **imbalance handling**, **validation-only threshold optimization**, **human-review simulation**, **adversarial & drift monitoring**, and **formal governance artifacts** into a single **NIST AI RMF (`GOVERN → MAP → MEASURE → MANAGE`)** and **5-Pillar Risk** pipeline.

> ⚠️ **Educational & Research Notice:** Human reviewers, appeal outcomes, and PKR harm costs are **simulated for retrospective evaluation**. The current formal decision across **Fraud Detection**, **University Fee Automation**, and **Loan Approvals** is **`NO-GO` for live deployment** (offline / shadow testing only).

---

## ✨ Key Capabilities

- **🔬 24-Scenario ML & Governance Benchmark:** Evaluates **3 classifiers** (`Logistic Regression`, `Random Forest`, `Hist Gradient Boosting`) × **4 imbalance strategies** (`None`, `Class Weight`, `Random Undersampling`, `SMOTE`) × **2 decision phases** (`Ungoverned` vs. `Governed` two-threshold routing).
- **🛡️ Unified 5-Pillar AI Risk Scorecard:** Connects **Algorithmic**, **Ethical & Explainability**, **Regulatory & Compliance**, **Infrastructure & Operations**, and **Security** risks into one release gate decision.
- **🔐 Technical Security & Privacy Controls:**
  - Direct **PII Column Scanner** blocking uploads containing `cnic`, `email`, `phone`, `student_id`, `card_number`, `iban`, etc.
  - **Auto-cleanup** of temporary uploaded CSV files after execution.
  - **SHA-256 Artifact Integrity Verification** for `selected_model.joblib`.
  - **Adversarial Evasion Stress Test** measuring fraud recall drop under transaction-splitting / perturbation attacks.
- **📡 Operational Infrastructure & Drift Monitoring:**
  - **Population Stability Index (PSI)** & **KS-stat** monitoring across features (`train` vs. `test`) and predicted scores (`validation` vs. `test`).
  - **Human-Review SLA Simulation** estimating queue clearance under a `3×` admission-deadline surge.
  - **Automated Kill-Switch Triggers** for FPR, recall, queue overflow, and score drift.
- **⚖️ Explainability & Fairness Diagnostics:**
  - **Permutation Importance** with **programmatic blocking** of customer reason codes when using opaque PCA features (`V1–V28`).
  - Quantitative **Loan Disparity Diagnostic** (`25 pp` gap, Disparate Impact Ratio `0.643 < 0.80` four-fifths rule).
- **📊 Dual Interactive Dashboards:**
  - **Live Streamlit Command Center** (`dashboard_app.py`) with 4 deep-dive governance tabs, view-only artifact inspection, and live dataset switching/execution.
  - **Self-Contained Offline HTML Dashboards** (`build_dashboard.py` → `.html` with embedded Plotly.js).

---

## 🏛️ Architecture: NIST AI RMF + 5 Risk Pillars

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    GOVERN (Policies, Owners, Sign-Offs)                 │
├──────────────────┬──────────────────┬─────────────────┬─────────────────┤
│       MAP        │     MEASURE      │     MANAGE      │    SECURITY     │
│  • Data Form     │  • 12 Models     │  • Two-Stage    │  • PII Guard    │
│  • Provenance    │  • PR-AUC / F1   │    Thresholds   │  • Model SHA256 │
│  • PII Scan      │  • Segment Gap   │  • PSI Drift    │  • Adversarial  │
│  • Case Harm     │  • Loan DI (R6)  │  • Kill-Switch  │    Evasion Test │
└──────────────────┴──────────────────┴─────────────────┴─────────────────┘
                                     │
                                     ▼
          Unified Release Gates + Risk Register + Hash-Chained Log
                     (Overall Decision: NO-GO LIVE RELEASE)
```

---

## 📁 Repository Structure

```text
PayTrust.AI/
├── PayTrust_Case_Study_Exercises_1_to_4.ipynb  # 76-cell Colab notebook (61 original + 15 extension cells)
├── paytrust_exercises.py                       # Core ML, threshold tuning, gates, audit log & pipeline CLI
├── governance_extensions.py                    # 5-pillar diagnostics (Security, Drift, SLA, Explainability, Loan DI)
├── dashboard_app.py                            # Live Streamlit Governance Command Center (view-only artifacts)
├── build_dashboard.py                          # Standalone offline HTML dashboard builder
├── paytrust_dashboard.html                     # Pre-built offline interactive dashboard (simulated run)
├── ASSIGNMENT_REPORT.md                        # Full narrative report for Exercises 1–4
├── requirements.txt                            # Python dependencies
├── results/                                    # Lab-simulated experiment outputs (4,000 holdout txns)
│   ├── data_form.json
│   ├── model_form.json
│   ├── model_comparison.csv
│   ├── governance_gates.csv
│   ├── risk_register.csv
│   ├── experiment_audit_log.csv
│   ├── experiment_summary.json
│   ├── five_pillar_assessment.json
│   ├── evaluation_predictions_demo.csv
│   ├── governance_dashboard.html
│   └── selected_model.joblib
├── online_results/                             # Public ULB dataset experiment outputs (56,746 holdout txns)
│   └── ... (same artifact bundle + governance_dashboard.html)
└── data/                                       # Gitignored local dataset cache (creditcard.csv)
```

---

## 🚀 Getting Started

### 1. Prerequisites & Installation

Requires **Python 3.9+**.

```bash
git clone https://github.com/AhilArif/PayTrust.AI.git
cd PayTrust.AI
pip install -r requirements.txt
```

### 2. Launch the Live Streamlit Dashboard (Recommended)

```bash
streamlit run dashboard_app.py --server.port 8501
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser. From the sidebar, you can:
- Switch between **Simulated lab demonstration** (`results/`) and **Online dataset experiment** (`online_results/`).
- Re-run the **Simulated** or **Public online ULB dataset** pipeline directly from the UI.
- Upload a compatible fraud CSV (`Class`, `Amount`, `V1–V28`) — automatically scanned for PII and purged after execution.

### 3. Run Experiments via CLI

#### A. Offline Reproducible Lab Simulation (`results/`)
```bash
python paytrust_exercises.py --source simulated --fast --demo-n 4000 --output-dir results
python build_dashboard.py --output-dir results --html-path paytrust_dashboard.html
```

#### B. Public ULB Credit Card Fraud Dataset (`online_results/`)
*Downloads ~151 MB from the Hugging Face educational mirror (with OpenML ID `1597` fallback) or uses cached `data/creditcard.csv`.*
```bash
python paytrust_exercises.py --source online --fast --output-dir online_results
python build_dashboard.py --output-dir online_results --html-path online_results/governance_dashboard.html
```

#### C. Custom Local Compatible CSV
```bash
python paytrust_exercises.py --source online --local-csv path/to/creditcard.csv --fast --output-dir online_results
```

### 4. View Offline HTML Dashboard (No Server Required)
Open any of these directly in any web browser:
- `paytrust_dashboard.html`
- `results/governance_dashboard.html`
- `online_results/governance_dashboard.html`

### 5. Run on Google Colab
Upload `PayTrust_Case_Study_Exercises_1_to_4.ipynb` to Google Colab and choose **Runtime → Run all**.

---

## 📊 Experimental Results Summary

Validation data selects the candidate model and decision thresholds (`ALLOW` / `REVIEW` / `AUTO-BLOCK`) **without touching holdout test metrics**. On both datasets, **`Random Forest` (`None` resampling)** was selected on validation.

### Validation-Selected Candidate (`Random Forest` + `None`)

| Metric | Lab-Simulated (`results/`, Test = 4,000) | Public ULB Online (`online_results/`, Test = 56,746) |
|---|---|---|
| **Fraud Prevalence (Test)** | `2.30%` (92 frauds) | `0.13%` (74 frauds) |
| **Validation Thresholds (Review / Auto-Block)** | `0.100` / `0.350` | `0.200` / `0.350` |
| **Accuracy (Ungoverned → Governed)** | `98.00% → 98.88%` | `99.95% → 99.95%` |
| **Precision (Ungoverned → Governed)** | `75.00% → 74.23%` | `92.16% → 84.85%` |
| **Recall (Ungoverned → Governed)** | `19.57% → 78.26%` | `63.51% → 75.68%` |
| **F1 Score (Ungoverned → Governed)** | `0.310 → 0.762` | `0.752 → 0.800` |
| **PR-AUC** | `0.534` | `0.757` |
| **False Positive Rate (Ungoverned → Governed)** | `0.154% → 0.640%` | `0.007% → 0.018%` |
| **Simulated Review Queue** | `191` txns (`4.78%`) | `22` txns (`0.039%`) |
| **Illustrative Scenario Cost (PKR)** | `1,489,000 → 523,450 PKR` | `546,000 → 384,900 PKR` |
| **Segment FPR Gap** | `0.526 pp → 1.077 pp` (**FAIL** `> 0.5 pp`) | Not measurable (no segment field) |
| **Adversarial Flagged Recall** | `37.0%` (`-45.7 pp` drop → **FAIL**) | `77.0%` (**PASS**) |
| **Score Drift PSI (Valid → Test)** | `0.0037` (`STABLE`) | `0.0010` (`STABLE`) |

### Release Gates & 5-Pillar Decision
- **Numeric Gates Passed (`3 / 9`):** `Fraud FPR <= 1%`, `Fraud recall >= 70%`, `Review queue <= 5%`.
- **Gates Failed / Open (`6 / 9`):** Segment FPR gap (`<= 0.5 pp`), independent protected-group fairness, university admission-fee domain validation, operational review/appeal desk, legal/privacy/audit/model-risk sign-offs, and separate loan approval disparity (`70% vs 45%`, `25 pp` gap, Disparate Impact Ratio `0.643 < 0.80`).
- **Final Recommendation:** **`NO-GO`** for automated live fraud blocking, university fee blocking, and loan approvals.

---

## 📦 Generated Governance Artifacts

| Artifact | Purpose |
|---|---|
| `data_form.json` | Dataset lineage, SHA-256 fingerprint, split design, schema ranges, privacy/consent status, and limitations |
| `model_form.json` | Selected model version, validation thresholds, holdout metrics, review assumptions, and release constraints |
| `model_comparison.csv` | Complete 24-row benchmark across all 3 models × 4 imbalance treatments × 2 governance phases |
| `governance_gates.csv` | Explicit Pass / Fail release gates grounded in observed evidence |
| `five_pillar_assessment.json` | Unified 5-pillar scorecard, PII scan, SHA-256 verification, adversarial test, PSI drift, SLA, explainability, loan disparity, and sign-off checklist |
| `risk_register.csv` | Open risk register (`R1–R6`) with severity, named owners, and required mitigations |
| `experiment_audit_log.csv` | SHA-256 hash-chained software execution trail (explicitly marked `NOT A HUMAN SIGN-OFF`) |
| `evaluation_predictions_demo.csv` | Anonymized evaluation predictions (no PII or transaction IDs) |
| `selected_model.joblib` | Validation-selected estimator (load only from trusted sources after verifying SHA-256) |

---

## ⚠️ Critical Limitations

1. **Simulated Human Review:** Governed outcomes simulate reviewer behavior retrospectively using ground-truth labels (`92%` fraud catch, `97%` legitimate pass) and do not represent verified human desk performance.
2. **Dataset Transferability:** ULB data consists of anonymized 2013 European card transactions (`V1–V28` PCA features) and cannot validate Pakistani university admission-fee behavior or protected-group fairness.
3. **Illustrative Cost Model:** PKR weights (`1,500 PKR` false block, `20,000 PKR` missed fraud, `150 PKR` review, `300 PKR` friction) are teaching assumptions from the original lab.
4. **No Live Authorization:** Software audit logs and passing numeric metrics do not substitute for legal, privacy, security, and operational sign-offs.

---

## 📚 Documentation & References

- [ASSIGNMENT_REPORT.md](./ASSIGNMENT_REPORT.md) — Detailed academic write-up for Exercises 1–4
- [NIST AI Risk Management Framework (AI RMF 1.0)](https://airc.nist.gov/airmf-resources/airmf/)
- [ULB Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [Hugging Face Mirror](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection) · [OpenML ID 1597](https://www.openml.org/search?type=data&id=1597)
