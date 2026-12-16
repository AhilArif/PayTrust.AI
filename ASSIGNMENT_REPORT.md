# Assignment: AI Governance Pipeline — PayTrust AI Case Study 1.1

## Purpose and source context

PayTrust AI, a hypothetical payment processor in Pakistan, reports 96% development accuracy on a fraud model, but Quality Assurance observes that some genuine payments are blocked. Separately, the lab case shows unequal loan approval rates for two customer groups. We must use evidence (not headline accuracy) to decide if PayTrust should launch, pilot or halt each AI system. The original notebook is a **classroom simulation**, not evidence from a real financial institution.

**Added case study:** a hypothetical **University Admission Fee Payment Gateway**. Students pay admission or registration fees; a mistaken decline close to a deadline may jeopardize enrollment. The same governance ideas transfer, but operational conclusions do not transfer automatically from a European credit-card dataset.

## Exercise 1 — Data Form and Model Form integrated with governance

### Data Form

The completed `results/data_form.json` is the artifact created during the GOV​ERN/MAP stage. It specifies data source and title, dataset fingerprint, training/validation/test size, split design, feature schema and target, prevalence, data cleaning, owner, permitted use, prohibited use, missing values/duplicates, privacy questions and fitness-for-purpose limitations. Validation checks require both fraud and genuine examples in each split. No training information is taken from the held-out test split.

### Model Form

The completed `results/model_form.json` belongs to MEASURE/MANAGE. It records model identity/version, training-data fingerprint, selected algorithm, class-imbalance method, validation-selected thresholds, fraud precision/recall/F1/PR-AUC, legitimate false-blocking rate, review capacity, expected cost, known fairness gaps, and proposed monitoring/appeals. `selected_model.joblib` is registered for educational reproducibility. The form **does not** claim legal approval, independent validation or functioning human review.

### Governance integration

The exercise pipeline is **GOVERN → MAP → MEASURE → MANAGE** (GOVERN operates across the others, as stated in the NIST AI RMF). It stores the Data Form and Model Form as versioned evidence inputs to `governance_gates.csv`, `risk_register.csv` and `experiment_audit_log.csv`. The software log has a hash chain, but it is **not** evidence of actual CTO signature or certified organizational controls.

## Exercise 2 — Online public fraud dataset

**Selected:** ULB Credit Card Fraud Detection dataset originally made available on Kaggle. Public description: 284,807 transactions and 492 fraud cases, strongly imbalanced. Source: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> and a publicly available educational mirror <https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection>.

The executable notebook supports download via the public CSV mirror or OpenML ID 1597. The label `Class` becomes `is_fraud`, with anonymous `V1`–`V28`, `Amount` and `Time` when present. Duplicates are removed before the split and numeric missing values are filled using training statistics only. Chronological 60/20/20 splits are used if original `Time` exists; if the alternate OpenML mirror omits `Time`, the notebook uses stratified 60/20/20 random splits and records that limitation.

**Execution status:** The public dataset could not be downloaded in the environment used to create this submission. Therefore no numeric performance claims for that online dataset have been fabricated. Run the appended notebook cells in connected Colab to generate the online result tables and corresponding dashboard.

## Exercise 3 — Machine learning and imbalance evaluation

Three algorithms were implemented: **Logistic Regression, Random Forest and Histogram Gradient Boosting**. Four treatments: **no correction, class weighting, random undersampling and SMOTE**. This produces 12 candidate runs, each reported **with and without governance**, giving 24 experiment comparison rows.

- **Ungoverned:** the trained model automatically blocks transactions with fraud probability >= 0.50. The system has no reviewer in this comparison.
- **Governed:** policy thresholds determine ALLOW, STEP-UP REVIEW and AUTO-BLOCK. Thresholds minimize validation-only expected cost subject to indicative fraud recall, false-block and review-capacity limits where possible. Human review is retrospectively **simulated** using a 92% fraud-catch rate and 97% legitimate-pass rate from classroom assumptions; it is not observed real-world review.
- **Test:** the selected candidate and thresholds are frozen before reporting holdout performance. Cost assumptions match the original lab: PKR 1,500/false block, 20,000/missed fraud, 150/review and 300/review friction.

### Reproducible lab-simulated demonstration (executed)

A 5-month, 4,000-transactions-per-month version of the uploaded PayTrust lab's synthetic generator was used. Train = 12,000 payments (months 1–3), validation = 4,000 (month 4), and unseen test = **4,000**, including **92 fraud cases (2.30%)**. The experiment code and seed are included; the notebook extension can instead operate directly on the original in-memory `txns` with 12,000 payments/month.

The candidate selected on validation evidence was **Random Forest, no imbalance correction**.

| Measure | Ungoverned | Governed with simulated reviewers |
|---|---:|---:|
| Accuracy | 98.00% | 98.88% |
| Fraud precision | 75.00% | 74.23% |
| Fraud recall | 19.57% | 78.26% |
| Fraud F1 | 0.310 | 0.762 |
| False-positive rate | 0.154% | 0.640% |
| True fraud blocked (TP) | 18 | 72 |
| Genuine transactions wrongly blocked (FP) | 6 | 25 |
| Missed fraud (FN) | 74 | 20 |
| Human-review queue | 0 | 191 (4.78%) |
| Illustrative cost | PKR 1,489,000 | PKR 523,450 |
| Gap between Established and New-to-digital FPRs | 0.526 pp | 1.077 pp |

**Interpretation:** Fraud recall and illustrative cost improved under the simulated review procedure, but more genuine transactions were stopped and the **group FPR gap exceeded the lab's 0.5 percentage-point limit**. PR-AUC of the underlying Random Forest stays constant (~0.534), because the decision policy changes without changing the fitted model's ranking of transactions. Improvement in hypothetical operational decisions does not imply a fairness or implementation pass.

## Exercise 4 — University Admission Fee Payment dashboard

The completed dashboard, `paytrust_dashboard.html`, includes:

- Case-study context and a fee payment / review / receipt / appeal process.
- Dataset provenance (clearly simulated or online, never silently mixed), holdout prevalence and a model-selection control.
- Interactive selectors for all 12 model/imbalance combinations and both governance phases.
- Accuracy-sensitive fraud precision/recall/F1, false-positive rates, PR-AUC, reviewer capacity and illustrative expected costs.
- Confusion matrix and comparison charts.
- Governance flow diagram, versioned thresholds, release gates, filled Data Form/Model Form, risk register and independent loan-model decision.

The standalone HTML includes all its visualization dependencies; it can be opened offline. `dashboard_app.py` is also supplied for a Streamlit version that can run a new online-data evaluation and rebuild the dashboard.

### Decision for the governance committee

**Fraud detection:** **NO-GO for full production launch** on evidence currently available. Use controlled **offline/shadow** evaluations while completing privacy, validation, independent audit, fairness, reviewer staffing, appeal readiness, incident response and security sign-offs. A limited live pilot must not be inferred solely from these simulated gates.

**University admissions fee system:** **NO-GO for automated live blocking** before validation on actual approved university-fee payment data, proven deadline-safe exception handling and appeals, data and model owner sign-off, and policy/legal clearance.

**Loan approvals:** **Separate NO-GO.** Original case study: Group A 70% approval rate, Group B 45%, a **25 percentage-point gap**. No conclusion about loan fairness follows from a separate fraud classifier.

## Ethical and research limitations

1. Published public fraud data are not Pakistani educational payment data. Anonymized `V1`–`V28` attributes do not permit evaluation of gender, religion, socioeconomic or other legally relevant fairness groups.
2. No real reviewer, appeal outcome, legal sign-off, production incident, live fraud label or customer harm was observed. Reviewers were simulated in the retrospective test using fraud ground-truth labels and fixed performance assumptions.
3. PKR costs and thresholds are **case-study scenario assumptions**, not NIST standards or verifiable estimates for the online dataset.
4. The demonstration uses data generation assumptions specified by the course's uploaded lab notebook. It does not validate any real bank, university, public policy or regulatory requirement.

## References

- User-uploaded `Case studies AI Governance.docx` (PayTrust Case Study 1.1).
- User-uploaded `PayTrust_AI_Governance_Final_Version_Done_17_Oct_2026_for_the_lab.ipynb` (original synthetic lab).
- NIST (2023), *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*: <https://airc.nist.gov/airmf-resources/airmf/>.
- Machine Learning Group, ULB / Worldline, *Credit Card Fraud Detection*: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>.
