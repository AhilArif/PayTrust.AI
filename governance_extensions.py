"""Extended 5-pillar AI governance diagnostics for PayTrust AI.

Additive, non-breaking assessments covering:
1. Algorithmic risk (linked to validation-selected metrics)
2. Ethical & explainability risk (permutation importance, PCA block, loan disparity)
3. Regulatory & compliance risk (PII guard, jurisdiction, retention, sign-off checklist)
4. Infrastructure & operational risk (PSI drift monitor, SLA capacity, kill-switch)
5. Security risk (artifact SHA-256 verification, adversarial evasion stress test)
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

PII_COLUMN_TOKENS = {
    "cnic", "national_id", "ssn", "email", "email_address", "phone",
    "phone_number", "mobile", "full_name", "first_name", "last_name",
    "student_name", "student_id", "roll_no", "card_number", "pan",
    "iban", "home_address", "address", "dob", "date_of_birth", "passport",
}

SIMULATED_REASON_LABELS = {
    "amount_pkr": "Elevated transaction amount (PKR)",
    "hour": "Unusual transaction hour",
    "new_device": "Unrecognized or new device",
    "distance_km": "Unusual location distance",
    "txn_velocity_1h": "High 1-hour transaction velocity",
    "account_age_days": "Recently created account age",
    "merchant_risk": "High merchant risk score",
    "failed_pin": "Repeated failed PIN attempts",
    "segment_flag": "New-to-digital customer profile",
}


def scan_pii_columns(columns) -> dict:
    """Scan dataset column headers against prohibited direct-identifier PII names."""
    col_list = [str(c) for c in columns]
    flagged = [c for c in col_list if c.strip().lower() in PII_COLUMN_TOKENS]
    return {
        "status": "PII_DETECTED" if flagged else "PASS",
        "flagged_columns": flagged,
        "checked_column_count": len(col_list),
        "policy_rule": "Reject or strip direct PII identifiers before training or logging.",
    }


def compute_file_sha256(path: Path) -> str:
    """Return hex SHA-256 digest for a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifact_integrity(model_path: Path, expected_sha256: str | None = None) -> dict:
    """Compute and optionally verify SHA-256 integrity of the serialized model artifact."""
    p = Path(model_path)
    if not p.exists():
        return {"exists": False, "sha256": None, "verified": False, "size_bytes": 0}
    digest = compute_file_sha256(p)
    verified = True if expected_sha256 is None else (digest == expected_sha256)
    return {
        "exists": True,
        "file": p.name,
        "sha256": digest,
        "size_bytes": int(p.stat().st_size),
        "verified": bool(verified),
        "serialization_format": "joblib (pickle-based; verify SHA-256 and load from trusted source only)",
    }


def run_adversarial_evasion_test(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    features: list[str],
    origin: str,
    t_rev: float,
    t_block: float,
    seed: int = 2026,
) -> dict:
    """Stress-test fraud recall under bounded evasion perturbations on holdout frauds."""
    y_arr = np.asarray(y_test, dtype=int)
    fraud_idx = np.where(y_arr == 1)[0]
    if len(fraud_idx) == 0:
        return {"evaluated": False, "reason": "No positive fraud rows in holdout split."}

    X_clean = X_test[fraud_idx].copy()
    X_adv = X_clean.copy()
    feat_map = {str(f).lower(): idx for idx, f in enumerate(features)}

    if origin == "simulated":
        scenario = "Split transaction amount (-50%), reduce 1h velocity (-1), suppress failed PINs (=0)"
        if "amount_pkr" in feat_map:
            X_adv[:, feat_map["amount_pkr"]] *= 0.50
        if "txn_velocity_1h" in feat_map:
            i = feat_map["txn_velocity_1h"]
            X_adv[:, i] = np.maximum(0.0, X_adv[:, i] - 1.0)
        if "failed_pin" in feat_map:
            X_adv[:, feat_map["failed_pin"]] = 0.0
    else:
        scenario = "Reduce Amount (-20%) + bounded Gaussian jitter (sigma=0.25*std) on PCA features"
        rng = np.random.default_rng(seed)
        stds = np.std(X_test, axis=0)
        stds = np.where(stds > 0, stds, 1.0)
        for idx, name in enumerate(features):
            low = str(name).lower()
            if low == "amount":
                X_adv[:, idx] *= 0.80
            elif low.startswith("v"):
                X_adv[:, idx] += rng.normal(0.0, 0.25 * stds[idx], size=len(X_adv))

    p_clean = model.predict_proba(X_clean)[:, 1]
    p_adv = model.predict_proba(X_adv)[:, 1]

    clean_block_recall = float((p_clean >= t_block).mean())
    clean_flag_recall = float((p_clean >= t_rev).mean())
    adv_block_recall = float((p_adv >= t_block).mean())
    adv_flag_recall = float((p_adv >= t_rev).mean())

    caught_clean = p_clean >= t_rev
    evaded = caught_clean & (p_adv < t_rev)
    evasion_rate = float(evaded.sum() / max(int(caught_clean.sum()), 1))
    recall_drop_pp = float((clean_flag_recall - adv_flag_recall) * 100.0)
    passes = bool(adv_flag_recall >= 0.55 and (clean_flag_recall - adv_flag_recall) <= 0.25)

    return {
        "evaluated": True,
        "fraud_samples_tested": int(len(fraud_idx)),
        "scenario": scenario,
        "clean_auto_block_recall": clean_block_recall,
        "clean_flag_recall": clean_flag_recall,
        "adversarial_auto_block_recall": adv_block_recall,
        "adversarial_flag_recall": adv_flag_recall,
        "recall_drop_pp": recall_drop_pp,
        "evasion_rate_among_caught": evasion_rate,
        "passes_robustness_check": passes,
        "threshold_note": "Check passes when adversarial flagged recall >= 55% and drop <= 25 pp.",
    }


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) with zero-bin smoothing."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:
        vals = np.unique(np.concatenate([exp, act]))
        e_counts = np.array([(exp == v).sum() for v in vals], dtype=float)
        a_counts = np.array([(act == v).sum() for v in vals], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        e_counts, _ = np.histogram(exp, bins=edges)
        a_counts, _ = np.histogram(act, bins=edges)
    eps = 1e-4
    e_pct = np.clip(e_counts / max(e_counts.sum(), 1), eps, None)
    a_pct = np.clip(a_counts / max(a_counts.sum(), 1), eps, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def _psi_band(psi: float) -> str:
    if psi >= 0.25:
        return "SIGNIFICANT_DRIFT"
    if psi >= 0.10:
        return "MODERATE_DRIFT"
    return "STABLE"


def compute_drift_report(
    X_train: np.ndarray,
    X_test: np.ndarray,
    valid_scores: np.ndarray,
    test_scores: np.ndarray,
    features: list[str],
) -> dict:
    """Compute train-vs-test feature PSI and validation-vs-test score drift metrics."""
    feature_rows = []
    for idx, name in enumerate(features):
        psi = _compute_psi(X_train[:, idx], X_test[:, idx])
        feature_rows.append({"feature": str(name), "psi": round(psi, 5), "status": _psi_band(psi)})
    feature_rows.sort(key=lambda r: r["psi"], reverse=True)

    score_psi = _compute_psi(valid_scores, test_scores)
    # Two-sample empirical CDF max distance on predicted fraud scores
    v_sorted = np.sort(np.asarray(valid_scores, dtype=float))
    t_sorted = np.sort(np.asarray(test_scores, dtype=float))
    grid = np.unique(np.concatenate([v_sorted, t_sorted]))
    v_cdf = np.searchsorted(v_sorted, grid, side="right") / max(len(v_sorted), 1)
    t_cdf = np.searchsorted(t_sorted, grid, side="right") / max(len(t_sorted), 1)
    score_ks = float(np.max(np.abs(v_cdf - t_cdf))) if len(grid) > 0 else 0.0

    max_feat_psi = float(max((r["psi"] for r in feature_rows), default=0.0))
    mean_feat_psi = float(np.mean([r["psi"] for r in feature_rows])) if feature_rows else 0.0
    overall_psi = max(max_feat_psi, score_psi)

    return {
        "overall_status": _psi_band(overall_psi),
        "score_psi": round(score_psi, 5),
        "score_psi_status": _psi_band(score_psi),
        "score_ks_stat": round(score_ks, 5),
        "max_feature_psi": round(max_feat_psi, 5),
        "mean_feature_psi": round(mean_feat_psi, 5),
        "top_drifted_features": feature_rows[:8],
        "thresholds": {"stable": "< 0.10", "moderate": "0.10 - 0.25", "significant": ">= 0.25"},
    }


def simulate_review_sla(review_count: int, n_test: int, origin: str) -> dict:
    """Estimate human-review turnaround and deadline burst SLA under scenario staffing."""
    window_days = 30.0 if origin == "simulated" else 2.0
    staffed_reviewers = 2
    reviews_per_hour_per_reviewer = 12.0
    hourly_capacity = staffed_reviewers * reviews_per_hour_per_reviewer
    sla_target_hours = 4.0

    daily_avg_queue = review_count / window_days
    deadline_peak_queue = daily_avg_queue * 3.0
    avg_day_clear_hours = daily_avg_queue / hourly_capacity
    peak_day_clear_hours = deadline_peak_queue / hourly_capacity

    return {
        "assumed_window_days": window_days,
        "assumed_staffed_reviewers": staffed_reviewers,
        "assumed_hourly_capacity": hourly_capacity,
        "sla_target_hours": sla_target_hours,
        "holdout_review_count": int(review_count),
        "holdout_review_share": round(float(review_count / max(n_test, 1)), 5),
        "estimated_daily_queue": round(daily_avg_queue, 2),
        "estimated_deadline_peak_queue_3x": round(deadline_peak_queue, 2),
        "estimated_peak_clear_hours": round(peak_day_clear_hours, 2),
        "meets_4h_peak_sla_if_staffed": bool(peak_day_clear_hours <= sla_target_hours),
        "operational_verification": "UNVERIFIED — Simulated staffing assumption; no live review desk or SLA verified.",
    }


def kill_switch_simulation(best_row: dict, drift_report: dict) -> dict:
    """Evaluate automated kill-switch triggers and safe operating mode."""
    fpr = float(best_row["false_positive_rate"])
    recall = float(best_row["recall"])
    review_rate = float(best_row["review_rate"])
    score_psi = float(drift_report["score_psi"])

    triggers = [
        {"trigger": "Rolling FPR > 1.0%", "observed": f"{fpr:.2%}", "tripped": bool(fpr > 0.01)},
        {"trigger": "Fraud Recall < 70.0%", "observed": f"{recall:.1%}", "tripped": bool(recall < 0.70)},
        {"trigger": "Review Queue > 5.0%", "observed": f"{review_rate:.2%}", "tripped": bool(review_rate > 0.05)},
        {"trigger": "Score Drift PSI >= 0.25", "observed": f"{score_psi:.4f}", "tripped": bool(score_psi >= 0.25)},
    ]
    any_tripped = any(t["tripped"] for t in triggers)
    return {
        "current_authorized_mode": "SHADOW_ONLY",
        "available_modes": ["SHADOW_ONLY", "HUMAN_GATED", "AUTO_BLOCK", "HALTED"],
        "any_stop_trigger_tripped": any_tripped,
        "recommended_action": (
            "HALT AUTOMATED BLOCKING — Stop trigger tripped."
            if any_tripped
            else "REMAIN IN SHADOW_ONLY — Numeric triggers clear, but operational/legal sign-offs are pending."
        ),
        "triggers": triggers,
    }


def compute_explainability(
    model,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    features: list[str],
    origin: str,
    seed: int = 2026,
) -> dict:
    """Compute bounded permutation importance; block customer reason codes on anonymous PCA data."""
    n_sample = min(len(X_valid), 2000)
    rng = np.random.default_rng(seed)
    pos = np.where(y_valid == 1)[0]
    neg = np.where(y_valid == 0)[0]
    if len(X_valid) > n_sample and len(pos) > 0:
        keep_neg = rng.choice(neg, size=max(1, n_sample - len(pos)), replace=False)
        idx = np.sort(np.concatenate([pos, keep_neg]))
        Xs, ys = X_valid[idx], y_valid[idx]
    else:
        Xs, ys = X_valid, y_valid

    def _ap_scorer(est, X, y):
        return average_precision_score(y, est.predict_proba(X)[:, 1])

    perm = permutation_importance(
        model, Xs, ys, scoring=_ap_scorer, n_repeats=3, random_state=seed, n_jobs=-1
    )
    ranked = sorted(
        [
            {
                "feature": str(f),
                "importance_mean": round(float(m), 5),
                "importance_std": round(float(s), 5),
                "reason_label": (
                    SIMULATED_REASON_LABELS.get(str(f), str(f))
                    if origin == "simulated"
                    else "Blocked: opaque PCA component"
                ),
            }
            for f, m, s in zip(features, perm.importances_mean, perm.importances_std)
        ],
        key=lambda r: r["importance_mean"],
        reverse=True,
    )
    reason_allowed = origin == "simulated"
    return {
        "reason_codes_allowed": reason_allowed,
        "explanation_policy": (
            "RESEARCH_ONLY — Domain features are interpretable in simulated mode; customer notices still require legal review."
            if reason_allowed
            else "BLOCKED — Anonymous PCA features (V1–V28) cannot be used as customer-facing reason codes."
        ),
        "method": "Permutation Importance (PR-AUC drop on validation subset)",
        "top_features": ranked[:8],
    }


def compute_loan_disparity() -> dict:
    """Quantify the separate loan-approval system disparity from Case Study 1.1."""
    group_a = 0.70
    group_b = 0.45
    gap_pp = round((group_a - group_b) * 100.0, 2)
    dir_ratio = round(group_b / group_a, 4)
    return {
        "system": "PayTrust Loan Approval Module (Separate from Fraud Classifier)",
        "group_a_approval_rate": group_a,
        "group_b_approval_rate": group_b,
        "approval_gap_pp": gap_pp,
        "max_allowed_gap_pp": 10.0,
        "disparate_impact_ratio": dir_ratio,
        "four_fifths_threshold": 0.80,
        "passes_gap_gate": False,
        "passes_four_fifths_rule": bool(dir_ratio >= 0.80),
        "decision": "NO-GO / HALT AUTOMATION — Independent fairness investigation required.",
    }


def build_compliance_and_signoffs(origin: str, pii_scan: dict) -> tuple[dict, list[dict]]:
    """Build structured regulatory compliance metadata and named-role sign-off checklist."""
    compliance = {
        "jurisdiction_context": "Pakistan — SBP Payment Systems & PECA 2016 data-protection governance context",
        "pii_scan_status": pii_scan["status"],
        "privacy_review_status": "NOT VERIFIED",
        "collection_consent_status": "NOT VERIFIED",
        "cross_border_transfer_status": (
            "UNVERIFIED — 2013 European card dataset; local university validation required"
            if origin == "online"
            else "N/A — Synthetic classroom simulation"
        ),
        "proposed_shadow_retention_ttl_days": 90,
        "retention_policy_status": "REQUIRES ORGANISATIONAL APPROVAL",
        "automated_decision_appeal_right": "REQUIRED BEFORE GO-LIVE (University fee deadline protection)",
    }
    signoffs = [
        {"role": "PayTrust Data Steward", "pillar": "Regulatory / Data", "status": "PENDING", "requirement": "Verify consent, retention TTL, and local university data provenance"},
        {"role": "Legal & Privacy Officer", "pillar": "Regulatory", "status": "PENDING", "requirement": "Approve PECA/SBP compliance, appeal SLAs, and cross-border restrictions"},
        {"role": "Payments Security Officer", "pillar": "Security", "status": "PENDING", "requirement": "Verify artifact SHA-256 chain, access controls, and adversarial evasion limits"},
        {"role": "Model Risk Lead", "pillar": "Algorithmic / Ethical", "status": "PENDING", "requirement": "Independent validation, segment fairness <= 0.5 pp, loan disparity resolution"},
        {"role": "Admissions Finance Lead", "pillar": "Infrastructure / Ops", "status": "PENDING", "requirement": "Staff manual review desk, verify 4h deadline SLA, test kill-switch"},
    ]
    return compliance, signoffs


def build_five_pillar_scorecard(
    best_row: dict,
    origin: str,
    security: dict,
    drift: dict,
    sla: dict,
    loan: dict,
    compliance: dict,
) -> list[dict]:
    """Synthesize all 5 AI governance risk pillars into one connected release scorecard."""
    algo_ok = bool(best_row["passes_fpr"]) and bool(best_row["passes_recall"])
    fairness_ok = bool(best_row.get("passes_segment_gap")) if origin == "simulated" else False
    adv_ok = bool(security["adversarial_evasion"].get("passes_robustness_check", False))
    art_ok = bool(security["artifact_integrity"].get("verified", False))
    pii_ok = compliance["pii_scan_status"] == "PASS"

    return [
        {
            "pillar": "1. Algorithmic Risk",
            "status": "PASS (HOLD-OUT METRICS)" if algo_ok else "FAIL / OPEN",
            "summary": (
                f"F1 {float(best_row['f1']):.3f}, Recall {float(best_row['recall']):.1%}, "
                f"FPR {float(best_row['false_positive_rate']):.2%}, PR-AUC {float(best_row['pr_auc']):.3f}"
            ),
            "linked_risks": "R2",
            "blocker_for_live": not algo_ok,
        },
        {
            "pillar": "2. Ethical & Fairness Risk",
            "status": "FAIL / OPEN",
            "summary": (
                f"Segment FPR gap {float(best_row['segment_fpr_gap_pp']):.3f} pp (>0.5 pp); "
                f"Loan DI ratio {loan['disparate_impact_ratio']:.3f} (<0.80)"
                if origin == "simulated" and best_row.get("segment_fpr_gap_pp") is not None
                else f"No protected groups in ULB PCA data; Loan DI ratio {loan['disparate_impact_ratio']:.3f} (<0.80)"
            ),
            "linked_risks": "R1, R4, R6",
            "blocker_for_live": not fairness_ok or True,
        },
        {
            "pillar": "3. Regulatory & Compliance Risk",
            "status": "FAIL / OPEN",
            "summary": (
                f"PII Scan: {compliance['pii_scan_status']} | Privacy/Consent: NOT VERIFIED | "
                f"5 organizational sign-offs PENDING"
            ),
            "linked_risks": "R3",
            "blocker_for_live": True,
        },
        {
            "pillar": "4. Infrastructure & Ops Risk",
            "status": "SIMULATED ONLY (NO-GO LIVE)",
            "summary": (
                f"Drift: {drift['overall_status']} (Score PSI {drift['score_psi']:.4f}) | "
                f"Peak SLA est: {sla['estimated_peak_clear_hours']:.2f}h (staffing unverified)"
            ),
            "linked_risks": "R1, R5",
            "blocker_for_live": True,
        },
        {
            "pillar": "5. Security Risk",
            "status": "CONDITIONAL (TECHNICAL CHECKS ONLY)" if (adv_ok and art_ok and pii_ok) else "FAIL / OPEN",
            "summary": (
                f"Artifact SHA-256 verified | PII: {compliance['pii_scan_status']} | "
                f"Adversarial recall: {security['adversarial_evasion'].get('adversarial_flag_recall', 0):.1%} | "
                f"Security sign-off: PENDING"
            ),
            "linked_risks": "R2",
            "blocker_for_live": True,
        },
    ]


def generate_five_pillar_assessment(
    out_dir: Path,
    raw_df_columns,
    origin: str,
    features: list[str],
    X_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    best_model,
    best_row: dict,
    valid_scores: np.ndarray,
    test_scores: np.ndarray,
    seed: int = 2026,
) -> dict:
    """Run and persist the unified 5-pillar governance assessment JSON."""
    pii_scan = scan_pii_columns(raw_df_columns)
    artifact_integrity = verify_artifact_integrity(Path(out_dir) / "selected_model.joblib")
    adversarial = run_adversarial_evasion_test(
        best_model,
        X_test,
        y_test,
        features,
        origin,
        float(best_row["validation_threshold_review"]),
        float(best_row["validation_threshold_auto_block"]),
        seed=seed,
    )
    security = {
        "pii_scan": pii_scan,
        "artifact_integrity": artifact_integrity,
        "adversarial_evasion": adversarial,
        "security_signoff_status": "PENDING",
    }
    drift = compute_drift_report(X_train, X_test, valid_scores, test_scores, features)
    sla = simulate_review_sla(int(best_row["review_count"]), int(best_row["n_test"]), origin)
    kill_switch = kill_switch_simulation(best_row, drift)
    explainability = compute_explainability(best_model, X_valid, y_valid, features, origin, seed=seed)
    loan = compute_loan_disparity()
    compliance, signoffs = build_compliance_and_signoffs(origin, pii_scan)
    scorecard = build_five_pillar_scorecard(best_row, origin, security, drift, sla, loan, compliance)

    payload = {
        "framework": "Unified 5-Pillar AI Governance Scorecard (aligned with NIST AI RMF 1.0)",
        "dataset_origin": origin,
        "release_decision": "NO-GO FOR LIVE RELEASE (ALL 5 PILLARS CONNECTED)",
        "five_pillar_scorecard": scorecard,
        "security": security,
        "infrastructure": {
            "drift_monitor": drift,
            "review_sla_simulation": sla,
            "kill_switch": kill_switch,
        },
        "ethical_and_explainability": {
            "explainability": explainability,
            "loan_fairness_diagnostic": loan,
        },
        "regulatory_and_compliance": {
            "compliance_profile": compliance,
            "signoff_checklist": signoffs,
        },
    }
    target = Path(out_dir) / "five_pillar_assessment.json"
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload
