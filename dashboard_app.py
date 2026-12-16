"""Optional Streamlit dashboard: run with `streamlit run dashboard_app.py`."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from paytrust_exercises import run
from build_dashboard import build
from governance_extensions import verify_artifact_integrity

ROOT = Path(__file__).parent

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PayTrust AI · Governance",
    layout="wide",
    page_icon="🛡️",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- Font & background ---- */
html, body, [class*="css"] { font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
.block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1380px; }

/* ---- Sidebar polish ---- */
[data-testid="stSidebar"] {
    background: linear-gradient(165deg, #0b1929 0%, #163047 55%, #1f4560 100%);
    color: #e0eafc;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stFileUploader label,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p { color: #d8ebff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.14); }

/* ---- Hero header ---- */
.hero-banner {
    background: linear-gradient(135deg, #0f2027 0%, #1b3a5c 55%, #274f73 100%);
    border-radius: 16px;
    padding: 24px 28px;
    color: #f8fafc;
    box-shadow: 0 10px 26px rgba(15, 32, 39, 0.16);
    margin-bottom: 1rem;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    flex-wrap: wrap;
}
.hero-eyebrow {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #5eead4;
    margin-bottom: 6px;
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 6px 0;
    color: #ffffff;
}
.hero-sub {
    font-size: 0.92rem;
    color: #cbd5e1;
    margin: 0;
}
.hero-badges {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.pill {
    display: inline-block;
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    white-space: nowrap;
}
.pill-origin { background: rgba(94, 234, 212, 0.16); color: #5eead4; border: 1px solid rgba(94, 234, 212, 0.4); }
.pill-nogo   { background: rgba(248, 113, 113, 0.18); color: #fecaca; border: 1px solid rgba(248, 113, 113, 0.45); }

/* ---- Provenance strip ---- */
.prov-strip {
    background: linear-gradient(90deg, #eff6ff, #f8fafc);
    border: 1px solid #bfdbfe;
    border-left: 5px solid #2563eb;
    border-radius: 10px;
    padding: 11px 16px;
    margin-bottom: 1.2rem;
    color: #1e3a5f;
    font-size: 0.88rem;
}

/* ---- Metric cards ---- */
[data-testid="metric-container"] {
    background: linear-gradient(180deg, #ffffff 0%, #f5f8ff 100%);
    border: 1px solid #d7e2f8;
    border-top: 3px solid #3b82f6;
    border-radius: 12px;
    padding: 14px 18px;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    font-size: 0.76rem;
    color: #475569;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .04em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.48rem;
    font-weight: 800;
    color: #0f172a;
}

/* ---- Section headers ---- */
h2 {
    border-bottom: 2px solid #3b82f6;
    padding-bottom: 6px;
    margin-top: 1.8rem !important;
    font-weight: 750;
}
h3 { font-weight: 700; }

/* ---- Dataframe & expanders ---- */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid rgba(148, 163, 184, 0.35);
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
}
/* Hide built-in CSV download icon on dataframe toolbar so artifacts remain view-only */
[data-testid="stElementToolbar"] button[aria-label*="Download"] {
    display: none !important;
}
[data-testid="stExpander"] {
    border: 1px solid rgba(148, 163, 184, 0.35) !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
}

/* ---- Threshold pill strip ---- */
.threshold-strip {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 10px 14px;
    color: #334155;
    font-size: 0.84rem;
    margin-top: 0.5rem;
}

/* ---- NIST cards ---- */
.nist-card {
    background: linear-gradient(145deg, #ffffff, #f8fbff);
    border: 1px solid #e2e8f0;
    border-left: 5px solid #3b82f6;
    border-radius: 12px;
    padding: 16px 18px;
    min-height: 126px;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
}
.nist-card h4 { margin: 0 0 8px 0; font-size: 0.98rem; font-weight: 800; }
.nist-card p { margin: 0; color: #475569; font-size: 0.84rem; line-height: 1.5; }

/* ---- Case study journey grid ---- */
.journey-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 12px;
}
.journey-step {
    background: #f8fafc;
    border: 1px solid #dbe4f0;
    border-top: 3px solid #0d9488;
    border-radius: 10px;
    padding: 11px 13px;
}
.journey-step .jnum {
    font-size: 0.72rem;
    font-weight: 800;
    color: #0d9488;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.journey-step b {
    display: block;
    color: #0f172a;
    font-size: 0.88rem;
    margin: 2px 0 4px 0;
}
.journey-step p {
    margin: 0;
    color: #475569;
    font-size: 0.8rem;
    line-height: 1.4;
}

/* ---- Divider ---- */
hr { border: none; border-top: 1px solid #e2e8f0; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛡️ PayTrust AI")
    st.markdown("**AI Governance Command Center**")
    st.markdown("*Case Study 1.1 — Exercises 1–4*")
    st.markdown("---")

    st.markdown("### ⚙️ Experiment Controls")
    mode = st.selectbox(
        "Data source",
        ["Demonstration (existing results)", "Public online ULB dataset", "Upload compatible fraud CSV"],
        help="Choose where to load fraud transaction data from."
    )
    uploaded = st.file_uploader("Upload CSV (Class / Amount / V1…V28)", type=["csv"]) if mode.startswith("Upload") else None

    st.markdown("")
    if st.button("▶ Run Experiment", type="primary", width='stretch'):
        tmp_upload = None
        try:
            if mode.startswith("Demonstration"):
                src = "simulated"; target = ROOT / "results"; local = None
            elif mode.startswith("Public"):
                src = "online"; target = ROOT / "online_results"; local = None
            else:
                if uploaded is None:
                    st.error("Please upload a CSV first."); st.stop()
                tmp_upload = ROOT / "data" / "uploaded_creditcard.csv"; tmp_upload.parent.mkdir(exist_ok=True)
                tmp_upload.write_bytes(uploaded.getvalue())
                src = "online"; target = ROOT / "online_results"; local = str(tmp_upload)
            with st.spinner("Training & evaluating models…"):
                run(source=src, local_csv=local, output_dir=str(target), data_dir=str(ROOT / "data"), fast=True)
                build(str(target), str(target / "governance_dashboard.html"))
            st.success("✅ Experiment completed!")
        except Exception as exc:
            st.error(f"❌ Failed: {exc}")
        finally:
            if tmp_upload is not None and tmp_upload.exists():
                tmp_upload.unlink(missing_ok=True)

    st.markdown("---")
    st.markdown("### 📂 Results to Display")
    options = ["Simulated lab demonstration"]
    if (ROOT / "online_results" / "model_comparison.csv").exists():
        options.append("Online dataset experiment")
    chosen = st.radio("Results", options, label_visibility="collapsed")

    st.markdown("---")
    st.markdown(
        "<small>⚠️ Research / classroom only. No live deployment. "
        "Reviewers & costs are simulated. View-only governance workspace.</small>",
        unsafe_allow_html=True
    )

# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
root = ROOT / ("online_results" if chosen == "Online dataset experiment" else "results")
if not (root / "model_comparison.csv").exists():
    st.info("ℹ️ No results found. Run a demonstration from the sidebar first.")
    st.stop()

m          = pd.read_csv(root / "model_comparison.csv", keep_default_na=False)
summary    = json.loads((root / "experiment_summary.json").read_text(encoding="utf-8"))
data_card  = json.loads((root / "data_form.json").read_text(encoding="utf-8"))
model_card = json.loads((root / "model_form.json").read_text(encoding="utf-8"))
gates      = pd.read_csv(root / "governance_gates.csv")
risks      = pd.read_csv(root / "risk_register.csv")
audit_path = root / "experiment_audit_log.csv"
audit_log  = pd.read_csv(audit_path) if audit_path.exists() else pd.DataFrame()
pillar_path = root / "five_pillar_assessment.json"
five_pillars = json.loads(pillar_path.read_text(encoding="utf-8")) if pillar_path.exists() else None
artifact_check = verify_artifact_integrity(
    root / "selected_model.joblib",
    five_pillars["security"]["artifact_integrity"].get("sha256") if five_pillars else None,
)

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
origin_badge = "PUBLIC ONLINE DATA" if summary.get("dataset_origin") == "online" else "LAB-SIMULATED DATA"
policy_ver = model_card.get("policy_version", summary.get("policy", {}).get("version", "FRAUD-GOV-EXT-v1.0"))

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <div class="hero-eyebrow">PayTrust AI · Risk Engineering &amp; Governance</div>
            <h1 class="hero-title">🛡️ Governance &amp; Fraud Risk Dashboard</h1>
            <p class="hero-sub">
                Case Study 1.1 (Exercises 1–4) — Hypothetical Pakistani university admission-fee payment gateway
            </p>
        </div>
        <div class="hero-badges">
            <span class="pill pill-origin">{origin_badge}</span>
            <span class="pill pill-nogo">🔴 RELEASE: NO-GO</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Dataset overview banner ───────────────────────────────────────────────────
st.markdown(
    f"<div class='prov-strip'>"
    f"📦 <strong>Data provenance:</strong> {summary['provenance']} &nbsp;|&nbsp; "
    f"✂️ <strong>Split:</strong> {summary['split']} &nbsp;|&nbsp; "
    f"📜 <strong>Policy:</strong> {policy_ver}"
    f"</div>",
    unsafe_allow_html=True
)

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("🧾 Holdout Transactions", f"{summary['test']:,}")
k2.metric("🚨 Fraud Labels",         f"{summary['fraud_test_count']:,}")
k3.metric("📊 Fraud Prevalence",     f"{summary['fraud_test_prevalence']:.2%}")
k4.metric("🔴 Release Decision",     "NO-GO")

# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 🔬 Model & Decision-Process Comparison")

models_list = m.model.unique().tolist()
imb_list = m.imbalance.unique().tolist()
default_model_idx = models_list.index(model_card["candidate_model"]) if model_card["candidate_model"] in models_list else 0
default_imb_idx = imb_list.index(model_card["class_imbalance_method"]) if model_card["class_imbalance_method"] in imb_list else 0

sel1, sel2, sel3 = st.columns([2, 2, 1.2])
model = sel1.selectbox("🤖 Model", models_list, index=default_model_idx)
imb   = sel2.selectbox("⚖️ Imbalance Treatment", imb_list, index=default_imb_idx)
phase = sel3.radio("🔄 Decision Phase", ["Ungoverned", "Governed"], index=1, horizontal=True)

pair_df = m[(m.model == model) & (m.imbalance == imb)]
row     = pair_df[pair_df.phase == phase].iloc[0]
base    = pair_df[pair_df.phase == "Ungoverned"].iloc[0]

def _delta(cur, ref, fmt, is_governed):
    if not is_governed:
        return None
    diff = float(cur) - float(ref)
    sign = "+" if diff >= 0 else ""
    return f"{sign}{format(diff, fmt)} vs Ungoverned"

is_gov = (phase == "Governed")

# ── Per-metric KPIs (2 balanced rows of 3) ────────────────────────────────────
r1c1, r1c2, r1c3 = st.columns(3)
r1c1.metric(
    "🎯 Precision",
    f"{float(row.precision):.1%}",
    delta=_delta(row.precision, base.precision, ".1%", is_gov)
)
r1c2.metric(
    "📡 Recall",
    f"{float(row.recall):.1%}",
    delta=_delta(row.recall, base.recall, ".1%", is_gov)
)
r1c3.metric(
    "📈 F1 Score",
    f"{float(row.f1):.3f}",
    delta=_delta(row.f1, base.f1, ".3f", is_gov)
)

r2c1, r2c2, r2c3 = st.columns(3)
r2c1.metric(
    "🚫 False Block Rate (FPR)",
    f"{float(row.false_positive_rate):.2%}",
    delta=_delta(row.false_positive_rate, base.false_positive_rate, ".2%", is_gov),
    delta_color="inverse"
)
r2c2.metric(
    "👁️ Review Queue Volume",
    f"{float(row.review_rate):.2%}",
    delta=f"{int(row.review_count):,} txns queued" if is_gov else "0 txns (no review)"
)
cost_diff = float(row.total_cost_pkr) - float(base.total_cost_pkr)
r2c3.metric(
    "💰 Scenario Cost (PKR)",
    f"{float(row.total_cost_pkr):,.0f}",
    delta=f"{cost_diff:+,.0f} PKR vs Ungoverned" if is_gov else None,
    delta_color="inverse"
)

st.markdown(
    f"<div class='threshold-strip'>"
    f"<strong>PR-AUC:</strong> {float(row.pr_auc):.3f} &nbsp;·&nbsp; "
    f"<strong>Validation thresholds:</strong> Review ≥ <code>{float(row.validation_threshold_review):.3f}</code> &nbsp;|&nbsp; "
    f"Auto-block ≥ <code>{float(row.validation_threshold_auto_block):.3f}</code> &nbsp;·&nbsp; "
    f"<em>Numerical limits &amp; PKR costs are internal teaching assumptions.</em>"
    f"</div>",
    unsafe_allow_html=True
)

st.markdown("")

# ── Charts row 1: Before/After + Confusion Matrix ─────────────────────────────
left, right = st.columns([1.15, 1])

with left:
    cmp = pair_df.melt(
        id_vars=["phase"],
        value_vars=["precision", "recall", "f1", "false_positive_rate"],
        var_name="Metric", value_name="Value"
    )
    cmp["Metric"] = cmp["Metric"].map({
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1 Score",
        "false_positive_rate": "False Block Rate"
    })
    cmp["Value"] = cmp["Value"].astype(float)
    fig_bar = px.bar(
        cmp, x="Metric", y="Value", color="phase", barmode="group",
        title="Before vs After Governance — Same Model",
        text=cmp["Value"].map(lambda v: f"{v:.1%}"),
        color_discrete_map={"Ungoverned": "#f59e0b", "Governed": "#0d9488"},
        template="plotly_white"
    )
    fig_bar.update_traces(textposition="outside", cliponaxis=False)
    fig_bar.update_layout(
        title=dict(text="Before vs After Governance", x=0, y=0.97, yanchor="top", font=dict(size=14)),
        legend_title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        yaxis=dict(tickformat=".0%", range=[0, 1.15], title=""),
        xaxis=dict(title=""),
        margin=dict(t=85, b=15, l=10, r=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

with right:
    mat = [[int(row.TN), int(row.FP)], [int(row.FN), int(row.TP)]]
    fig_cm = go.Figure(go.Heatmap(
        z=mat,
        x=["Allow", "Block"],
        y=["Legitimate", "Fraud"],
        text=[[f"{mat[0][0]:,}<br>(TN)", f"{mat[0][1]:,}<br>(FP)"],
              [f"{mat[1][0]:,}<br>(FN)", f"{mat[1][1]:,}<br>(TP)"]],
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=14),
        showscale=False,
        colorscale=[[0, "#e0f2fe"], [1, "#1d4ed8"]],
        hovertemplate="Actual: %{y}<br>Decision: %{x}<br>Count: %{z:,}<extra></extra>"
    ))
    fig_cm.update_yaxes(autorange="reversed")
    fig_cm.update_layout(
        title=dict(text=f"Confusion Matrix ({phase})", x=0, y=0.97, yanchor="top", font=dict(size=14)),
        margin=dict(t=65, b=15, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

# ── Charts row 2: All 12 Candidates Comparison ────────────────────────────────
all_df = m.copy()
all_df["candidate"] = (
    all_df["model"]
    .str.replace("Logistic Regression", "LogReg", regex=False)
    .str.replace("Random Forest", "RF", regex=False)
    .str.replace("Hist Gradient Boosting", "HGB", regex=False)
    + " · "
    + all_df["imbalance"].str.replace("Random Undersampling", "Under", regex=False)
)
all_df["f1"] = all_df["f1"].astype(float)
all_df["total_cost_pkr"] = all_df["total_cost_pkr"].astype(float)

cand_left, cand_right = st.columns(2)
with cand_left:
    fig_all_f1 = px.bar(
        all_df, x="candidate", y="f1", color="phase", barmode="group",
        color_discrete_map={"Ungoverned": "#f59e0b", "Governed": "#0d9488"},
        template="plotly_white"
    )
    fig_all_f1.update_layout(
        title=dict(text="All Candidates · Held-Out F1", x=0, y=0.97, yanchor="top", font=dict(size=14)),
        legend_title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="", tickangle=-35),
        yaxis=dict(title="F1 Score", range=[0, 1.05]),
        margin=dict(t=85, b=80, l=10, r=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_all_f1, use_container_width=True, config={"displayModeBar": False})

with cand_right:
    fig_all_cost = px.bar(
        all_df, x="candidate", y="total_cost_pkr", color="phase", barmode="group",
        color_discrete_map={"Ungoverned": "#f59e0b", "Governed": "#0d9488"},
        template="plotly_white"
    )
    fig_all_cost.update_layout(
        title=dict(text="All Candidates · Cost (PKR)", x=0, y=0.97, yanchor="top", font=dict(size=14)),
        legend_title_text="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="", tickangle=-35),
        yaxis=dict(title="Cost (PKR)"),
        margin=dict(t=85, b=80, l=10, r=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_all_cost, use_container_width=True, config={"displayModeBar": False})

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# FULL RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 📋 All Models × Imbalance Techniques")
display_cols = ["model", "imbalance", "phase", "precision", "recall", "f1",
                "pr_auc", "false_positive_rate", "review_rate", "total_cost_pkr"]
formatted = m[display_cols].copy()
formatted["precision"]           = formatted["precision"].apply(lambda x: f"{float(x):.1%}")
formatted["recall"]              = formatted["recall"].apply(lambda x: f"{float(x):.1%}")
formatted["f1"]                  = formatted["f1"].apply(lambda x: f"{float(x):.3f}")
formatted["pr_auc"]              = formatted["pr_auc"].apply(lambda x: f"{float(x):.3f}")
formatted["false_positive_rate"] = formatted["false_positive_rate"].apply(lambda x: f"{float(x):.2%}")
formatted["review_rate"]         = formatted["review_rate"].apply(lambda x: f"{float(x):.2%}")
formatted["total_cost_pkr"]      = formatted["total_cost_pkr"].apply(lambda x: f"{float(x):,.0f}")
formatted.columns = [
    "Model", "Imbalance", "Phase", "Precision", "Recall",
    "F1", "PR-AUC", "FPR", "Review Rate", "Cost (PKR)"
]
st.dataframe(formatted, width='stretch', hide_index=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# NIST AI RMF
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 🏛️ NIST AI RMF · Govern → Map → Measure → Manage")
nist_cols = st.columns(4)
nist_items = [
    ("🔐 01 · GOVERN", "#1d4ed8", "Owners, policy v1, audit evidence and human sign-off requirements"),
    ("🗺️ 02 · MAP",     "#059669", "Data form: provenance, quality, permitted use, harmed students"),
    ("📏 03 · MEASURE", "#d97706", "Model form: holdout scores, recall, false blocks and fairness evidence"),
    ("🛠️ 04 · MANAGE",  "#7c3aed", "Simulated review process, appeals plan, drift and stop conditions"),
]
for col, (heading, color, body) in zip(nist_cols, nist_items):
    with col:
        st.markdown(
            f"<div class='nist-card' style='border-left-color:{color};'>"
            f"<h4 style='color:{color};'>{heading}</h4>"
            f"<p>{body}</p></div>",
            unsafe_allow_html=True
        )

st.markdown("")
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# RELEASE GATES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 🚦 Release Gates")
passed_count = int(gates["passed"].sum())
total_gates  = len(gates)
st.progress(passed_count / max(total_gates, 1), text=f"Gate Readiness: {passed_count} of {total_gates} release gates satisfied")

gates_view = gates.copy()
gates_view["passed"] = gates_view["passed"].map(lambda v: "✅ PASS" if bool(v) else "🔴 FAIL / OPEN")
gates_view.columns = ["Release Requirement", "Status", "Evidence / Blocker"]
st.dataframe(gates_view, width='stretch', hide_index=True)

st.error(
    "🔴 **Fraud detection:** NO-GO for full live launch. &nbsp;|&nbsp; "
    "🔴 **University admission fees:** NO-GO for automated fee blocking. &nbsp;|&nbsp; "
    "🔴 **Loan approvals:** Separate NO-GO — pending disparity investigation (70% vs 45%).",
    icon="🚨"
)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED 5-PILLAR GOVERNANCE SCORECARD & DEEP-DIVE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 🛡️ Unified 5-Pillar AI Risk Governance")
if five_pillars is None:
    st.info(
        "Extended 5-pillar diagnostics (`five_pillar_assessment.json`) have not been generated for this results folder yet. "
        "Click **▶ Run Experiment** in the sidebar to compute security, drift, SLA, explainability, and compliance checks."
    )
else:
    sc_df = pd.DataFrame(five_pillars["five_pillar_scorecard"])
    sc_df.columns = ["Risk Pillar", "Status", "Evidence & Key Metrics", "Linked Risks", "Blocks Go-Live"]
    sc_df["Blocks Go-Live"] = sc_df["Blocks Go-Live"].map(lambda b: "🔴 YES" if bool(b) else "✅ NO")
    st.dataframe(sc_df, width='stretch', hide_index=True)

    tab_sec, tab_inf, tab_eth, tab_reg = st.tabs([
        "🔐 Security & Adversarial",
        "📡 Infrastructure, Drift & Kill-Switch",
        "⚖️ Explainability & Loan Fairness",
        "📜 Regulatory & Sign-Offs",
    ])

    with tab_sec:
        sec = five_pillars["security"]
        adv = sec["adversarial_evasion"]
        pii = sec["pii_scan"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("🧹 PII Column Scan", pii["status"], delta=f"{pii['checked_column_count']} cols checked")
        s2.metric("🔑 Model SHA-256", "VERIFIED" if artifact_check["verified"] else "MISMATCH")
        s3.metric(
            "🛡️ Adversarial Recall",
            f"{adv.get('adversarial_flag_recall', 0.0):.1%}" if adv.get("evaluated") else "N/A",
            delta=f"-{adv.get('recall_drop_pp', 0.0):.1f} pp vs clean" if adv.get("evaluated") else None,
            delta_color="inverse",
        )
        s4.metric("🔒 Security Sign-Off", sec["security_signoff_status"])

        if adv.get("evaluated"):
            adv_chart_df = pd.DataFrame([
                {"Condition": "Clean Frauds", "Metric": "Auto-Block Recall", "Value": adv["clean_auto_block_recall"]},
                {"Condition": "Adversarial Frauds", "Metric": "Auto-Block Recall", "Value": adv["adversarial_auto_block_recall"]},
                {"Condition": "Clean Frauds", "Metric": "Flagged Recall (Block + Review)", "Value": adv["clean_flag_recall"]},
                {"Condition": "Adversarial Frauds", "Metric": "Flagged Recall (Block + Review)", "Value": adv["adversarial_flag_recall"]},
            ])
            fig_adv = px.bar(
                adv_chart_df, x="Metric", y="Value", color="Condition", barmode="group",
                text=adv_chart_df["Value"].map(lambda v: f"{v:.1%}"),
                color_discrete_map={"Clean Frauds": "#0d9488", "Adversarial Frauds": "#ef4444"},
                template="plotly_white",
            )
            fig_adv.update_traces(textposition="outside", cliponaxis=False)
            fig_adv.update_layout(
                title=dict(text="Adversarial Evasion Stress Test", x=0, font=dict(size=14)),
                yaxis=dict(tickformat=".0%", range=[0, 1.15], title=""),
                xaxis=dict(title=""),
                legend_title_text="",
                margin=dict(t=55, b=15, l=10, r=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_adv, use_container_width=True, config={"displayModeBar": False})
            st.caption(f"Evasion scenario: {adv['scenario']} · Evasion rate among caught frauds: {adv['evasion_rate_among_caught']:.1%}")
        st.caption(f"Artifact digest (`{artifact_check.get('file', 'selected_model.joblib')}`): `{artifact_check.get('sha256')}`")

    with tab_inf:
        inf = five_pillars["infrastructure"]
        drift = inf["drift_monitor"]
        sla = inf["review_sla_simulation"]
        ks = inf["kill_switch"]

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("📉 Drift Status", drift["overall_status"])
        i2.metric("📊 Score PSI (Valid→Test)", f"{drift['score_psi']:.4f}")
        i3.metric("⏱️ Peak SLA Est. (3× Surge)", f"{sla['estimated_peak_clear_hours']:.2f} h")
        i4.metric("🛑 Authorized Mode", ks["current_authorized_mode"])

        inf_left, inf_right = st.columns(2)
        with inf_left:
            drift_df = pd.DataFrame(drift["top_drifted_features"])
            if not drift_df.empty:
                fig_psi = px.bar(
                    drift_df.sort_values("psi", ascending=True),
                    x="psi", y="feature", orientation="h", color="status",
                    color_discrete_map={"STABLE": "#0d9488", "MODERATE_DRIFT": "#f59e0b", "SIGNIFICANT_DRIFT": "#ef4444"},
                    template="plotly_white",
                )
                fig_psi.add_vline(x=0.10, line_dash="dash", line_color="#f59e0b")
                fig_psi.add_vline(x=0.25, line_dash="dash", line_color="#ef4444")
                fig_psi.update_layout(
                    title=dict(text="Top Feature Drift (Train vs Test PSI)", x=0, font=dict(size=14)),
                    xaxis=dict(title="PSI (<0.10 Stable · >=0.25 Significant)"),
                    yaxis=dict(title=""),
                    legend_title_text="",
                    margin=dict(t=55, b=15, l=10, r=10),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_psi, use_container_width=True, config={"displayModeBar": False})
        with inf_right:
            st.markdown("#### 🛑 Kill-Switch & Operational Triggers")
            ks_df = pd.DataFrame(ks["triggers"])
            ks_df["tripped"] = ks_df["tripped"].map(lambda t: "🔴 TRIPPED" if bool(t) else "🟢 CLEAR")
            ks_df.columns = ["Stop Condition", "Observed", "State"]
            st.dataframe(ks_df, width='stretch', hide_index=True)
            st.info(f"**Action:** {ks['recommended_action']}")
            st.caption(sla["operational_verification"])

    with tab_eth:
        eth = five_pillars["ethical_and_explainability"]
        exp = eth["explainability"]
        loan = eth["loan_fairness_diagnostic"]

        eth_left, eth_right = st.columns(2)
        with eth_left:
            st.markdown("#### 🔍 Feature Explainability")
            if exp["reason_codes_allowed"]:
                st.success(exp["explanation_policy"])
            else:
                st.warning(exp["explanation_policy"], icon="⚠️")
            imp_df = pd.DataFrame(exp["top_features"])
            if not imp_df.empty:
                fig_imp = px.bar(
                    imp_df.sort_values("importance_mean", ascending=True),
                    x="importance_mean", y="feature", orientation="h",
                    hover_data=["reason_label"],
                    template="plotly_white",
                )
                fig_imp.update_traces(marker_color="#2563eb")
                fig_imp.update_layout(
                    title=dict(text=exp["method"], x=0, font=dict(size=13)),
                    xaxis=dict(title="Mean PR-AUC Drop"),
                    yaxis=dict(title=""),
                    margin=dict(t=45, b=15, l=10, r=10),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})

        with eth_right:
            st.markdown("#### 🏦 Separate Loan Disparity Diagnostic (R6)")
            l1, l2, l3 = st.columns(3)
            l1.metric("Group A Approval", f"{loan['group_a_approval_rate']:.0%}")
            l2.metric("Group B Approval", f"{loan['group_b_approval_rate']:.0%}")
            l3.metric("Disparate Impact", f"{loan['disparate_impact_ratio']:.3f}", delta="Limit >= 0.80", delta_color="inverse")
            loan_df = pd.DataFrame([
                {"Group": "Group A", "Approval Rate": loan["group_a_approval_rate"]},
                {"Group": "Group B", "Approval Rate": loan["group_b_approval_rate"]},
            ])
            fig_loan = px.bar(
                loan_df, x="Group", y="Approval Rate", color="Group",
                text=loan_df["Approval Rate"].map(lambda v: f"{v:.0%}"),
                color_discrete_map={"Group A": "#0d9488", "Group B": "#ef4444"},
                template="plotly_white",
            )
            fig_loan.update_traces(textposition="outside", cliponaxis=False)
            fig_loan.update_layout(
                title=dict(text=f"Loan Approval Gap: {loan['approval_gap_pp']:.0f} pp (Limit <= 10 pp)", x=0, font=dict(size=13)),
                yaxis=dict(tickformat=".0%", range=[0, 1.0], title=""),
                xaxis=dict(title=""),
                showlegend=False,
                margin=dict(t=45, b=15, l=10, r=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_loan, use_container_width=True, config={"displayModeBar": False})
            st.error(loan["decision"])

    with tab_reg:
        reg = five_pillars["regulatory_and_compliance"]
        comp = reg["compliance_profile"]
        comp_df = pd.DataFrame([{"Control / Field": k.replace("_", " ").title(), "Status / Value": str(v)} for k, v in comp.items()])
        reg_left, reg_right = st.columns([1, 1.35])
        with reg_left:
            st.markdown("#### 📜 Regulatory & Compliance Profile")
            st.dataframe(comp_df, width='stretch', hide_index=True)
        with reg_right:
            st.markdown("#### ✍️ Required Organizational Sign-Offs")
            sign_df = pd.DataFrame(reg["signoff_checklist"])
            sign_df["status"] = sign_df["status"].map(lambda s: f"🟡 {s}")
            sign_df.columns = ["Role", "Pillar", "Status", "Required Evidence"]
            st.dataframe(sign_df, width='stretch', hide_index=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# CASE STUDY + OPEN RISKS
# ══════════════════════════════════════════════════════════════════════════════
cs_col, risk_col = st.columns([1.05, 1.45])

with cs_col:
    st.markdown("## 🎓 University Admission-Fee Case Study")
    st.markdown(
        """
        <div class="journey-grid">
            <div class="journey-step">
                <div class="jnum">Step A</div>
                <b>Student Initiates Fee</b>
                <p>Tuition or admission-fee payment submitted at gateway.</p>
            </div>
            <div class="journey-step">
                <div class="jnum">Step B</div>
                <b>PayTrust Risk Score</b>
                <p>Transaction evaluated against approved model &amp; policy thresholds.</p>
            </div>
            <div class="journey-step">
                <div class="jnum">Step C</div>
                <b>Allow / Review / Block</b>
                <p>Uncertain payments route to staffed review instead of instant loss.</p>
            </div>
            <div class="journey-step">
                <div class="jnum">Step D</div>
                <b>Receipt &amp; Redress</b>
                <p>Appeals path, deadline protection, audit log &amp; escalation.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.warning(
        "European anonymized card payments cannot validate this Pakistani university admission-fee process.",
        icon="⚠️"
    )

with risk_col:
    st.markdown("## ⚠️ Open Risks")
    risks_view = risks.copy()
    risks_view["severity"] = risks_view["severity"].map(lambda s: f"🔴 {s}")
    risks_view["status"]   = risks_view["status"].map(lambda s: f"🟡 {s}")
    risks_view.columns = ["ID", "Potential Harm", "Severity", "Owner", "Required Mitigation", "Status"]
    st.dataframe(risks_view, width='stretch', hide_index=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# GOVERNANCE FORMS (VIEW ONLY)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 📄 Governance Forms")
st.caption("View-only inspection of the Data Form and Model Form.")
form_col1, form_col2 = st.columns(2)

with form_col1:
    with st.expander("📦 Data Form", expanded=False):
        st.json(data_card)

with form_col2:
    with st.expander("🤖 Model Form", expanded=False):
        st.json(model_card)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT ARTIFACTS (VIEW ONLY — NO DOWNLOADS)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 📂 Experiment Artifacts (View Only)")
st.caption("Click any artifact below to inspect its contents directly in the dashboard.")

with st.expander(f"📊 Model Comparison ({len(m)} rows)", expanded=False):
    st.dataframe(m, width='stretch', hide_index=True)

with st.expander(f"🚦 Governance Gates ({len(gates)} gates)", expanded=False):
    st.dataframe(gates_view, width='stretch', hide_index=True)

with st.expander(f"⚠️ Risk Register ({len(risks)} risks)", expanded=False):
    st.dataframe(risks_view, width='stretch', hide_index=True)

with st.expander(f"📋 Experiment Audit Log ({len(audit_log)} entries)", expanded=False):
    if not audit_log.empty:
        st.dataframe(audit_log, width='stretch', hide_index=True)
    else:
        st.info("No audit log file found in this results directory.")

with st.expander("🧾 Experiment Summary", expanded=False):
    st.json(summary)

if five_pillars is not None:
    with st.expander("🛡️ Five-Pillar Risk Assessment (JSON)", expanded=False):
        st.json(five_pillars)

st.markdown("---")
st.caption(
    "📚 Public source: ULB credit card fraud dataset via Hugging Face mirror / OpenML 1597. "
    "Governance reference: NIST AI RMF 1.0. "
    "All reviewers, appeal outcomes and costs are scenario/teaching assumptions only."
)
