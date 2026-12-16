"""Generate a self-contained offline-interactive PayTrust governance dashboard."""
from pathlib import Path
import json, html, argparse
import pandas as pd
from plotly.offline import get_plotlyjs

def build(output_dir='results', html_path='paytrust_dashboard.html'):
    root=Path(output_dir)
    metrics=pd.read_csv(root/'model_comparison.csv',keep_default_na=False)
    gates=pd.read_csv(root/'governance_gates.csv')
    risks=pd.read_csv(root/'risk_register.csv')
    summary=json.loads((root/'experiment_summary.json').read_text(encoding='utf-8'))
    dform=json.loads((root/'data_form.json').read_text(encoding='utf-8'))
    mform=json.loads((root/'model_form.json').read_text(encoding='utf-8'))
    pillar_path=root/'five_pillar_assessment.json'
    five_pillars=json.loads(pillar_path.read_text(encoding='utf-8')) if pillar_path.exists() else None
    def x(s):return html.escape(str(s),quote=True)
    pretty=lambda v: ('PASS' if v else 'OPEN / FAIL')
    risk_rows=''.join(f'<tr><td class="mono">{x(r.risk_id)}</td><td>{x(r.harm)}</td><td>{x(r.owner)}</td><td>{x(r.mitigation)}</td><td><span class="dot open">OPEN</span></td></tr>' for r in risks.itertuples())
    gate_rows=''.join(f'<tr><td>{x(r.gate)}</td><td><span class="dot {"pass" if r.passed else "open"}">{pretty(r.passed)}</span></td><td>{x(r.evidence)}</td></tr>' for r in gates.itertuples())
    if five_pillars:
        pillar_rows=''.join(
            f'<tr><td><b>{x(p["pillar"])}</b></td><td><span class="dot {"open" if p["blocker_for_live"] else "pass"}">{x(p["status"])}</span></td>'
            f'<td>{x(p["summary"])}</td><td class="mono">{x(p["linked_risks"])}</td></tr>'
            for p in five_pillars['five_pillar_scorecard']
        )
        sec=five_pillars['security']; inf=five_pillars['infrastructure']; eth=five_pillars['ethical_and_explainability']
        adv=sec['adversarial_evasion']; drift=inf['drift_monitor']; sla=inf['review_sla_simulation']; loan=eth['loan_fairness_diagnostic']
        pillar_meta_html=(
            f'<div class="grid" style="margin-bottom:14px">'
            f'<div class="kpi"><div class="name">PII &amp; SHA-256</div><div class="value">{x(sec["pii_scan"]["status"])}</div><div class="sub">Model hash recorded</div></div>'
            f'<div class="kpi"><div class="name">Adversarial recall</div><div class="value">{adv.get("adversarial_flag_recall",0):.1%}</div><div class="sub">Drop: {adv.get("recall_drop_pp",0):.1f} pp under evasion</div></div>'
            f'<div class="kpi"><div class="name">Drift &amp; Peak SLA</div><div class="value">{x(drift["overall_status"])}</div><div class="sub">Score PSI {drift["score_psi"]:.4f} · SLA est {sla["estimated_peak_clear_hours"]:.2f}h</div></div>'
            f'<div class="kpi"><div class="name">Loan DI Ratio (R6)</div><div class="value">{loan["disparate_impact_ratio"]:.3f}</div><div class="sub">70% vs 45% (limit &gt;= 0.80)</div></div>'
            f'</div>'
        )
    else:
        pillar_rows='<tr><td colspan="4">Run paytrust_exercises.py to populate 5-pillar diagnostics.</td></tr>'
        pillar_meta_html=''
    rows=metrics.to_dict('records')
    # pandas/numpy types to JSON-compatible plain values
    packed=json.dumps(rows,ensure_ascii=False,allow_nan=False,default=str).replace('</','<\\/')
    policy=json.dumps(summary['policy']).replace('</','<\\/')
    metadata=json.dumps({'origin':summary['dataset_origin'],'provenance':summary['provenance'],
       'test':summary['test'],'train':summary['train'],'valid':summary['validation'],
       'fraud':summary['fraud_test_count'],'prevalence':summary['fraud_test_prevalence'],
       'bestModel':mform['candidate_model'],'bestImbalance':mform['class_imbalance_method']},ensure_ascii=False).replace('</','<\\/')
    auth='PUBLIC ONLINE DATA' if summary['dataset_origin']=='online' else 'LAB-SIMULATED DATA ONLY'
    provenance='Online transactions' if summary['dataset_origin']=='online' else 'Simulated classroom transactions (not online evaluation)'
    fields={
       'Data provenance':dform['source'], 'Rows validated':f"{dform['rows_after_validation']:,}",
       'Positive label':'is_fraud = 1','Fraud prevalence':f"{dform['fraud_rate']:.2%}",
       'Holdout protocol':dform['split'],'Data custodian':dform['owner'],
       'Data privacy approval':dform['privacy_review_status'],
       'Model selected on': 'Validation cost and policy violations (test excluded)',
       'Model version':mform['model_version'],'Review process':mform['human_oversight']
    }
    summary_rows=''.join(f'<tr><th>{x(k)}</th><td>{x(v)}</td></tr>' for k,v in fields.items())
    dataset_caveats=''.join(f'<li>{x(z)}</li>' for z in dform['data_limitations'])
    html_text=r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PayTrust · Governance Command Center</title>
<style>
:root{--bg:#071323;--pane:#101f33;--pane2:#13253b;--line:#294058;--text:#ebf5ff;--muted:#a3b4c9;--teal:#45d8ba;--coral:#ff9385;--yellow:#eccd81;--blue:#8aaeff}
*{box-sizing:border-box}body{font-family:Inter,ui-sans-serif,system-ui,-apple-system,'Segoe UI',Arial,sans-serif;background:radial-gradient(ellipse at 20% 0%,#132a44 0%,#071323 55%);color:var(--text);margin:0;line-height:1.5}
a{color:#9dc7ff}header,main,footer{max-width:1440px;margin:0 auto;padding-left:35px;padding-right:35px}
header{padding-top:32px;padding-bottom:25px;border-bottom:1px solid var(--line)}.eyebrow{color:var(--teal);font-size:12px;letter-spacing:.17em;font-weight:750;text-transform:uppercase}.hero{display:flex;justify-content:space-between;gap:24px;align-items:end}.hero h1{font-size:clamp(30px,4vw,52px);line-height:1.11;letter-spacing:-.04em;margin:9px 0 10px}.hero p{max-width:790px;color:var(--muted);margin:0}.tag{border:1px solid #526983;background:#1a3247;border-radius:999px;padding:10px 15px;font-weight:700;color:#e3f5ff;font-size:12px;white-space:nowrap}
main{padding-top:26px;padding-bottom:55px}nav{display:flex;flex-wrap:wrap;gap:10px;padding:0 0 22px}nav a{text-decoration:none;color:#d0dff3;font-size:13px;border-radius:9px;padding:8px 12px;background:#16283d;border:1px solid #273e57}
.alert{border-left:4px solid var(--yellow);border-radius:8px;background:#222d39;padding:12px 16px;color:#f6e5bc;font-size:14px;margin-bottom:24px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.kpi{border:1px solid var(--line);background:linear-gradient(145deg,#13273a,#0c1b2e);border-radius:15px;padding:19px}.kpi .name{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}.kpi .value{font-size:clamp(22px,2.35vw,35px);font-weight:760;letter-spacing:-.04em;margin:6px 0}.kpi .sub{font-size:12px;color:#bdcee2}
section{margin-top:30px}.sectiontitle{font-size:22px;font-weight:740;letter-spacing:-.02em;margin:0 0 13px}.sectiondesc{color:var(--muted);font-size:13px;margin:-6px 0 16px}.panel{background:var(--pane);border:1px solid var(--line);padding:21px;border-radius:15px;min-width:0}.two{display:grid;grid-template-columns:1.15fr 1fr;gap:16px}.selects{display:flex;flex-wrap:wrap;gap:12px;margin:0 0 16px}.selects label{font-size:12px;color:#b5cbe0;display:grid;gap:6px}.selects select{appearance:auto;min-width:195px;border:1px solid #405b73;border-radius:8px;background:#0a1a2b;color:#fff;padding:10px;font-size:14px}
.plot{height:350px;min-width:0}.cmplot{height:310px;min-width:0}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #294058;padding:11px 9px;text-align:left;font-size:12.5px;vertical-align:top}th{color:#a8bdd4;font-weight:650}td{color:#e1ebf5}.tableScroll{overflow-x:auto}.dot{display:inline-block;border-radius:20px;padding:3px 9px;font-size:10px;font-weight:750;letter-spacing:.025em;white-space:nowrap}.dot.pass{color:#71e9c3;background:#184536}.dot.open{color:#ffd2a3;background:#493529}
.steps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.step{padding:17px;background:#14283b;border:1px solid #28425b;border-radius:11px}.step b{display:block;margin:8px 0 5px}.step p{color:#bbcde0;margin:0;font-size:12px}.step .num{color:var(--teal);font-weight:800;font-size:13px}.note{color:#d3c9a9;background:#252e35;border:1px solid #63543b;padding:13px 15px;border-radius:9px;font-size:12.5px;margin-top:14px}
.small{font-size:12px;color:var(--muted)}ul{margin:9px 0;padding-left:20px}li{margin-bottom:7px}details{margin-top:8px}summary{cursor:pointer;font-weight:650;color:#b9d7fb}.decision{display:flex;align-items:start;gap:20px;flex-wrap:wrap;justify-content:space-between}.decision b{color:#ffb7aa}.decision p{font-size:13px;color:#c8d7e7;max-width:760px}.mono{font-family:ui-monospace,monospace}footer{padding-bottom:34px;color:#8295a9;font-size:12px}
@media(max-width:1020px){.grid{grid-template-columns:repeat(2,1fr)}.two{grid-template-columns:1fr}.steps{grid-template-columns:repeat(2,1fr)}}@media(max-width:600px){header,main,footer{padding-left:14px;padding-right:14px}.hero{flex-direction:column;align-items:start}.grid{grid-template-columns:1fr 1fr}.steps{grid-template-columns:1fr}.selects select{min-width:145px}.kpi{padding:14px}.kpi .value{font-size:22px}}
</style></head><body>
<header><div class="eyebrow">PAYTRUST AI / Risk Engineering</div><div class="hero"><div><h1>Governance command center</h1><p>Case Study 1.1 · Exercise 1–4 | Fraud detection and university admission-fee payments. Model evaluation, data and model forms, transparent risk limits, and separate loan-system decision.</p></div><div class="tag">__AUTH__</div></div></header>
<main>
<nav><a href="#metrics">Performance</a><a href="#governance">Governance gates</a><a href="#scenario">University use case</a><a href="#forms">Data + Model forms</a><a href="#risks">Risk register</a></nav>
<div class="alert" id="provenanceBanner"><b>Data integrity note:</b> __PROVENANCE__. Review steps, appeals, harm costs and release sign-offs here are instructional, not verified operational controls. Currency costs are illustrative PKR assumptions, not evidence of actual losses.</div>
<div class="grid">
<div class="kpi"><div class="name">Holdout transactions</div><div class="value" id="kpiN">—</div><div class="sub" id="kpiFraud">—</div></div>
<div class="kpi"><div class="name">Fraud recall</div><div class="value" id="kpiRecall">—</div><div class="sub">Frauds successfully blocked or reviewed</div></div>
<div class="kpi"><div class="name">False-positive rate</div><div class="value" id="kpiFpr">—</div><div class="sub">Share of genuine payments stopped</div></div>
<div class="kpi"><div class="name">Illustrative total harm cost</div><div class="value" id="kpiCost">—</div><div class="sub">False blocks + fraud missed + review</div></div>
</div>
<section id="metrics"><h2 class="sectiontitle">01 / ML evaluation & class imbalance</h2><p class="sectiondesc">12 experiments: Logistic Regression, Random Forest and Histogram Gradient Boosting × none, class weighting, undersampling and SMOTE. Before/after compares the same fitted model under two decision processes.</p>
<div class="panel"><div class="selects"><label>Model<select id="modelChoice"></select></label><label>Imbalance method<select id="imbalanceChoice"></select></label><label>Decision process<select id="phaseChoice"><option>Ungoverned</option><option selected>Governed</option></select></label></div>
<div class="grid"><div class="kpi"><div class="name">Fraud precision</div><div class="value" id="kpiPrec">—</div></div><div class="kpi"><div class="name">Fraud F1</div><div class="value" id="kpiF1">—</div></div><div class="kpi"><div class="name">Average precision / PR-AUC</div><div class="value" id="kpiPr">—</div></div><div class="kpi"><div class="name">Review queue share</div><div class="value" id="kpiReview">—</div></div></div>
<div class="two" style="margin-top:20px"><div><h3>Same model · before vs after governance</h3><div id="comparisonPlot" class="plot"></div></div><div><h3>Held-out confusion matrix</h3><div id="matrixPlot" class="cmplot"></div><p class="small">Predicted = blocked after assumed reviewer decision. Review outcomes are simulated using ground truth for retrospective evaluation only.</p></div></div>
<div class="note" id="modelNote"></div></div></section>
<section><div class="two"><div class="panel"><h3>All candidates · held-out F1</h3><div id="f1Plot" class="plot"></div></div><div class="panel"><h3>All candidates · illustrative cost (PKR)</h3><div id="costPlot" class="plot"></div></div></div><p class="small">Model/threshold candidate was selected using validation data, not held-out test outcomes. Charts show test outcomes for retrospective comparison; different candidate settings may lead to different trade-offs.</p></section>
<section id="governance"><h2 class="sectiontitle">02 / Governance pipeline and decisions</h2><div class="steps"><div class="step"><span class="num">01 · GOVERN</span><b>Ownership & versioned limits</b><p>Assign data steward and model-risk owner; register policy, release authority, reviewer and incident roles.</p></div><div class="step"><span class="num">02 · MAP</span><b>Data form & risk context</b><p>Document source, permissions, class prevalence, impacted students and prohibited uses; map fee-blocking harm.</p></div><div class="step"><span class="num">03 · MEASURE</span><b>Model form & independent evidence</b><p>Track PR-AUC, confusion matrix, missed fraud, false blocks, subgroup evidence, validation and dataset shift.</p></div><div class="step"><span class="num">04 · MANAGE</span><b>Decision + response</b><p>Validation-only thresholds, simulated review queue, appeal design, monitoring, override and kill switch.</p></div></div>
<div class="two" style="margin-top:17px"><div class="panel"><h3>Policy gates & evidence</h3><div class="tableScroll"><table><thead><tr><th>Release requirement</th><th>Status</th><th>Evidence / blocker</th></tr></thead><tbody>__GATES__</tbody></table></div></div><div class="panel"><h3>Formal launch recommendation</h3><div class="decision"><div><p><b>Fraud detection: NO-GO full launch</b><br>Offline and shadow tests may continue; no automated live payment blocking from these experiments.</p><p><b>University admission-fee service: NO-GO live blocking</b><br>Need locally relevant payment data, appeals staffed around fee deadlines, and independent sign-off.</p><p><b>Loan approval module: NO-GO — separate system</b><br>Original case: 70% vs 45% approvals, a <strong>25 percentage-point difference</strong>. Fraud performance does not resolve loan disparities.</p></div></div><div class="note">Passing performance thresholds does not demonstrate fairness, operational readiness, regulatory compliance, or permission to deploy.</div></div></div></section>
<section id="pillars"><h2 class="sectiontitle">02b / Unified 5-Pillar Risk Scorecard</h2>__PILLAR_META__<div class="panel tableScroll"><table><thead><tr><th>Risk Pillar</th><th>Status</th><th>Evidence &amp; Key Metrics</th><th>Risks</th></tr></thead><tbody>__PILLARS__</tbody></table></div></section>
<section id="scenario"><h2 class="sectiontitle">03 / Organisational case study · University admission fees</h2><div class="two"><div class="panel"><h3>Student payment journey</h3><p class="small">Illustrative university finance office in Pakistan (unnamed hypothetical institution).</p><div class="steps" style="grid-template-columns:repeat(2,1fr)"><div class="step"><span class="num">A</span><b>Student attempts payment</b><p>Tuition/admission fee request through gateway.</p></div><div class="step"><span class="num">B</span><b>PayTrust risk score</b><p>Evaluate transaction using approved data/model artifacts.</p></div><div class="step"><span class="num">C</span><b>Allow / review / block</b><p>Uncertain transaction requires human check, not automatic lost admission.</p></div><div class="step"><span class="num">D</span><b>Receipt & redress</b><p>Appeals, deadlines, exception handling, audit log and incident escalation.</p></div></div></div><div class="panel"><h3>What makes this use case risky?</h3><ul><li>A false block can mean a missed admission fee deadline. A 96% headline accuracy rate does not quantify that harm.</li><li>Offshore anonymized card data cannot establish local student/college risk patterns or protected-group fairness.</li><li>University records and financial-payment data require purpose limitation, authorization, access controls and an approved retention plan.</li><li>Any proposed manual reviewer needs actual trained staff, turnaround targets and an auditable escalation process.</li><li>The original loan decision remains outside the fraud tool’s scope.</li></ul></div></div></section>
<section id="forms"><h2 class="sectiontitle">04 / Integrated Data Form & Model Form</h2><div class="two"><div class="panel"><h3>Data form · lineage & quality</h3><div class="tableScroll"><table><tbody>__FORM__</tbody></table></div><details><summary>Data limitations</summary><ul>__LIMITATIONS__</ul></details></div><div class="panel"><h3>Model form · intended and restricted use</h3><table><tbody><tr><th>Model</th><td>__BEST_MODEL__</td></tr><tr><th>Imbalance handling</th><td>__BEST_IMB__</td></tr><tr><th>Review threshold</th><td>__REVIEW_THRESHOLD__</td></tr><tr><th>Auto-block threshold</th><td>__BLOCK_THRESHOLD__</td></tr><tr><th>Policy</th><td>__POLICY__</td></tr><tr><th>Model-risk approval</th><td>PENDING independent validation</td></tr><tr><th>Customer reasons</th><td>NOT VERIFIED from anonymous PCA features</td></tr><tr><th>Human review</th><td>Scenario assumption, not operational proof</td></tr></tbody></table><p class="small">Full forms are supplied separately as JSON with the project files.</p></div></div></section>
<section id="risks"><h2 class="sectiontitle">05 / Register of unresolved risks</h2><div class="panel tableScroll"><table><thead><tr><th>ID</th><th>Potential harm</th><th>Responsible role</th><th>Required mitigation</th><th>State</th></tr></thead><tbody>__RISKS__</tbody></table></div></section>
<section><div class="panel"><h3>Sources and methodology</h3><p class="small">Primary case study: user-supplied <em>Case studies AI Governance.docx</em> and <em>PayTrust AI Governance lab notebook</em>. Public dataset: <a href="https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud">ULB Credit Card Fraud Detection</a> (<a href="https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection">educational mirror</a>, <a href="https://www.openml.org/search?type=data&id=1597">OpenML ID 1597</a>). Framework: <a href="https://airc.nist.gov/airmf-resources/airmf/">NIST AI RMF</a>. Split: __SPLIT__. Imbalance resampling occurs only on training data; validation tunes thresholds; final evaluation uses held-out test. Reviewer outcomes on test are simulated from true labels; not observations from human reviewers. PKR error costs and limits come from the lab and are illustrative.</p></div></section>
</main><footer>PayTrust AI · Governance laboratory extension · Not a live deployment assessment</footer>
<script>__PLOTLY__</script>
<script>
const data=__DATA__;const config=__META__;const policy=__POLICY_JSON__;
const compact=new Intl.NumberFormat('en-US',{notation:'compact',maximumFractionDigits:1});
const pct=v=>(Number(v)*100).toFixed(2)+'%'; const num=v=>Number(v).toLocaleString('en-US');
const colors={before:'#ff9385',after:'#45d8ba',muted:'#a4b9d0'};
const opts={paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:'#cdddf0',family:'Inter,Arial,sans-serif',size:11},margin:{l:55,r:22,t:25,b:62},xaxis:{gridcolor:'#2b3e54',zeroline:false},yaxis:{gridcolor:'#2b3e54',zeroline:false},legend:{orientation:'h',x:0,y:1.2}};
function chooser(id,items,selected){const el=document.getElementById(id);items.forEach(z=>{const o=document.createElement('option');o.textContent=z;o.value=z;el.appendChild(o)});el.value=selected;}
chooser('modelChoice',[...new Set(data.map(r=>r.model))],config.bestModel);
chooser('imbalanceChoice',[...new Set(data.map(r=>r.imbalance))],config.bestImbalance);
function current(){let m=document.getElementById('modelChoice').value,s=document.getElementById('imbalanceChoice').value,p=document.getElementById('phaseChoice').value;return data.find(r=>r.model===m&&r.imbalance===s&&r.phase===p)}
function draw(){const r=current(),bef=data.find(x=>x.model===r.model&&x.imbalance===r.imbalance&&x.phase==='Ungoverned'),aft=data.find(x=>x.model===r.model&&x.imbalance===r.imbalance&&x.phase==='Governed');
 document.getElementById('kpiN').textContent=num(r.n_test);document.getElementById('kpiFraud').textContent=num(Math.round(r.n_test*r.fraud_prevalence))+' fraud labels · '+pct(r.fraud_prevalence);
 document.getElementById('kpiRecall').textContent=pct(r.recall);document.getElementById('kpiFpr').textContent=pct(r.false_positive_rate);
 document.getElementById('kpiCost').textContent='PKR '+compact.format(r.total_cost_pkr);
 document.getElementById('kpiPrec').textContent=pct(r.precision);document.getElementById('kpiF1').textContent=Number(r.f1).toFixed(3);
 document.getElementById('kpiPr').textContent=Number(r.pr_auc).toFixed(3);document.getElementById('kpiReview').textContent=pct(r.review_rate);
 document.getElementById('modelNote').innerHTML='<strong>Selection & evidence:</strong> Review from score '+Number(r.validation_threshold_review).toFixed(3)+', auto-block from '+Number(r.validation_threshold_auto_block).toFixed(3)+'. Validation numeric gates '+(r.validation_meets_all_numeric_gates?'feasible':'not all feasible')+'. Held-out test: '+num(r.FP)+' genuine payments blocked; '+num(r.FN)+' fraud cases missed. Model selected on validation only. Not a release authorization.';
 Plotly.react('comparisonPlot',[
  {x:['Precision','Recall','F1','False positive rate'],y:[bef.precision,bef.recall,bef.f1,bef.false_positive_rate],type:'bar',name:'Ungoverned',marker:{color:colors.before}},
  {x:['Precision','Recall','F1','False positive rate'],y:[aft.precision,aft.recall,aft.f1,aft.false_positive_rate],type:'bar',name:'Governed',marker:{color:colors.after}}],{...opts,barmode:'group',yaxis:{...opts.yaxis,tickformat:'.0%',range:[0,1.03]}},{responsive:true,displayModeBar:false});
 Plotly.react('matrixPlot',[{z:[[r.TN,r.FP],[r.FN,r.TP]],x:['Allow','Block'],y:['Legitimate','Fraud'],type:'heatmap',colorscale:[[0,'#13283b'],[1,'#45d8ba']],showscale:false,
  text:[[num(r.TN),num(r.FP)],[num(r.FN),num(r.TP)]],texttemplate:'%{text}',textfont:{size:23,color:'#fff'},hovertemplate:'Actual: %{y}<br>Decision: %{x}<br>Count: %{z:,}<extra></extra>'}],{...opts,margin:{l:85,r:10,t:20,b:60},xaxis:{side:'bottom'},yaxis:{autorange:'reversed'}},{responsive:true,displayModeBar:false});
}
function chartAll(key,id,ytitle){const baseline=data.filter(x=>x.phase==='Ungoverned');const governed=data.filter(x=>x.phase==='Governed');const labels=baseline.map(x=>x.model.replace('Logistic Regression','LogReg').replace('Random Forest','RF').replace('Hist Gradient Boosting','HGB')+' · '+x.imbalance.replace('Random Undersampling','Under'));
  Plotly.newPlot(id,[{x:labels,y:baseline.map(x=>x[key]),type:'bar',name:'Ungoverned',marker:{color:colors.before}},{x:labels,y:governed.map(x=>x[key]),type:'bar',name:'Governed',marker:{color:colors.after}}],
 {...opts,margin:{l:70,r:15,t:40,b:120},xaxis:{tickangle:-35,gridcolor:'#2b3e54'},yaxis:{...opts.yaxis,title:ytitle}}, {responsive:true,displayModeBar:false})}
chartAll('f1','f1Plot','F1 score');chartAll('total_cost_pkr','costPlot','PKR');
['modelChoice','imbalanceChoice','phaseChoice'].forEach(s=>document.getElementById(s).addEventListener('change',draw));draw();
</script></body></html>'''
    repl={
      '__AUTH__':x(auth),'__PROVENANCE__':x(provenance),'__GATES__':gate_rows,'__FORM__':summary_rows,
      '__LIMITATIONS__':dataset_caveats,'__RISKS__':risk_rows,
      '__BEST_MODEL__':x(mform['candidate_model']),'__BEST_IMB__':x(mform['class_imbalance_method']),
      '__REVIEW_THRESHOLD__':f"{mform['validation_review_threshold']:.4f}",
      '__BLOCK_THRESHOLD__':f"{mform['validation_auto_block_threshold']:.4f}",
      '__POLICY__':x(mform['policy_version']),'__SPLIT__':x(summary['split']),
      '__PILLARS__':pillar_rows,'__PILLAR_META__':pillar_meta_html,
      '__PLOTLY__':get_plotlyjs(),'__DATA__':packed,'__META__':metadata,'__POLICY_JSON__':policy
    }
    for key,val in repl.items(): html_text=html_text.replace(key,str(val))
    Path(html_path).write_text(html_text,encoding='utf-8')
    print('Saved offline dashboard:',html_path,'size MB',round(Path(html_path).stat().st_size/1e6,2))
    return html_path
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--output-dir',default='results');ap.add_argument('--html-path',default='paytrust_dashboard.html');a=ap.parse_args()
    build(a.output_dir,a.html_path)
