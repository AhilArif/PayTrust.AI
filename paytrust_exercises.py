"""PayTrust AI Exercises 1–4: reproducible experiments + evidence artifacts.
Online source: ULB creditcard dataset (OpenML data_id=1597 or HF copy).
IMPORTANT: Synthetic lab mode is illustrative and must not be called online validation.
"""
from __future__ import annotations
import argparse, hashlib, json, warnings
from pathlib import Path
import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss)
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from governance_extensions import generate_five_pillar_assessment, scan_pii_columns

POLICY = dict(version='FRAUD-GOV-EXT-v1.0', max_fpr=0.01, min_recall=0.70,
              max_review_rate=0.05, max_segment_fpr_gap_pp=0.5,
              cost_false_block_pkr=1500, cost_missed_fraud_pkr=20000,
              review_cost_pkr=150, review_friction_pkr=300,
              review_legit_pass=0.97, review_fraud_catch=0.92)
HF_URL='https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv'
ULB_URL='https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud'
FEATURES_LAB=['amount_pkr','hour','new_device','distance_km','txn_velocity_1h',
              'account_age_days','merchant_risk','failed_pin','segment_flag']


def make_transactions(n, month, rng):
    """Reproduce the scenario generator from the provided original lab notebook."""
    seg_new = rng.random(n) < 0.30
    amount = np.exp(rng.normal(7.6,1.0,n))
    hour = rng.integers(0,24,n)
    new_device = rng.random(n) < np.where(seg_new,0.22,0.05)
    distance = np.exp(rng.normal(np.where(seg_new,3.0,2.0),0.9,n))
    velocity = rng.poisson(np.where(seg_new,1.4,1.0))
    acct_age = np.where(seg_new,rng.integers(5,180,n),rng.integers(90,3000,n))
    merchant_risk = rng.beta(2,8,n)
    failed_pin = rng.poisson(0.1,n)
    night=(hour<=4).astype(int)
    z=(-13.4+1.1*(np.log(amount)-7.6)+3.8*new_device+0.3*np.log1p(distance)
       +1.5*velocity+12.0*merchant_risk+2.4*failed_pin+2.2*night)
    fraud=rng.random(n)<1/(1+np.exp(-z))
    return pd.DataFrame({'month':month,'segment':np.where(seg_new,'New-to-digital','Established'),
         'amount_pkr':amount.round(0),'hour':hour,'new_device':new_device.astype(int),
         'distance_km':distance.round(1),'txn_velocity_1h':velocity,
         'account_age_days':acct_age,'merchant_risk':merchant_risk.round(3),
         'failed_pin':failed_pin,'is_fraud':fraud.astype(int),
         'segment_flag':seg_new.astype(int)})


def get_data(source='online', cache_dir='data', local_csv=None, demo_n=7500):
    cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
    if source=='simulated':
        rng=np.random.default_rng(2026)
        df=pd.concat([make_transactions(demo_n,m,rng) for m in range(1,6)],ignore_index=True)
        return df, 'SIMULATED — original PayTrust lab generator; not an online dataset', 'simulated'
    if local_csv:
        p=Path(local_csv); df=pd.read_csv(p)
        return df, f'USER-SUPPLIED ULB/other CSV: {p.name} (verify provenance)', 'online'
    cache=cache_dir/'creditcard.csv'
    if cache.exists():
        return pd.read_csv(cache),'ULB dataset, cached from online source', 'online'
    failures=[]
    try:
        # HF copy has original Time as well as V1–V28, Amount, Class.
        df=pd.read_csv(HF_URL)
        df.to_csv(cache,index=False)
        return df,f'ULB credit-card fraud (Hugging Face mirror: {HF_URL})','online'
    except Exception as exc:
        failures.append('Hugging Face download: '+str(exc)[:220])
    try:
        bunch=fetch_openml(data_id=1597,as_frame=True,parser='auto')
        df=bunch.frame.copy()
        df.to_csv(cache,index=False)
        return df,'ULB credit-card fraud (OpenML data_id=1597; Time may be absent)','online'
    except Exception as exc:
        failures.append('OpenML download: '+str(exc)[:220])
    raise RuntimeError('Online dataset could not be downloaded. Connect to the internet in Colab, '
           'or place creditcard.csv in data/ and re-run. No online results were created. '\
           +' | '.join(failures))


def prepare(df, origin):
    data=df.copy()
    if origin=='online':
        # Normalize schema while retaining anonymous PCA features.
        lower={str(c).lower():c for c in data.columns}
        if 'class' not in lower: raise ValueError('Online CSV requires binary Class label')
        if 'amount' not in lower: raise ValueError('Online CSV requires Amount feature')
        target=lower['class']
        data[target]=pd.to_numeric(data[target],errors='coerce')
        features=[c for c in data if str(c).lower() in {'amount','time'} or (str(c).lower().startswith('v') and str(c)[1:].isdigit())]
        if len(features)<20: raise ValueError('Expected anonymized PCA variables V1–V28')
        for c in features: data[c]=pd.to_numeric(data[c],errors='coerce')
        data=data.dropna(subset=[target]); data=data[data[target].isin([0,1])]
        data=data.drop_duplicates(subset=features+[target]).copy()  # Prevent exact duplicate leakage across splits
        data['is_fraud']=data[target].astype(int)
        data['amount_context']=pd.to_numeric(data[lower['amount']],errors='coerce')
        time_name=lower.get('time')
        if time_name is not None:
            data=data.sort_values(time_name,kind='mergesort').reset_index(drop=True)
            split_mode='chronological by Time (60/20/20)'
            a,b=int(.60*len(data)),int(.80*len(data))
            train,valid,test=data.iloc[:a],data.iloc[a:b],data.iloc[b:]
        else:
            train,remainder=train_test_split(data,test_size=.4,stratify=data.is_fraud,random_state=2026)
            valid,test=train_test_split(remainder,test_size=.5,stratify=remainder.is_fraud,random_state=2026)
            split_mode='stratified random (60/20/20); OpenML mirror omits original Time'
        slice_key=None
    else:
        features=FEATURES_LAB
        train=data[data.month.isin([1,2,3])]; valid=data[data.month==4]; test=data[data.month==5]
        split_mode='months 1–3 train, month 4 validation, month 5 test (original lab design)'
        slice_key='segment'
    for name,part in [('train',train),('validation',valid),('test',test)]:
        if set(part.is_fraud.unique())!={0,1}:
            raise ValueError(f'{name} must have both positive and negative classes')
    medians=train[features].median(numeric_only=True)
    Xs=[part[features].fillna(medians).fillna(0).to_numpy(dtype=float) for part in (train,valid,test)]
    ys=[part.is_fraud.to_numpy(dtype=int) for part in (train,valid,test)]
    return data,(train,valid,test),Xs,ys,features,slice_key,split_mode


def train_models(X_train,y_train,X_valid,X_test, origin,fast=False):
    models={
      'Logistic Regression':lambda w:make_pipeline(StandardScaler(),LogisticRegression(
                 class_weight='balanced' if w else None,max_iter=400,random_state=2026)),
      'Random Forest':lambda w:RandomForestClassifier(n_estimators=65 if fast else 110,
                 min_samples_leaf=2,max_depth=14,n_jobs=-1,random_state=2026,
                 class_weight='balanced' if w else None),
      'Hist Gradient Boosting':lambda w:HistGradientBoostingClassifier(max_iter=75 if fast else 110,
                 max_leaf_nodes=15,learning_rate=.08,random_state=2026,
                 class_weight='balanced' if w else None)
    }
    for model_name,build in models.items():
        for technique in ['None','Class Weight','Random Undersampling','SMOTE']:
            weights=technique=='Class Weight'
            Xfit,yfit=X_train,y_train
            if technique=='Random Undersampling':
                Xfit,yfit=RandomUnderSampler(random_state=2026).fit_resample(X_train,y_train)
            if technique=='SMOTE':
                Xfit,yfit=SMOTE(random_state=2026,k_neighbors=3).fit_resample(X_train,y_train)
            model=build(weights)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model.fit(Xfit,yfit)
            yield model_name,technique,model,model.predict_proba(X_valid)[:,1],model.predict_proba(X_test)[:,1]


def decision_summary(y,p,t_rev,t_block,expected=False,seed=2026):
    """Two-stage policy; review outcomes are simulated, never verified human reviews."""
    auto=p>=t_block; queue=(p>=t_rev)&(~auto)
    y=np.asarray(y).astype(int)
    if expected:
        # Expected block count with perfect use of ground-truth for retrospective scoring ONLY.
        fp=float(((y==0)&auto).sum()+((y==0)&queue).sum()*(1-POLICY['review_legit_pass']))
        tp=float(((y==1)&auto).sum()+((y==1)&queue).sum()*POLICY['review_fraud_catch'])
        fn=float((y==1).sum()-tp)
        tn=float((y==0).sum()-fp)
        block=auto.astype(int)  # not actually used for expected counts
    else:
        rng=np.random.default_rng(seed)
        reviewer_blocks=((y==1)&(rng.random(len(y))<POLICY['review_fraud_catch']))|(
            (y==0)&(rng.random(len(y))>POLICY['review_legit_pass']))
        block=(auto|(queue&reviewer_blocks)).astype(int)
        tn,fp,fn,tp=confusion_matrix(y,block,labels=[0,1]).ravel()
    capacity=float(queue.mean())
    cost=float(fp*POLICY['cost_false_block_pkr']+fn*POLICY['cost_missed_fraud_pkr']+
          queue.sum()*(POLICY['review_cost_pkr']+POLICY['review_friction_pkr']))
    return dict(TN=float(tn),FP=float(fp),FN=float(fn),TP=float(tp),
         fpr=float(fp/max(fp+tn,1)),recall=float(tp/max(tp+fn,1)),
         review_rate=capacity,total_cost_pkr=cost,auto_block_rate=float(auto.mean()),
         review_count=int(queue.sum()),block=block,queue=queue,auto=auto)


def tune_governance(y,p):
    # Freeze thresholds using validation ONLY. Prioritize gates, then cost.
    q=np.unique(np.quantile(p,np.linspace(0,1,36)))
    candidates=np.unique(np.r_[q,[0.001,.01,.02,.05,.1,.2,.35,.5,.7,.85,.95,.99]])
    rows=[]
    for high in candidates:
        for low in candidates[candidates<high]:
            out=decision_summary(y,p,float(low),float(high),expected=True)
            violation=max(0,(out['fpr']-POLICY['max_fpr'])/POLICY['max_fpr'])+\
                 max(0,(POLICY['min_recall']-out['recall'])/POLICY['min_recall'])+\
                 max(0,(out['review_rate']-POLICY['max_review_rate'])/POLICY['max_review_rate'])
            rows.append((violation,out['total_cost_pkr'],float(low),float(high)))
    rows.sort()
    _,_,lo,hi=rows[0]
    return lo,hi,rows[0][0]==0,rows[0][1],rows[0][0]


def detailed_metrics(y,p,block,group=None):
    y=np.asarray(y,dtype=int); block=np.asarray(block,dtype=int)
    tn,fp,fn,tp=confusion_matrix(y,block,labels=[0,1]).ravel()
    ret=dict(accuracy=accuracy_score(y,block),precision=precision_score(y,block,zero_division=0),
       recall=recall_score(y,block,zero_division=0),f1=f1_score(y,block,zero_division=0),
       roc_auc=roc_auc_score(y,p),pr_auc=average_precision_score(y,p),brier=brier_score_loss(y,np.clip(p,0,1)),
       false_positive_rate=float(fp/max(fp+tn,1)),TP=int(tp),FP=int(fp),TN=int(tn),FN=int(fn))
    if group is not None:
        g=np.asarray(group); vals=[]
        for s in sorted(set(g)):
            mask=(g==s)&(y==0)
            vals.append(float(((block==1)&mask).sum()/max(mask.sum(),1)))
        ret['segment_fpr_gap_pp']=100*(max(vals)-min(vals))
    else: ret['segment_fpr_gap_pp']=None
    return ret


def run(source='simulated',output_dir='results',data_dir='data',local_csv=None,fast=False,demo_n=7500,input_frame=None):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    if input_frame is not None:
        raw,provenance,origin=input_frame.copy(),'Original uploaded PayTrust laboratory notebook: in-memory txns (simulated)', 'simulated'
    else:
        raw,provenance,origin=get_data(source,data_dir,local_csv,demo_n)
    if local_csv is not None:
        pii=scan_pii_columns(raw.columns)
        if pii['status']=='PII_DETECTED':
            raise ValueError(f"Upload blocked — prohibited PII columns detected: {pii['flagged_columns']}")
    data,parts,Xs,ys,features,slice_key,split_mode=prepare(raw,origin)
    train,valid,test=parts; X_train,X_valid,X_test=Xs; y_train,y_valid,y_test=ys
    if fast and len(X_train)>65000:
        keep,_=train_test_split(np.arange(len(y_train)),train_size=65000,stratify=y_train,random_state=2026)
        X_train,y_train=X_train[keep],y_train[keep]
    grp=test[slice_key].to_numpy() if slice_key else None
    rows=[]; choices=[]; preds=[]; fitted_models={}; score_cache={}
    for model_name,technique,model,vp,tp in train_models(X_train,y_train,X_valid,X_test,origin,fast):
        fitted_models[(model_name,technique)]=model
        score_cache[(model_name,technique)]=(vp,tp)
        # Raw baseline at 0.50 (no review, appeals, or constraints).
        before=(tp>=.5).astype(int)
        bm=detailed_metrics(y_test,tp,before,grp)
        bcost=(bm['FP']*POLICY['cost_false_block_pkr']+bm['FN']*POLICY['cost_missed_fraud_pkr'])
        low,high,feasible,val_cost,val_violation=tune_governance(y_valid,vp)
        op=decision_summary(y_test,tp,low,high,seed=2026)
        am=detailed_metrics(y_test,tp,op['block'],grp)
        rec={'model':model_name,'imbalance':technique,'fraud_prevalence':float(y_test.mean()),
             'n_test':len(y_test),'train_n':len(y_train),
             'validation_threshold_review':low,'validation_threshold_auto_block':high,
             'validation_meets_all_numeric_gates':feasible,
             'validation_cost_pkr':val_cost,'validation_violation':val_violation}
        for phase,m,cost,review,queue in [('Ungoverned',bm,bcost,0,0),
                                         ('Governed',am,op['total_cost_pkr'],op['review_rate'],op['review_count'])]:
            entry=dict(rec,phase=phase,**m,total_cost_pkr=cost,review_rate=review,review_count=queue)
            entry['passes_fpr']=bool(m['false_positive_rate']<=POLICY['max_fpr'])
            entry['passes_recall']=bool(m['recall']>=POLICY['min_recall'])
            entry['passes_capacity']=bool(review<=POLICY['max_review_rate'])
            entry['passes_segment_gap']=None if m['segment_fpr_gap_pp'] is None else bool(m['segment_fpr_gap_pp']<=POLICY['max_segment_fpr_gap_pp'])
            # Full live release gates fail: no operational human review, appeals, independent
            # validation or contextual acceptance; for ULB, fairness attributes are absent.
            entry['live_release_status']='NO-GO (research/shadow only)'
            rows.append(entry)
        choices.append((model_name,technique,bm,am,low,high))
        # Store anonymized aggregate/evaluation-only predictions: no transaction IDs or PII
        if model_name=='Random Forest' and technique=='None':
            preds=pd.DataFrame({'actual_is_fraud':y_test,'fraud_score':np.round(tp,7),
              'un_governed_block':before,'governed_block_simulated':op['block'],
              'review_simulated':op['queue']})
        print(f'{model_name:24} | {technique:20} | before F1 {bm["f1"]:.3f} / after F1 {am["f1"]:.3f} | '\
              f'cost {bcost:,.0f} -> {op["total_cost_pkr"]:,.0f} PKR')
    metrics=pd.DataFrame(rows)
    metrics.to_csv(out/'model_comparison.csv',index=False)
    if isinstance(preds,pd.DataFrame):preds.to_csv(out/'evaluation_predictions_demo.csv',index=False)
    # Select model exclusively on validation evidence; NEVER choose on test metrics.
    best=(metrics[metrics.phase=='Governed'].sort_values(['validation_violation','validation_cost_pkr','model','imbalance']).iloc[0])
    # Save only the model chosen by validation performance (never selected on test data).
    joblib.dump(fitted_models[(best['model'],best['imbalance'])],out/'selected_model.joblib')
    candidate=metrics[(metrics.model==best['model'])&(metrics.imbalance==best['imbalance'])]
    minmax={str(c):{'min':float(data[c].min()),'max':float(data[c].max())} for c in features}
    # Deterministic data fingerprint, based on inputs and labels only (no identity attributes).
    signature=pd.util.hash_pandas_object(data[features+['is_fraud']],index=False).values.tobytes()
    data_sha256=hashlib.sha256(signature).hexdigest()
    data_form={
      'dataset_name':'ULB Credit Card Fraud Detection' if origin=='online' else 'PayTrust original synthetic classroom transactions',
      'source':provenance,'data_sha256':data_sha256,'reference':ULB_URL if origin=='online' else 'Uploaded PayTrust lab notebook, Case Study 1.1',
      'dataset_origin':origin,'rows_after_validation':int(len(data)),
      'fraud_cases':int(data.is_fraud.sum()),'fraud_rate':float(data.is_fraud.mean()),
      'train_rows':int(len(train)),'validation_rows':int(len(valid)),'test_rows':int(len(test)),
      'split':split_mode,'features_used':features,'target':'is_fraud: 1 fraud, 0 legitimate',
      'duplicate_policy':'Drop exact matching feature/label rows before split (online only)',
      'missing_policy':'Learn per-feature median on train, apply to validation/test',
      'feature_ranges':minmax,
      'data_limitations':(['Anonymized PCA features; no demographic/protected-group or actual customer identity; fairness cannot be established.',
           'European card payments from 2013; not representative of Pakistan or university admissions fees.',
           'Original currencies are not PKR; PKR cost assumptions are scenario values only.'] if origin=='online' else [
           'Entirely simulated classroom payments, including simulated labels and user groups.',
           'No independent external dataset or actual customer behavior validated.']),
      'owner':'PayTrust Data Steward (case-study role)','approved_use':'offline fraud experimentation / shadow mode',
      'prohibited_use':'real automated blocking or loan approval without independent review',
      'privacy_review_status':'NOT VERIFIED','collection_consent_status':'NOT VERIFIED',
      'retention_policy_status':'REQUIRES ORGANISATIONAL APPROVAL'
    }
    model_form={
      'model_version':'PayTrust-EXT-Model-v1', 'data_source':provenance,'training_data_sha256':data_sha256,
      'candidate_model':str(best['model']),'class_imbalance_method':str(best['imbalance']),
      'validation_review_threshold':float(best['validation_threshold_review']),
      'validation_auto_block_threshold':float(best['validation_threshold_auto_block']),
      'test_precision':float(best['precision']),'test_recall':float(best['recall']),
      'test_f1':float(best['f1']),'test_pr_auc':float(best['pr_auc']),
      'test_false_positive_rate':float(best['false_positive_rate']),
      'test_review_rate_assumed':float(best['review_rate']),
      'review_assumptions':{
          'sensitivity':POLICY['review_fraud_catch'],'legitimate_approve_rate':POLICY['review_legit_pass'],
          'statement':'Review outcomes simulated from true labels ONLY for back-testing. No real reviewers observed.'},
      'human_oversight':'PROPOSED / SIMULATED, NOT OPERATIONALLY VERIFIED',
      'explanations':'Not validated; do not interpret PCA variable codes as customer-facing reason codes',
      'fairness':'CANNOT ASSESS protected-group fairness on ULB data' if origin=='online' else 'Only synthetic established/new-to-digital segment tested',
      'security_privacy_signoff':'PENDING', 'independent_validation':'PENDING',
      'release_decision':'NO-GO FULL RELEASE; OFFLINE / SHADOW TESTING ONLY',
      'model_card_owner':'Model Risk Lead (case-study role)', 'policy_version':POLICY['version'],
      'saved_model':'selected_model.joblib (load only from a trusted source)',
      'monitoring':'Monitor FPR, recall, review queue and score drift after authorized deployment'
    }
    # Evidence-grounded gating; these don't become PASS from simulated controls.
    gates=pd.DataFrame([
      ['Fraud FPR <=1%',bool(best['passes_fpr']),'Held-out test; limit is illustrative lab policy'],
      ['Fraud recall >=70%',bool(best['passes_recall']),'Held-out test; limit is illustrative lab policy'],
      ['Review queue <=5%',bool(best['passes_capacity']),'Simulated review volume only'],
      ['Lab segment FPR gap <=0.5 percentage points',bool(best['passes_segment_gap']) if origin=='simulated' else False,
       f'Observed {float(best["segment_fpr_gap_pp"]):.3f} pp on synthetic segments' if origin=='simulated' else 'No ULB customer segments; cannot evaluate'],
      ['Protected-group fairness independently evaluated',False,'No sensitive group field in online data; lab groups are synthetic'],
      ['University admissions-fee domain validation',False,'No university production payment records used'],
      ['Human review / appeal desk operational',False,'Only simulated reviewer decisions; no staffed service verified'],
      ['Legal, privacy, audit and model risk signed off',False,'No real organizational approval provided'],
      ['Loan approval system disparity <=10 pp',False,'Original case: Group A 70%, Group B 45%, gap 25 pp'],
    ],columns=['gate','passed','evidence'])
    gates.to_csv(out/'governance_gates.csv',index=False)
    risk_register=pd.DataFrame([
      ['R1','Legitimate fees blocked near admission deadline','High','Admissions finance lead','Review queue + appeal, deadline override and receipt investigation','OPEN'],
      ['R2','Missed fraudulent card payments','High','Payments security officer','Fraud recall and delayed chargeback audit','OPEN'],
      ['R3','Cross-border dataset not suitable for Pakistan','High','Data governance officer','Local validation and jurisdiction review','OPEN'],
      ['R4','No protected-attribute fairness evidence','High','Fairness committee','Legally authorized fairness assessment; no proxy assumptions','OPEN'],
      ['R5','Incorrect claims of human oversight','High','Compliance lead','Demonstrate operational review, test appeals SLAs','OPEN'],
      ['R6','Loan approval disparity in original case','High','Loan model risk owner','Separate loan model assessment; halt loan automation','OPEN']
    ],columns=['risk_id','harm','severity','owner','mitigation','status'])
    risk_register.to_csv(out/'risk_register.csv',index=False)
    decision={'fraud_system':'NO-GO FULL RELEASE; offline/shadow testing only',
       'loan_system':'NO-GO; 25 percentage-point approval rate gap remains unresolved',
       'university_fees':'NO-GO for live fee blocking; domain transfer and operations unvalidated',
       'reason':'Incomplete legal/audit/operational approval and domain/fairness evidence; numeric performance alone cannot authorize live deployment.'}
    dataset_summary={'dataset_origin':origin,'provenance':provenance,'policy':POLICY,
      'train':len(train),'validation':len(valid),'test':len(test),'fraud_test_count':int(y_test.sum()),
      'fraud_test_prevalence':float(y_test.mean()),'best_candidate':model_form,
      'decision':decision,'split':split_mode}
    # A reproducible exercise-level evidence trail; these entries are NOT human sign-offs.
    audit_events=[('DATA_REGISTERED',f'origin={origin}, sha256={data_sha256}'),
       ('SPLIT_FROZEN',split_mode),('MODEL_EXPERIMENTS',f'{len(fitted_models)} models/strategies evaluated'),
       ('MODEL_SELECTED_ON_VALIDATION',f'{best["model"]} / {best["imbalance"]}'),
       ('REVIEW_ASSUMPTIONS',str(POLICY['review_fraud_catch'])+' fraud-catch; '+str(POLICY['review_legit_pass'])+' legitimate-pass'),
       ('RELEASE_DECISION','NO-GO for live release; independent sign-offs absent')]
    prev='GENESIS'; logs=[]
    for event,detail in audit_events:
        payload=json.dumps({'previous':prev,'event':event,'detail':detail,'policy':POLICY['version']},sort_keys=True)
        chain_hash=hashlib.sha256(payload.encode()).hexdigest()
        logs.append({'event':event,'detail':detail,'previous_hash':prev,'entry_hash':chain_hash,
                     'approval_status':'NOT A HUMAN SIGN-OFF'});prev=chain_hash
    pd.DataFrame(logs).to_csv(out/'experiment_audit_log.csv',index=False)
    for name,obj in [('data_form.json',data_form),('model_form.json',model_form),
                     ('experiment_summary.json',dataset_summary)]:
        (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    best_key=(best['model'],best['imbalance'])
    best_vp,best_tp=score_cache[best_key]
    generate_five_pillar_assessment(
        out_dir=out,
        raw_df_columns=raw.columns,
        origin=origin,
        features=features,
        X_train=X_train,
        X_valid=X_valid,
        y_valid=y_valid,
        X_test=X_test,
        y_test=y_test,
        best_model=fitted_models[best_key],
        best_row=best.to_dict(),
        valid_scores=best_vp,
        test_scores=best_tp,
    )
    print('Created outputs in:',str(out.resolve()))
    return metrics, dataset_summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',choices=['online','simulated'],default='online')
    ap.add_argument('--output-dir',default='results')
    ap.add_argument('--data-dir',default='data')
    ap.add_argument('--local-csv',default=None)
    ap.add_argument('--fast',action='store_true')
    ap.add_argument('--demo-n',type=int,default=7500)
    a=ap.parse_args()
    run(a.source,a.output_dir,a.data_dir,a.local_csv,a.fast,a.demo_n)
