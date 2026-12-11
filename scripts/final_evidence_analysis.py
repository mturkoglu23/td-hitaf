"""Participant-level statistical, calibration and robustness evidence package."""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results'/'final_evidence'; OUT.mkdir(parents=True,exist_ok=True)
RNG=np.random.default_rng(20261112); B=10000

def load_models():
    a=pd.read_csv(ROOT/'results/ca_hitaf_ablation/predictions.csv')
    b=pd.read_csv(ROOT/'results/baselines/predictions.csv')
    h=pd.read_csv(ROOT/'results/hitaf/predictions.csv')
    frames=[a[a.model.isin(['no_global','ca_hitaf_full'])],b[b.model=='random_forest'],h]
    d=pd.concat(frames,ignore_index=True); d['model']=d.model.replace({'no_global':'td_hitaf_fixed','random_forest':'random_forest_baseline','hitaf_ad':'hitaf_ad_locked'})
    return d
def aggregate(d):
    return d.groupby(['model','participant_id','y_true'],as_index=False).agg(y_score=('y_score','mean'))
def strat_boot(y):
    z=np.where(y==0)[0]; o=np.where(y==1)[0]
    return np.r_[RNG.choice(z,len(z),True),RNG.choice(o,len(o),True)]
def compare(final, other):
    m=final.merge(other,on=['participant_id','y_true'],suffixes=('_f','_o')); y=m.y_true.to_numpy(); sf=m.y_score_f.to_numpy(); so=m.y_score_o.to_numpy()
    obs_auc=roc_auc_score(y,sf)-roc_auc_score(y,so); obs_acc=accuracy_score(y,sf>=.5)-accuracy_score(y,so>=.5)
    ba=[]; bc=[]
    for _ in range(B):
        q=strat_boot(y); ba.append(roc_auc_score(y[q],sf[q])-roc_auc_score(y[q],so[q])); bc.append(accuracy_score(y[q],sf[q]>=.5)-accuracy_score(y[q],so[q]>=.5))
    # Paired random swap test for AUC difference.
    null=[]
    for _ in range(B):
        swap=RNG.random(len(y))<.5; x=sf.copy(); z=so.copy(); x[swap],z[swap]=so[swap],sf[swap]
        null.append(roc_auc_score(y,x)-roc_auc_score(y,z))
    pf=(sf>=.5)!=y; po=(so>=.5)!=y; b01=int((~pf & po).sum()); b10=int((pf & ~po).sum()); pm=binomtest(min(b01,b10),b01+b10,.5).pvalue if b01+b10 else 1.0
    return dict(auc_difference=obs_auc,auc_ci_low=np.quantile(ba,.025),auc_ci_high=np.quantile(ba,.975),auc_permutation_p=(np.sum(np.abs(null)>=abs(obs_auc))+1)/(B+1),accuracy_difference=obs_acc,accuracy_ci_low=np.quantile(bc,.025),accuracy_ci_high=np.quantile(bc,.975),mcnemar_b01=b01,mcnemar_b10=b10,mcnemar_p=pm)
def holm(df,col):
    p=df[col].to_numpy(); order=np.argsort(p); adj=np.empty(len(p)); running=0
    for rank,idx in enumerate(order): running=max(running,(len(p)-rank)*p[idx]); adj[idx]=min(running,1)
    return adj
def calibration(d):
    rows=[]
    for model,g in d.groupby('model'):
        y=g.y_true.to_numpy(); s=g.y_score.to_numpy(); bins=np.minimum((s*10).astype(int),9)
        for k in range(10):
            q=bins==k
            if q.any(): rows.append(dict(model=model,bin=k,n=int(q.sum()),mean_probability=s[q].mean(),observed_rate=y[q].mean()))
    return pd.DataFrame(rows)
def main():
    raw=load_models(); agg=aggregate(raw); final=agg[agg.model=='td_hitaf_fixed']; rows=[]
    for name in ['random_forest_baseline','hitaf_ad_locked','ca_hitaf_full']:
        r=compare(final,agg[agg.model==name]); r['comparator']=name; rows.append(r)
    comp=pd.DataFrame(rows); comp['auc_p_holm']=holm(comp,'auc_permutation_p'); comp['mcnemar_p_holm']=holm(comp,'mcnemar_p'); comp.to_csv(OUT/'paired_comparisons.csv',index=False)
    cal=calibration(raw); cal.to_csv(OUT/'calibration_bins.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,5));
    for model,g in cal.groupby('model'): ax.plot(g.mean_probability,g.observed_rate,marker='o',label=model)
    ax.plot([0,1],[0,1],'k--'); ax.set(xlabel='Mean predicted probability',ylabel='Observed AD rate',title='Held-out calibration'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT/'calibration.png',dpi=200); plt.close(fig)
    f=final.copy(); f['wrong']=(f.y_score>=.5)!=f.y_true; hard=f.loc[f.wrong,'participant_id'].tolist()
    sensitivity=[]
    for model,g in agg.groupby('model'):
        y=g.y_true.to_numpy(); s=g.y_score.to_numpy(); keep=~g.participant_id.isin(hard).to_numpy()
        sensitivity.append(dict(model=model,n_all=len(g),auc_all=roc_auc_score(y,s),accuracy_all=accuracy_score(y,s>=.5),n_without_final_errors=int(keep.sum()),auc_without_final_errors=roc_auc_score(y[keep],s[keep]),accuracy_without_final_errors=accuracy_score(y[keep],s[keep]>=.5)))
    pd.DataFrame(sensitivity).to_csv(OUT/'hard_case_sensitivity.csv',index=False)
    summary={'bootstrap_iterations':B,'aggregation':'mean of 10 held-out probabilities per participant','n_final_mean_prediction_errors':len(hard),'hard_participant_ids':hard}
    (OUT/'run_config.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(comp.to_string(index=False)); print(pd.DataFrame(sensitivity).to_string(index=False))
if __name__=='__main__': main()
