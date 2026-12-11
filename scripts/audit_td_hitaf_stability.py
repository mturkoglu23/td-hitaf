"""Refit locked TD-HiTAF and record fold-wise fusion weights and perturbations."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from train_adatask import load_data, task_probability_matrices, split_feature
from train_ca_hitaf import descriptor_columns, group_probability_matrices, select_fusion
from train_ca_hitaf_ablation import selected_features
from train_hitaf import metrics

def names(desc):
    return ([f'task_{i:02d}' for i in range(1,26)]+[f'task_summary_{x}' for x in ['mean','sd','range','vote','margin']]+[f'descriptor_{x.rstrip("_")}' for x in desc]+[f'descriptor_summary_{x}' for x in ['mean','sd','range','vote','margin']]+['task_descriptor_gap'])
def main():
    a=argparse.ArgumentParser(); a.add_argument('--data',default='data/raw/darwin_original/DARWIN/DARWIN.csv'); a.add_argument('--out',default='results/td_hitaf_stability'); a.add_argument('--repeats',type=int,default=10); a.add_argument('--trees',type=int,default=100); a.add_argument('--jobs',type=int,default=-1); z=a.parse_args(); start=time.time(); out=Path(z.out); out.mkdir(parents=True,exist_ok=True)
    frame,y,ids,tasks=load_data(Path(z.data)); desc=descriptor_columns(frame); X=frame.drop(columns=['ID','class']); feature_names=names(desc); weights=[]; impacts=[]; folds=[]
    for rep in range(z.repeats):
      cv=StratifiedKFold(5,shuffle=True,random_state=42+rep)
      for fold,(tr,te) in enumerate(cv.split(X,y),1):
        seed=(42+rep)*100+fold
        to,tt=task_probability_matrices(frame,y,tr,te,tasks,3,seed+30000,z.trees,z.jobs); do,dt=group_probability_matrices(frame,y,tr,te,desc,3,seed+60000,z.trees,z.jobs)
        dummy_tr=np.empty((len(tr),0)); dummy_te=np.empty((len(te),0)); ftr=selected_features('no_global',dummy_tr,to,do); fte=selected_features('no_global',dummy_te,tt,dt)
        model,params,inner=select_fusion(ftr,y[tr],3,seed,z.jobs); base=model.predict_proba(fte)[:,1]; m=metrics(y[te],base); folds.append(dict(repetition=rep+1,fold=fold,inner_auc=inner,**m))
        coef=model.named_steps['model'].coef_[0]
        for n,c in zip(feature_names,coef): weights.append(dict(repetition=rep+1,fold=fold,feature=n,coefficient=c,abs_coefficient=abs(c),selected=abs(c)>1e-8))
        med=np.median(ftr,axis=0)
        for n in feature_names[:25]+feature_names[30:48]:
            k=feature_names.index(n); pert=fte.copy(); pert[:,k]=med[k]; pp=model.predict_proba(pert)[:,1]
            impacts.append(dict(repetition=rep+1,fold=fold,expert=n,mean_abs_probability_change=np.mean(abs(pp-base)),auc_change=roc(y[te],pp)-roc(y[te],base)))
        print(f'rep={rep+1}/{z.repeats} fold={fold}/5 auc={m["roc_auc"]:.3f}',flush=True)
    w=pd.DataFrame(weights); i=pd.DataFrame(impacts); f=pd.DataFrame(folds); w.to_csv(out/'fusion_weights.csv',index=False); i.to_csv(out/'expert_perturbation.csv',index=False); f.to_csv(out/'fold_metrics.csv',index=False)
    ws=w.groupby('feature').agg(selection_frequency=('selected','mean'),mean_abs_coefficient=('abs_coefficient','mean'),coefficient_sd=('coefficient','std')).sort_values('mean_abs_coefficient',ascending=False); ws.to_csv(out/'weight_stability.csv')
    ps=i.groupby('expert').agg(mean_probability_impact=('mean_abs_probability_change','mean'),mean_auc_change=('auc_change','mean'),sd_auc_change=('auc_change','std')).sort_values('mean_probability_impact',ascending=False); ps.to_csv(out/'perturbation_summary.csv')
    (out/'run_config.json').write_text(json.dumps({'repeats':z.repeats,'trees':z.trees,'runtime_minutes':(time.time()-start)/60},indent=2)); print(ws.head(15)); print(ps.head(15))
def roc(y,p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y,p)
if __name__=='__main__': main()
