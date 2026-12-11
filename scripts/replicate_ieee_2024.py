"""Closest verifiable replication of Mitra & Rehman, IEEE Access 2024."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.preprocessing import StandardScaler

def prep_fit(X, threshold=.75):
    q1,q3=X.quantile(.25),X.quantile(.75); iqr=q3-q1; modes=X.mode().iloc[0]
    clean=X.mask((X.lt(q1-1.5*iqr))|(X.gt(q3+1.5*iqr)),modes,axis=1)
    corr=clean.corr().abs(); upper=corr.where(np.triu(np.ones(corr.shape),1).astype(bool))
    keep=[c for c in clean if not (upper[c]>threshold).any()]
    scaler=StandardScaler().fit(clean[keep]); return q1,q3,modes,keep,scaler,scaler.transform(clean[keep])
def prep_apply(X,state):
    q1,q3,modes,keep,scaler=state[:5]; iqr=q3-q1
    clean=X.mask((X.lt(q1-1.5*iqr))|(X.gt(q3+1.5*iqr)),modes,axis=1)
    return scaler.transform(clean[keep])
def selectors(X,y,seed,trees):
    rf=RandomForestClassifier(n_estimators=trees,random_state=seed,n_jobs=-1,class_weight='balanced')
    et=ExtraTreesClassifier(n_estimators=trees,random_state=seed+1,n_jobs=-1,class_weight='balanced')
    ir=RFE(rf,n_features_to_select=min(250,X.shape[1]),step=.1).fit(X,y).support_
    ie=RFE(et,n_features_to_select=min(200,X.shape[1]),step=.1).fit(X,y).support_
    return ir,ie
def stack_predict(Xtr,ytr,Xte,ir,ie,seed,trees):
    cv=StratifiedKFold(5,shuffle=True,random_state=seed)
    rf=RandomForestClassifier(n_estimators=trees,random_state=seed,n_jobs=-1,class_weight='balanced')
    et=ExtraTreesClassifier(n_estimators=trees,random_state=seed+1,n_jobs=-1,class_weight='balanced')
    o1=cross_val_predict(rf,Xtr[:,ir],ytr,cv=cv,method='predict_proba',n_jobs=-1)[:,1]
    o2=cross_val_predict(et,Xtr[:,ie],ytr,cv=cv,method='predict_proba',n_jobs=-1)[:,1]
    meta=LogisticRegression().fit(np.c_[o1,o2],ytr); rf.fit(Xtr[:,ir],ytr); et.fit(Xtr[:,ie],ytr)
    return meta.predict_proba(np.c_[rf.predict_proba(Xte[:,ir])[:,1],et.predict_proba(Xte[:,ie])[:,1]])[:,1]
def met(y,p):
    z=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,z).ravel()
    return dict(accuracy=accuracy_score(y,z),balanced_accuracy=balanced_accuracy_score(y,z),roc_auc=roc_auc_score(y,p),macro_f1=f1_score(y,z,average='macro'),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),errors=int((z!=y).sum()),n=len(y))
def main():
    a=argparse.ArgumentParser(); a.add_argument('--data',default='data/raw/darwin_original/DARWIN/DARWIN.csv'); a.add_argument('--out',default='results/ieee_replication'); a.add_argument('--trees',type=int,default=200); a.add_argument('--repeats',type=int,default=10); args=a.parse_args(); t=time.time()
    d=pd.read_csv(args.data); X=d.drop(columns=['ID','class']); y=d['class'].map({'H':0,'P':1}).to_numpy(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    state=prep_fit(X); Xall=state[5]; ir,ie=selectors(Xall,y,42,args.trees); rows=[]
    for seed in range(100):
        tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
        p=stack_predict(Xall[tr],y[tr],Xall[te],ir,ie,seed,args.trees); rows.append(dict(protocol='paper_like',seed=seed,**met(y[te],p)))
    paper=pd.DataFrame(rows); paper.to_csv(out/'paper_like_100_seeds.csv',index=False)
    corrected=[]
    for rep in range(args.repeats):
        cv=StratifiedKFold(5,shuffle=True,random_state=42+rep)
        for fold,(tr,te) in enumerate(cv.split(X,y),1):
            st=prep_fit(X.iloc[tr]); xtr=st[5]; xte=prep_apply(X.iloc[te],st); sr,se=selectors(xtr,y[tr],4200+rep*10+fold,args.trees)
            p=stack_predict(xtr,y[tr],xte,sr,se,4200+rep*10+fold,args.trees); corrected.append(dict(protocol='corrected',repetition=rep+1,fold=fold,n_features=len(st[3]),**met(y[te],p)))
            print(f'rep={rep+1}/{args.repeats} fold={fold}/5 acc={corrected[-1]["accuracy"]:.3f}',flush=True)
    c=pd.DataFrame(corrected); c.to_csv(out/'corrected_folds.csv',index=False)
    summary={'paper_seed42':paper.loc[paper.seed==42].iloc[0].to_dict(),'paper_mean_accuracy':paper.accuracy.mean(),'paper_max_accuracy':paper.accuracy.max(),'paper_best_seeds':paper.loc[paper.accuracy==paper.accuracy.max(),'seed'].tolist(),'corrected_fold_mean_accuracy':c.accuracy.mean(),'corrected_fold_mean_auc':c.roc_auc.mean(),'runtime_minutes':(time.time()-t)/60}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__': main()
