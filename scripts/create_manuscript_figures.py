from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY="#17324D"; TEAL="#148A8A"; ORANGE="#E58B37"; CORAL="#D95D5D"; BLUE="#4C78A8"; PALE="#EAF2F8"; GRAY="#6B7785"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,"axes.labelsize":10,"axes.spines.top":False,"axes.spines.right":False})

def save(fig, name):
    fig.savefig(OUT/name, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def box(ax, xy, wh, text, fc, ec=NAVY, fs=10, weight="semibold"):
    x,y=xy; w,h=wh
    p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.014,rounding_size=0.025",fc=fc,ec=ec,lw=1.5)
    ax.add_patch(p); ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,color=NAVY,weight=weight)
    return p

def arrow(ax, a, b, color=NAVY, rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=15,lw=1.6,color=color,connectionstyle=f"arc3,rad={rad}"))

def badge(ax, center, number, color):
    c=Circle(center,.024,fc=color,ec="white",lw=1.2,zorder=6)
    ax.add_patch(c)
    ax.text(*center,str(number),ha="center",va="center",color="white",weight="bold",fontsize=9,zorder=7)

def feature_grid(ax, xy, wh, rows=8, cols=6):
    x,y=xy; w,h=wh
    for i in range(rows):
        for j in range(cols):
            fc="#DCE8F2" if (i+j)%2==0 else "#EDF3F8"
            ax.add_patch(Rectangle((x+j*w/cols,y+i*h/rows),w/cols,h/rows,fc=fc,ec="white",lw=.65))
    ax.add_patch(Rectangle((x,y),w,h,fill=False,ec=NAVY,lw=1.15))

def mark_truncated_y_axis(ax):
    """Make non-zero y-axis origins explicit rather than visually implicit."""
    ax.plot((-.012,.012),(-.012,.012),transform=ax.transAxes,color=NAVY,lw=1.2,clip_on=False)
    ax.plot((-.012,.012),(.004,.028),transform=ax.transAxes,color=NAVY,lw=1.2,clip_on=False)

# Figure 1: proposed architecture — compact journal-style systems diagram
fig,ax=plt.subplots(figsize=(13.4,7.3)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
ax.text(.5,.965,"TD-HiTAF architecture",ha="center",va="center",fontsize=18,weight="bold",color=NAVY)
ax.text(.5,.925,"Crossed semantic views are learned independently and fused only from outer-training OOF evidence",ha="center",color=GRAY,fontsize=10.5)

# Input matrix
box(ax,(.025,.355),(.155,.30),"","white",fs=10)
feature_grid(ax,(.048,.425),(.11,.15),rows=8,cols=6)
ax.text(.102,.615,"DARWIN feature grid",ha="center",color=NAVY,weight="bold",fontsize=10)
ax.text(.102,.398,"25 tasks × 18 descriptors",ha="center",color=GRAY,fontsize=9)
ax.text(.102,.375,"450 numerical features",ha="center",color=GRAY,fontsize=8.5)
badge(ax,(.037,.645),1,NAVY)

# Branch background lanes
ax.add_patch(FancyBboxPatch((.205,.565),.49,.26,boxstyle="round,pad=.012,rounding_size=.02",fc="#F1FAF8",ec="#B7DDD7",lw=1.2))
ax.add_patch(FancyBboxPatch((.205,.175),.49,.26,boxstyle="round,pad=.012,rounding_size=.02",fc="#FFF7ED",ec="#EBC99F",lw=1.2))
ax.text(.225,.795,"TASK VIEW",color=TEAL,weight="bold",fontsize=10)
ax.text(.225,.405,"DESCRIPTOR VIEW",color=ORANGE,weight="bold",fontsize=10)

box(ax,(.235,.625),(.16,.13),"25 task groups\n18 descriptors per group","white",ec=TEAL,fs=9)
box(ax,(.435,.625),(.16,.13),"25 random-forest\nexperts","white",ec=TEAL,fs=9)
box(ax,(.235,.235),(.16,.13),"18 descriptor groups\n25 tasks per group","white",ec=ORANGE,fs=9)
box(ax,(.435,.235),(.16,.13),"18 random-forest\nexperts","white",ec=ORANGE,fs=9)

# Probability vectors
for k in range(7):
    ax.add_patch(Rectangle((.625+k*.008,.647),.006,.085,fc=TEAL,ec="white",lw=.25))
    ax.add_patch(Rectangle((.625+k*.008,.257),.006,.085,fc=ORANGE,ec="white",lw=.25))
ax.text(.65,.617,"25 OOF probabilities",ha="center",fontsize=8.5,color=TEAL,weight="bold")
ax.text(.65,.227,"18 OOF probabilities",ha="center",fontsize=8.5,color=ORANGE,weight="bold")
badge(ax,(.216,.812),2,TEAL); badge(ax,(.216,.422),3,ORANGE)

# Arrows through branches
arrow(ax,(.18,.54),(.235,.69),TEAL); arrow(ax,(.18,.46),(.235,.30),ORANGE)
arrow(ax,(.395,.69),(.435,.69),TEAL); arrow(ax,(.395,.30),(.435,.30),ORANGE)
arrow(ax,(.595,.69),(.62,.69),TEAL); arrow(ax,(.595,.30),(.62,.30),ORANGE)

# Fusion and output
box(ax,(.73,.36),(.16,.28),"Elastic-net logistic fusion\n\n43 expert logits\n+ 11 branch summaries\n\nTraining-only OOF meta-data","#EEEAF6",ec="#6F5A9C",fs=9)
badge(ax,(.742,.625),4,"#6F5A9C")
arrow(ax,(.68,.69),(.73,.56),TEAL); arrow(ax,(.68,.30),(.73,.44),ORANGE)
box(ax,(.925,.405),(.065,.19),"AD\nprobability\n\np̂\n\nτ = 0.5","#FBE7E5",ec=CORAL,fs=9)
badge(ax,(.935,.58),5,CORAL); arrow(ax,(.89,.50),(.925,.50),CORAL)

# Bottom methodological guardrail
ax.add_patch(FancyBboxPatch((.22,.055),.67,.065,boxstyle="round,pad=.008,rounding_size=.015",fc="#F4F7F9",ec="#CBD4DB",lw=1))
ax.text(.555,.087,"Outer-test participants are never used for expert fitting, probability transformation, fusion learning, or threshold selection",ha="center",va="center",fontsize=9,color=NAVY)
ax.text(.555,.025,"Selected model: task + descriptor branches; no global 450-feature expert",ha="center",fontsize=8.8,color=CORAL,weight="semibold")
save(fig,"fig1_td_hitaf_architecture.png")

# Figure 2: nested validation workflow with explicit train/test isolation
fig,ax=plt.subplots(figsize=(13.4,6.5)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
ax.text(.5,.96,"Leakage-controlled repeated validation",ha="center",fontsize=18,weight="bold",color=NAVY)
ax.text(.5,.915,"10 repetitions × 5 outer folds; identical outer partitions for every comparator",ha="center",fontsize=10.5,color=GRAY)

# Outer split
box(ax,(.025,.34),(.14,.34),"OUTER SPLIT\n\nStratified partition\n\n80% training\n20% untouched test","#EAF2F8",ec=BLUE,fs=9)
badge(ax,(.038,.665),1,BLUE)

# Training-only container
ax.add_patch(FancyBboxPatch((.205,.17),.52,.66,boxstyle="round,pad=.015,rounding_size=.022",fc="#F5FAF9",ec=TEAL,lw=1.6))
ax.text(.225,.795,"OUTER-TRAINING DATA ONLY",color=TEAL,weight="bold",fontsize=10.5)
ax.text(.225,.762,"All learned operations are re-estimated inside each outer fold",color=GRAY,fontsize=8.8)
badge(ax,(.216,.817),2,TEAL)

box(ax,(.235,.55),(.135,.14),"Preprocessing\n\nMedian imputation\nand fold-wise selection","white",ec=TEAL,fs=8.6)
box(ax,(.405,.55),(.135,.14),"Inner model search\n\n3-fold tuning using\ntraining participants","white",ec=TEAL,fs=8.6)
box(ax,(.575,.55),(.12,.14),"Fit experts\n\nTask and descriptor\nrandom forests","white",ec=TEAL,fs=8.6)
arrow(ax,(.37,.62),(.405,.62),TEAL); arrow(ax,(.54,.62),(.575,.62),TEAL)

box(ax,(.315,.285),(.15,.14),"Cross-fitted OOF layer\n\nExpert probabilities for\nevery training participant","#FFF7ED",ec=ORANGE,fs=8.5)
box(ax,(.515,.285),(.15,.14),"Fusion selection\n\nElastic-net grid and\ntraining-only meta-fit","#F1EDF7",ec="#6F5A9C",fs=8.5)
arrow(ax,(.635,.55),(.39,.425),ORANGE,rad=.12); arrow(ax,(.465,.355),(.515,.355),"#6F5A9C")
ax.text(.465,.205,"The outer-test fold is absent from every box in this region",ha="center",fontsize=9,color=TEAL,weight="semibold")

# Test isolation and final aggregation
ax.add_patch(FancyBboxPatch((.765,.44),.115,.31,boxstyle="round,pad=.012,rounding_size=.02",fc="#FFF4F3",ec=CORAL,lw=1.6))
ax.text(.822,.704,"LOCKED TEST",ha="center",color=CORAL,weight="bold",fontsize=9.5)
ax.text(.822,.61,"Apply fitted\npreprocessing, experts,\nand fusion once",ha="center",va="center",fontsize=8.8,color=NAVY)
ax.text(.822,.49,"No tuning\nNo selection\nNo refitting",ha="center",va="center",fontsize=8.5,color=CORAL,weight="semibold")
badge(ax,(.777,.737),3,CORAL)
arrow(ax,(.725,.50),(.765,.59),CORAL)

box(ax,(.91,.44),(.08,.31),"HELD-OUT\nOUTPUT\n\nProbability\nPrediction\nFold metrics","#EEEAF6",ec="#6F5A9C",fs=8.5)
badge(ax,(.922,.737),4,"#6F5A9C"); arrow(ax,(.88,.595),(.91,.595),"#6F5A9C")

ax.add_patch(FancyBboxPatch((.75,.17),.24,.15,boxstyle="round,pad=.012,rounding_size=.018",fc="#F4F7F9",ec="#CBD4DB",lw=1.1))
ax.text(.87,.27,"After all 50 outer folds",ha="center",fontsize=9,color=NAVY,weight="bold")
ax.text(.87,.215,"Pool participant-level held-out predictions\nand perform paired inference",ha="center",fontsize=8.7,color=GRAY)
arrow(ax,(.95,.44),(.90,.32),NAVY,rad=.12)

ax.text(.5,.075,"Key safeguard",ha="right",fontsize=9.5,color=CORAL,weight="bold")
ax.text(.51,.075,"Outer-test labels never influence preprocessing, hyperparameters, expert models, fusion coefficients, or the decision threshold.",ha="left",fontsize=9.2,color=NAVY)
save(fig,"fig2_validation_workflow.png")

# Figure 3: main performance
base=pd.read_csv(ROOT/"results/baselines/summary.csv")
ab=pd.read_csv(ROOT/"results/ca_hitaf_factorial/summary.csv")
models=["Logistic regression","SVM-RBF","Random forest","XGBoost","TD-HiTAF"]
auc=list(base.set_index("model").loc[["logistic_regression","svm_rbf","random_forest","xgboost"],"roc_auc_mean"])+[ab.set_index("model").loc["no_global","roc_auc_mean"]]
acc=list(base.set_index("model").loc[["logistic_regression","svm_rbf","random_forest","xgboost"],"accuracy_mean"])+[ab.set_index("model").loc["no_global","accuracy_mean"]]
x=np.arange(len(models)); w=.36
fig,ax=plt.subplots(figsize=(10,5.2)); ax.bar(x-w/2,acc,w,label="Accuracy",color=BLUE); ax.bar(x+w/2,auc,w,label="ROC-AUC",color=TEAL)
ax.set_xticks(x,models,rotation=18,ha="right"); ax.set_ylim(.78,1.0); ax.set_ylabel("Score"); ax.set_title("DARWIN performance under the leakage-controlled protocol",weight="bold",color=NAVY); ax.grid(axis="y",alpha=.2); ax.legend(frameon=False,ncol=2)
mark_truncated_y_axis(ax); ax.text(.015,.955,"Truncated y-axis",transform=ax.transAxes,fontsize=8,color=GRAY,va="top",bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":1.5})
for i,(a,u) in enumerate(zip(acc,auc)): ax.text(i-w/2,a+.004,f"{a:.3f}",ha="center",fontsize=8); ax.text(i+w/2,u+.004,f"{u:.3f}",ha="center",fontsize=8)
save(fig,"fig3_darwin_performance.png")

# Figure 4: complete component matrix
labels=["Global + task\n+ descriptor","Global + task","Global +\ndescriptor","Task + descriptor\n(TD-HiTAF)","Task only","Descriptor only"]
vals=ab.set_index("model").loc[["ca_hitaf_full","no_descriptor","no_task","no_global","task_only","descriptor_only"],"roc_auc_mean"].values
fig,ax=plt.subplots(figsize=(10.2,5)); colors=[GRAY,ORANGE,CORAL,TEAL,"#6C8EAD",BLUE]; bars=ax.bar(labels,vals,color=colors)
ax.set_ylim(.94,.985); ax.set_ylabel("ROC-AUC"); ax.set_title("Complete branch-component analysis on DARWIN",weight="bold",color=NAVY); ax.grid(axis="y",alpha=.2)
mark_truncated_y_axis(ax); ax.text(.015,.955,"Truncated y-axis",transform=ax.transAxes,fontsize=8,color=GRAY,va="top",bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":1.5})
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+.001,f"{v:.3f}",ha="center",fontsize=9)
save(fig,"fig4_ablation.png")

# Figure 5: essential controls
perf=pd.read_csv(ROOT/"results/essential_controls/participant_level_performance.csv")
random_perf=perf[perf.model.str.startswith("random_partition_")].sort_values("roc_auc")
semantic=perf[perf.model=="no_global"].iloc[0]
comparison=perf.set_index("model").loc[["generic_tuned_stack","task_only","descriptor_only","no_global","ca_hitaf_full"]]
fig,axes=plt.subplots(1,3,figsize=(13.2,4.5),gridspec_kw={"width_ratios":[1,1,1.35]})
rng=np.random.default_rng(20261116)
for ax,metric,label,lim in [(axes[0],"roc_auc","Participant-level ROC-AUC",(.94,.986)),(axes[1],"accuracy","Participant-level accuracy",(.85,.93))]:
    jitter=rng.normal(0,.025,len(random_perf))
    ax.scatter(jitter,random_perf[metric],s=36,color=BLUE,alpha=.78,edgecolor="white",linewidth=.5,label="20 random partitions")
    ax.boxplot(random_perf[metric],positions=[0],widths=.22,showfliers=False,patch_artist=True,boxprops={"facecolor":"none","edgecolor":NAVY},medianprops={"color":NAVY,"linewidth":1.6},whiskerprops={"color":NAVY},capprops={"color":NAVY})
    ax.axhline(semantic[metric],color=TEAL,lw=2.4,label="Semantic TD-HiTAF")
    ax.set_xlim(-.3,.3); ax.set_ylim(*lim); ax.set_xticks([]); ax.set_ylabel(label); ax.grid(axis="y",alpha=.2)
    mark_truncated_y_axis(ax)
axes[0].legend(frameon=False,fontsize=8,loc="lower right")
names=["Generic\nstack","Task\nonly","Descriptor\nonly","TD-HiTAF","Full\nfusion"]
bars=axes[2].bar(names,comparison.roc_auc,color=[GRAY,"#6C8EAD",BLUE,TEAL,ORANGE])
axes[2].set_ylim(.93,.987); axes[2].set_ylabel("Participant-level ROC-AUC"); axes[2].grid(axis="y",alpha=.2)
mark_truncated_y_axis(axes[2])
for bar,value in zip(bars,comparison.roc_auc): axes[2].text(bar.get_x()+bar.get_width()/2,value+.0012,f"{value:.3f}",ha="center",fontsize=8)
axes[0].set_title("A  Random grouping control",loc="left",weight="bold",color=NAVY)
axes[1].set_title("B  Accuracy control",loc="left",weight="bold",color=NAVY)
axes[2].set_title("C  Structured and generic comparators",loc="left",weight="bold",color=NAVY)
fig.suptitle("Essential controls support the structured two-branch representation",fontsize=15,weight="bold",color=NAVY,y=1.02)
fig.tight_layout()
save(fig,"fig5_essential_controls.png")

# Figure 5: stability
ws=(pd.read_csv(ROOT/"results/td_hitaf_stability/weight_stability.csv")
    .sort_values(["selection_frequency","mean_abs_coefficient"],ascending=False)
    .head(12).sort_values(["selection_frequency","mean_abs_coefficient"],ascending=True))
fig,ax=plt.subplots(figsize=(9.5,6)); ax.barh(ws.feature.str.replace("descriptor_","",regex=False).str.replace("_"," ",regex=False),ws.selection_frequency,color=[TEAL if v>=.75 else BLUE for v in ws.selection_frequency])
ax.set_xlim(0,1); ax.set_xlabel("Selection frequency across 50 outer folds"); ax.set_title("Fusion-component stability",weight="bold",color=NAVY); ax.grid(axis="x",alpha=.2)
save(fig,"fig5_stability.png")

# Figure 6: protocol sensitivity
ps=pd.read_csv(ROOT/"results/protocol_sensitivity/summary.csv")
order=["holdout_70_30_honest","holdout_70_30_leaky","holdout_80_20_honest","holdout_80_20_leaky","cv5_honest","cv5_leaky","repeated_10x5_honest","split_shopping_100x_80_20"]
lab=["70/30 honest†","70/30 leaky†","80/20 honest†","80/20 leaky†","5-fold honest","5-fold leaky","10×5 honest","Best of 100 splits*"]
p=ps.set_index("protocol").loc[order]
fig,ax=plt.subplots(figsize=(11,5.4)); x=np.arange(len(order)); ax.plot(x,p.accuracy_mean,"o-",color=BLUE,lw=2,label="Accuracy"); ax.plot(x,p.roc_auc_mean,"s-",color=TEAL,lw=2,label="ROC-AUC")
ax.set_xticks(x,lab,rotation=30,ha="right"); ax.set_ylim(.65,1.02); ax.set_ylabel("Score"); ax.set_title("Sensitivity of a fixed heterogeneous stacking pipeline",weight="bold",color=NAVY); ax.grid(alpha=.2); ax.legend(frameon=False); ax.text(.98,.05,"†Single seed 42 split; *invalid best-of-100 selection",transform=ax.transAxes,ha="right",color=CORAL,fontsize=9)
save(fig,"fig6_protocol_sensitivity.png")

# Figure 7: external stress tests
ext=pd.read_csv(ROOT/"results/external_final/summary.csv")
datasets=["preti_full","preti_age82plus","preti_age_matched_1to1","inputlog_complete"]
names=["Preti full†","Preti age ≥82","Preti age-matched","Inputlog"]
fig,ax=plt.subplots(figsize=(10.5,5.3)); x=np.arange(4); w=.34
td=[ext[(ext.dataset==d)&(ext.model=="td_hitaf")].roc_auc_mean.iloc[0] for d in datasets]
lr=[ext[(ext.dataset==d)&(ext.model=="logistic_regression")].roc_auc_mean.iloc[0] for d in datasets]
ax.bar(x-w/2,td,w,label="TD-HiTAF",color=TEAL); ax.bar(x+w/2,lr,w,label="Logistic regression",color=BLUE)
ax.set_xticks(x,names); ax.set_ylim(.5,1.0); ax.set_ylabel("ROC-AUC"); ax.set_title("External reapplication reveals representation dependence",weight="bold",color=NAVY); ax.grid(axis="y",alpha=.2); ax.legend(frameon=False)
for i,(a,b) in enumerate(zip(td,lr)): ax.text(i-w/2,a+.008,f"{a:.3f}",ha="center",fontsize=8); ax.text(i+w/2,b+.008,f"{b:.3f}",ha="center",fontsize=8)
ax.text(.99,.03,"†Age-only AUC = 0.972; full-cohort estimates are confounded",transform=ax.transAxes,ha="right",color=CORAL,fontsize=9)
save(fig,"fig7_external_reapplication.png")

# Figure 8: calibration
cal=pd.read_csv(ROOT/"results/final_evidence/calibration_bins.csv")
fig,ax=plt.subplots(figsize=(6.5,6)); ax.plot([0,1],[0,1],"--",color=GRAY,label="Ideal")
for model,label,color in [("td_hitaf_fixed","TD-HiTAF",TEAL),("ca_hitaf_full","Full fusion",ORANGE),("random_forest_baseline","Random forest",GRAY)]:
    d=cal[cal.model==model]; ax.plot(d.mean_probability,d.observed_rate,"o-",label=label,color=color,lw=2,ms=4)
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed positive rate"); ax.set_title("Calibration on pooled outer-test predictions",weight="bold",color=NAVY); ax.grid(alpha=.2); ax.legend(frameon=False)
save(fig,"fig8_calibration.png")

print(f"Created figures in {OUT}")
