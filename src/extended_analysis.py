"""Reproduction, exploratory analysis and feature-pattern grouped robustness check."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import ROOT, FEATURES, LABELS, TARGET, load, download

SEED = 42
OUT = ROOT / "outputs"

def summarize(y, p, threshold):
    tn,fp,fn,tp = confusion_matrix(y, p>=threshold, labels=[0,1]).ravel()
    return dict(roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),
                brier=float(brier_score_loss(y,p)),sensitivity=float(tp/(tp+fn)),
                specificity=float(tn/(tn+fp)),threshold=float(threshold))

def select_threshold(y,p):
    fpr,tpr,t=roc_curve(y,p)
    finite=np.isfinite(t)
    return float(t[finite][np.argmax((tpr-fpr)[finite])])

def model_factory():
    return {"Logistic regression": make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED)),
            "Gradient boosting": HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1,random_state=SEED)}

def evaluate_split(X,y,indices):
    train, val, test=indices
    result={}
    for name,model in model_factory().items():
        model.fit(X.iloc[train],y.iloc[train])
        threshold=select_threshold(y.iloc[val],model.predict_proba(X.iloc[val])[:,1])
        p=model.predict_proba(X.iloc[test])[:,1]
        result[name]=summarize(y.iloc[test],p,threshold)
    return result

def overlap(groups,indices):
    a,b,c=[set(groups[i]) for i in indices]
    return dict(train_validation=len(a&b),train_test=len(a&c),validation_test=len(b&c),
                test_rows_with_train_pattern=int(np.isin(groups[indices[2]],list(a)).sum()))

def grouped_indices(X, groups):
    dev,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,groups=groups))
    train_i,val_i=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED).split(X.iloc[dev],groups=groups[dev]))
    return dev[train_i],dev[val_i],test

def row_indices(y):
    dev,test=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED)
    train,val=train_test_split(dev,test_size=.25,stratify=y.iloc[dev],random_state=SEED)
    return train,val,test

def eda(df):
    aggregates=[]
    for f in FEATURES:
        s=df[f]
        categories=pd.cut(s,[0,18.5,25,30,35,40,100],include_lowest=True) if f=="BMI" else s
        for c,g in df.groupby(categories,observed=True):
            if len(g)<30: continue
            n=len(g);k=int(g[TARGET].sum());p=k/n
            # Wilson interval assumes independent observations; not a weighted population interval.
            z=1.96; den=1+z*z/n; mid=(p+z*z/(2*n))/den
            h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
            aggregates.append(dict(feature=f,category=str(c),n=n,positive=k,fraction=p,lower=max(0,mid-h),upper=min(1,mid+h)))
    pd.DataFrame(aggregates).to_csv(OUT/"eda_groups.csv",index=False)
    corr=df[FEATURES+[TARGET]].corr(method="spearman")
    corr.to_csv(OUT/"eda_spearman.csv")
    desc=df[FEATURES+[TARGET]].describe().T
    desc.to_csv(OUT/"eda_summary.csv")
    g=pd.DataFrame(aggregates)
    age=g[g.feature=="Age"]
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    axs[0].bar(age.category,age.n,color="#247b91");axs[0].set(title="Survey records by age category",xlabel="Age category",ylabel="Records")
    axs[1].errorbar(age.category,age.fraction,yerr=[age.fraction-age.lower,age.upper-age.fraction],fmt="o-",color="#b95f2d",capsize=3)
    axs[1].set(title="Positive label fraction by age",xlabel="Age category",ylabel="Observed fraction",ylim=(0,.4))
    fig.savefig(OUT/"eda_age.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,9),layout="constrained")
    im=ax.imshow(corr,cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=8)
    ax.set_yticks(range(len(corr)),corr.columns,fontsize=8)
    fig.colorbar(im,ax=ax,label="Spearman rank correlation")
    ax.set_title("Survey feature associations (descriptive)")
    fig.savefig(OUT/"eda_correlation.png",dpi=160);plt.close(fig)

def main():
    df,audit=load(download(ROOT/"data/diabetes.csv"))
    X,y=df[FEATURES],df[TARGET]
    eda(df)
    # Group on features only, not target. Identical profiles cannot cross partitions.
    groups=pd.util.hash_pandas_object(X,index=False).to_numpy()
    result={"dataset":audit,"unique_feature_patterns":int(np.unique(groups).size),"seed":SEED,"splits":{}}
    original=json.loads((OUT/"metrics.json").read_text())
    for mode,inds in [("row_stratified",row_indices(y)),("feature_grouped",grouped_indices(X,groups))]:
        print("Re-evaluating",mode,flush=True)
        ol=overlap(groups,inds)
        if mode=="feature_grouped": assert not any(ol.values()),ol
        metrics=evaluate_split(X,y,inds)
        result["splits"][mode]={"sizes":[len(i) for i in inds],"positive_fractions":[float(y.iloc[i].mean()) for i in inds],
                               "pattern_overlap":ol,"metrics":metrics}
    comparison=[]
    for name,m in result["splits"]["row_stratified"]["metrics"].items():
        for metric,value in m.items():
            comparison.append(dict(model=name,metric=metric,original=original["test"][name][metric],rerun=value,
                                   absolute_difference=abs(original["test"][name][metric]-value)))
    pd.DataFrame(comparison).to_csv(OUT/"reproduction.csv",index=False)
    result["max_reproduction_difference"]=max(r["absolute_difference"] for r in comparison)
    rows=[]
    for mode,s in result["splits"].items():
        for name,m in s["metrics"].items(): rows.append(dict(split=mode,model=name,**m))
    pd.DataFrame(rows).to_csv(OUT/"robustness.csv",index=False)
    (OUT/"extended_metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
