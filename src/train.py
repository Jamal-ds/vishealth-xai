"""Reproduce all results; train/validation/test split with no test tuning."""
import argparse, json, platform, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,
    balanced_accuracy_score,confusion_matrix,roc_curve,precision_recall_curve,
    accuracy_score,precision_score,recall_score,f1_score)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import ROOT, FEATURES, TARGET, LABELS, download, load
from src.explain import linear_shap

SEED=42
def threshold_for(y,p):
    fpr,tpr,thresholds=roc_curve(y,p)
    finite=np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr-fpr)[finite])])

def metrics(y,p,threshold):
    pred=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"roc_auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),
        "brier":brier_score_loss(y,p),"balanced_accuracy":balanced_accuracy_score(y,pred),
        "accuracy":accuracy_score(y,pred),"sensitivity":recall_score(y,pred,zero_division=0),
        "specificity":tn/(tn+fp),"precision":precision_score(y,pred,zero_division=0),
        "f1":f1_score(y,pred,zero_division=0),"threshold":threshold,
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
def bootstrap_auc(y,p,n=200):
    rng=np.random.default_rng(SEED)
    y=np.asarray(y); p=np.asarray(p)
    scores=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        if np.unique(y[i]).size==2: scores.append(roc_auc_score(y[i],p[i]))
    return np.quantile(scores,[.025,.975]).tolist()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"data/diabetes.csv")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs")
    parser.add_argument("--bootstrap",type=int,default=200)
    args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    df,audit=load(download(args.data))
    X,y=df[FEATURES],df[TARGET]
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    Xtrain,Xval,ytrain,yval=train_test_split(Xdev,ydev,test_size=.25,stratify=ydev,random_state=SEED)
    models={"Prevalence baseline":DummyClassifier(strategy="prior"),
      "Logistic regression":Pipeline([("scale",StandardScaler()),("model",LogisticRegression(max_iter=1000,random_state=SEED))]),
      "Gradient boosting":HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1,random_state=SEED)}
    scores={}; probabilities={}; validation={}
    for name,model in models.items():
        print("Training",name,flush=True)
        model.fit(Xtrain,ytrain)
        pv=model.predict_proba(Xval)[:,1]
        threshold=.5 if name=="Prevalence baseline" else threshold_for(yval,pv)
        validation[name]=metrics(yval,pv,threshold)
        pt=model.predict_proba(Xtest)[:,1];probabilities[name]=pt
        scores[name]=metrics(ytest,pt,threshold)
        scores[name]["auc_ci95"]=bootstrap_auc(ytest,pt,args.bootstrap)
    selected=max([n for n in models if n!="Prevalence baseline"],key=lambda n:validation[n]["roc_auc"])
    logistic=models["Logistic regression"]; mean=Xtrain.mean().to_numpy()
    base,phi=linear_shap(logistic,Xtest,mean)
    err=float(np.max(np.abs(base+phi.sum(1)-logistic.decision_function(Xtest))))
    if err>1e-8: raise RuntimeError("SHAP additivity check failed")
    global_phi=pd.DataFrame({"feature":FEATURES,"label":[LABELS[f] for f in FEATURES],
     "mean_abs_shap":np.abs(phi).mean(axis=0),"mean_signed_shap":phi.mean(axis=0)}).sort_values("mean_abs_shap",ascending=False)
    global_phi.to_csv(out/"global_shap.csv",index=False)
    # For interactive exploration publish aggregate bin means only, no respondent-level data.
    dep=[]
    for j,f in enumerate(FEATURES):
        value=Xtest[f]
        bins=pd.cut(value,bins=[0,18.5,25,30,35,40,100],include_lowest=True) if f=="BMI" else value
        for group,idx in Xtest.groupby(bins,observed=True).indices.items():
            if len(idx)>=30:
                dep.append({"feature":f,"category":str(group),"n":len(idx),"mean_shap":float(phi[idx,j].mean()),
                    "positive_fraction":float(ytest.iloc[idx].mean())})
    pd.DataFrame(dep).to_csv(out/"dependence.csv",index=False)
    subgroup=[]
    for f in ["Sex","Age","Income"]:
        for group,idx in Xtest.groupby(f).indices.items():
            ys=ytest.iloc[idx]; pp=probabilities[selected][idx]
            if len(idx)<50 or ys.nunique()<2: continue
            subgroup.append({"feature":f,"group":int(group),"n":len(idx),"label_fraction":float(ys.mean()),
                **metrics(ys,pp,scores[selected]["threshold"])})
    pd.DataFrame(subgroup).to_csv(out/"subgroups.csv",index=False)
    curves=[]
    for name,p in probabilities.items():
        fpr,tpr,_=roc_curve(ytest,p,drop_intermediate=False)
        precision,recall,_=precision_recall_curve(ytest,p)
        cmean,cobs=calibration_curve(ytest,p,n_bins=10,strategy="quantile")
        # sklearn returns observed fraction first, mean probability second.
        for kind,xx,yy in [("ROC",fpr,tpr),("PR",recall,precision),("Calibration",cobs,cmean)]:
            i=np.unique(np.linspace(0,len(xx)-1,min(500,len(xx))).astype(int))
            curves.extend({"model":name,"kind":kind,"x":float(xx[j]),"y":float(yy[j])} for j in i)
    pd.DataFrame(curves).to_csv(out/"curves.csv",index=False)
    sample=Xtest.sample(n=min(10000,len(Xtest)),random_state=SEED)
    perm=permutation_importance(models[selected],sample,ytest.loc[sample.index],scoring="roc_auc",n_repeats=5,random_state=SEED,n_jobs=1)
    pd.DataFrame({"feature":FEATURES,"label":[LABELS[f] for f in FEATURES],"auc_decrease":perm.importances_mean,"sd":perm.importances_std}).sort_values("auc_decrease",ascending=False).to_csv(out/"permutation.csv",index=False)
    # Save trained logistic model and training reference statistics for scenario analysis.
    joblib.dump({"model":logistic,"background_mean":mean,"median":Xtrain.median().to_dict(),
       "features":FEATURES,"base":base},out/"logistic.joblib")
    report={"dataset":audit,"label":"self-reported diabetes or prediabetes",
        "splits":{"train":len(Xtrain),"validation":len(Xval),"test":len(Xtest)},
        "label_fraction":{"all":float(y.mean()),"train":float(ytrain.mean()),"test":float(ytest.mean())},
        "validation":validation,"test":scores,"selected_by_validation_auc":selected,
        "explanation_model":"Logistic regression","shap_max_additivity_error":err,
        "seed":SEED,"bootstrap_replicates":args.bootstrap,"versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__}}
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    make_figures(out,report)
    print(json.dumps(report,indent=2),flush=True)

def make_figures(out,report):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","figure.facecolor":"white"})
    colors=["#8494a6","#007e80","#d37643"]
    curves=pd.read_csv(out/"curves.csv")
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,kind,xlabel,ylabel in zip(axs,["ROC","PR","Calibration"],
        ["False positive rate","Recall","Mean predicted probability"],["True positive rate","Precision","Observed label fraction"]):
        for (name,g),color in zip(curves[curves.kind==kind].groupby("model",sort=False),colors):
            if kind=="PR" and name=="Prevalence baseline": continue
            ax.plot(g.x,g.y,label=name,color=color,lw=2,marker="o" if kind=="Calibration" else None,markersize=3)
        if kind in ["ROC","Calibration"]: ax.plot([0,1],[0,1],ls="--",color="#bbb")
        else: ax.axhline(report["label_fraction"]["test"],ls="--",color="#bbb")
        ax.set(title=kind,xlabel=xlabel,ylabel=ylabel,xlim=(0,1),ylim=(0,1.02));ax.grid(alpha=.15)
    axs[0].legend(fontsize=8,loc="lower right")
    fig.savefig(out/"model_curves.png",dpi=160);plt.close(fig)
    g=pd.read_csv(out/"global_shap.csv").head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    ax.barh(g.label,g.mean_abs_shap,color="#007e80");ax.set(title="Global feature attribution • logistic regression",xlabel="Mean absolute SHAP contribution (log-odds)")
    ax.grid(axis="x",alpha=.15);fig.savefig(out/"global_shap.png",dpi=160);plt.close(fig)
    g=pd.read_csv(out/"subgroups.csv");g=g[g.feature=="Age"]
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    ax.plot(g.group,g.sensitivity,marker="o",label="Sensitivity",color="#007e80")
    ax.plot(g.group,g.specificity,marker="o",label="Specificity",color="#d37643")
    ax.set(title="Threshold performance across age categories",xlabel="Survey age category (1 = 18–24, 13 = 80+)",ylabel="Rate",ylim=(0,1),xticks=range(1,14));ax.legend();ax.grid(alpha=.15)
    fig.savefig(out/"age_subgroups.png",dpi=160);plt.close(fig)
if __name__=="__main__":main()
