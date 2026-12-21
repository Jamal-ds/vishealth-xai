"""Generate explanations for two fictional survey profiles, not real respondents."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from scipy.special import expit
from lime.lime_tabular import LimeTabularExplainer
import joblib
from src.data import ROOT, FEATURES, LABELS, TARGET, load, download
from src.explain import linear_shap

def main():
    data,_=load(download(ROOT/"data/diabetes.csv"))
    out=ROOT/"outputs"
    artifact=joblib.load(out/"logistic.joblib") # Only load your locally trained artifact.
    model=artifact["model"];mean=artifact["background_mean"]
    dev,_,ydev,_=train_test_split(data[FEATURES],data[TARGET],test_size=.2,stratify=data[TARGET],random_state=42)
    train,_,_,_=train_test_split(dev,ydev,test_size=.25,stratify=ydev,random_state=42)
    reference=train.sample(n=5000,random_state=42)
    categorical=[i for i,f in enumerate(FEATURES) if f not in ("BMI","MentHlth","PhysHlth")]
    explainer=LimeTabularExplainer(reference.to_numpy(),feature_names=FEATURES,
        categorical_features=categorical,class_names=["Negative","Positive"],random_state=42,discretize_continuous=True)
    def predict(arr):
        return model.predict_proba(pd.DataFrame(arr,columns=FEATURES))
    scenarios={
        "Fictional profile A":{"Age":4,"BMI":24,"HighBP":0,"HighChol":0,"GenHlth":2,"DiffWalk":0,"PhysActivity":1,"Stroke":0,"HeartDiseaseorAttack":0},
        "Fictional profile B":{"Age":10,"BMI":34,"HighBP":1,"HighChol":1,"GenHlth":4,"DiffWalk":1,"PhysActivity":0,"Stroke":0,"HeartDiseaseorAttack":1}}
    rows=[];local=[]
    for name,changes in scenarios.items():
        values={**artifact["median"],**changes}
        x=pd.DataFrame([values],columns=FEATURES)
        base,phi=linear_shap(model,x,mean)
        assert np.allclose(expit(base+phi.sum()),predict(x.to_numpy())[0,1])
        for f,v,p in zip(FEATURES,x.iloc[0],phi[0]):
            rows.append({"profile":name,"feature":f,"label":LABELS[f],"value":v,"shap":p})
        e=explainer.explain_instance(x.to_numpy()[0],predict,labels=(1,),num_features=10,num_samples=5000)
        local.extend({"profile":name,"condition":condition,"weight":weight,"local_r2":float(e.score)} for condition,weight in e.as_list(label=1))
    pd.DataFrame(rows).to_csv(out/"scenarios.csv",index=False)
    pd.DataFrame(local).to_csv(out/"lime.csv",index=False)

if __name__=="__main__":main()
