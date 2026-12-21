import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from src.data import FEATURES, TARGET, RANGES, load
from src.explain import linear_shap
from src.train import metrics, threshold_for

def test_cleaning_and_identifier_exclusion(tmp_path):
    base={f:RANGES[f][0] for f in FEATURES}
    d=pd.DataFrame([{**base,TARGET:0,"ID":1},{**base,TARGET:1,"ID":2},{**base,TARGET:1,"BMI":-9,"ID":3}])
    p=tmp_path/"test.csv";d.to_csv(p,index=False)
    clean,audit=load(p)
    assert len(clean)==2 and "ID" not in clean
    assert audit["excluded_invalid_or_missing"]==1

def test_exact_linear_attributions():
    x=pd.DataFrame({"a":[1,2,3,4,5,6],"b":[0,1,0,1,0,1]});y=[0,0,0,1,1,1]
    p=Pipeline([("scale",StandardScaler()),("model",LogisticRegression())]).fit(x,y)
    b,phi=linear_shap(p,x,x.mean())
    np.testing.assert_allclose(b+phi.sum(1),p.decision_function(x),atol=1e-10)
    assert phi.shape==x.shape

def test_threshold_and_metrics():
    y=[0,0,1,1];p=np.array([.1,.2,.7,.9])
    t=threshold_for(y,p)
    m=metrics(y,p,t)
    assert m["roc_auc"]==1 and m["sensitivity"]==1 and m["specificity"]==1
