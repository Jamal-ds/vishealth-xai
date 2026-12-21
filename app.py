"""Interactive, aggregate-only visual research dashboard. Run: streamlit run app.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.data import FEATURES, LABELS
from src.extended_views import eda_view, robustness_view, compare_view
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
st.set_page_config(page_title="VisHealth-XAI | Survey analytics",page_icon="📊",layout="wide")
st.title("VisHealth-XAI")
st.caption("Interactive visual analytics of self-reported diabetes and prediabetes • CDC survey dataset")
st.info("Research demonstration only. This cross-sectional survey classification is not a diagnosis, future-risk forecast, or clinical decision tool.")
if not (OUT/"metrics.json").exists():
    st.error("Run python -m src.train first.")
    st.stop()
@st.cache_data
def read_csv(name):
    return pd.read_csv(OUT/name)
@st.cache_data
def read_metrics():
    return json.loads((OUT/"metrics.json").read_text())
m=read_metrics()
a,b,c,d=st.columns(4)
a.metric("Survey records",f"{m['dataset']['retained_rows']:,}")
b.metric("Positive label fraction",f"{m['label_fraction']['all']:.1%}")
c.metric("Held-out test records",f"{m['splits']['test']:,}")
d.metric("Selected model",m["selected_by_validation_auc"])
tabs=st.tabs(["Model evaluation","Explainability","Subgroup performance","Scenario attribution","Research notes","Exploratory data","Robustness","Visualization comparison"])
palette=["#008486","#D07547","#758BA0"]
with tabs[0]:
    st.subheader("Model comparison on the held-out test set")
    rows=[]
    for name,s in m["test"].items():
        rows.append({"Model":name,"ROC-AUC":s["roc_auc"],"Average precision":s["average_precision"],"Brier":s["brier"],
           "Sensitivity":s["sensitivity"],"Specificity":s["specificity"],"Threshold":s["threshold"]})
    st.dataframe(pd.DataFrame(rows).style.format({k:"{:.3f}" for k in rows[0] if k!="Model"}),hide_index=True,width="stretch")
    curve=read_csv("curves.csv")
    kind=st.radio("Curve",["ROC","PR","Calibration"],horizontal=True)
    axis={"ROC":("False positive rate","True positive rate"),"PR":("Recall","Precision"),"Calibration":("Mean predicted probability","Observed label fraction")}
    subset=curve[curve.kind==kind]
    if kind=="PR": subset=subset[subset.model!="Prevalence baseline"]
    fig=px.line(subset,markers=kind=="Calibration",x="x",y="y",color="model",color_discrete_sequence=palette,labels={"x":axis[kind][0],"y":axis[kind][1],"model":"Model"})
    if kind in ("ROC","Calibration"): fig.add_shape(type="line",x0=0,x1=1,y0=0,y1=1,line=dict(dash="dot",color="gray"))
    else: fig.add_hline(y=m["label_fraction"]["test"],line_dash="dot",line_color="gray")
    fig.update_layout(legend=dict(orientation="h",y=-.2));fig.update_xaxes(range=[0,1]);fig.update_yaxes(range=[0,1.02])
    st.plotly_chart(fig,width="stretch")
    model=st.selectbox("Confusion matrix",list(m["test"]))
    s=m["test"][model]
    fig=go.Figure(go.Heatmap(z=[[s["tn"],s["fp"]],[s["fn"],s["tp"]]],x=["Predicted negative","Predicted positive"],y=["Observed negative","Observed positive"],texttemplate="%{z:,}",colorscale="Teal",showscale=False))
    fig.update_yaxes(autorange="reversed");st.plotly_chart(fig,width="stretch")
    st.caption("Thresholds chosen from validation data via Youden's J, except the baseline at 0.5. The test set was not used to select the model or threshold.")
    st.write(f"Bootstrap ROC-AUC interval for {model}: {s['auc_ci95'][0]:.3f}–{s['auc_ci95'][1]:.3f} (95%, row resampling).")
with tabs[1]:
    st.subheader("Global feature contribution")
    g=read_csv("global_shap.csv")
    n=st.slider("Features displayed",5,len(g),12)
    st.plotly_chart(px.bar(g.head(n).iloc[::-1],x="mean_abs_shap",y="label",orientation="h",color_discrete_sequence=[palette[0]],labels={"mean_abs_shap":"Mean |SHAP| (log-odds)","label":"Survey feature"}),width="stretch")
    st.caption("Exact interventional linear SHAP for the logistic regression model, with the training mean as background. Not a causal or conditional effect.")
    f=st.selectbox("Explore contribution by feature",FEATURES,format_func=lambda x:LABELS[x])
    dep=read_csv("dependence.csv");dep=dep[dep.feature==f].copy()
    if f!="BMI": dep=dep.assign(sortkey=pd.to_numeric(dep.category)).sort_values("sortkey")
    st.plotly_chart(px.bar(dep,x="category",y="mean_shap",hover_data=["n","positive_fraction"],labels={"category":LABELS[f],"mean_shap":"Mean SHAP (log-odds)"},color="mean_shap",color_continuous_scale="RdBu",color_continuous_midpoint=0),width="stretch")
    st.subheader("Permutation importance • selected model")
    perm=read_csv("permutation.csv").head(12).iloc[::-1]
    st.plotly_chart(px.bar(perm,x="auc_decrease",y="label",orientation="h",error_x="sd",labels={"auc_decrease":"AUC decrease (5 repeats)","label":"Survey feature"}),width="stretch")
    st.caption("Permutation importance and SHAP explain different quantities and may rank features differently.")
with tabs[2]:
    st.subheader("Descriptive subgroup audit")
    g=read_csv("subgroups.csv")
    f=st.selectbox("Group variable",["Age","Sex","Income"],format_func=lambda x:LABELS[x])
    g=g[g.feature==f].copy();g["Group"]=g.group.astype(str)
    fig=px.line(g,x="Group",y=["sensitivity","specificity"],markers=True,hover_data=["n","label_fraction"],labels={"value":"Rate","variable":"Metric"})
    fig.update_yaxes(range=[0,1]);st.plotly_chart(fig,width="stretch")
    st.dataframe(g[["Group","n","label_fraction","roc_auc","sensitivity","specificity","brier"]],hide_index=True)
    st.caption("Age: 1=18–24 to 13=80+; sex: 0=female, 1=male (survey coding); income: ordinal 1–8. Unweighted descriptive estimates, not a fairness certification.")
with tabs[3]:
    st.subheader("Compare fictional profiles")
    st.caption("Two constructed examples illustrate attribution direction. They do not represent actual respondents or provide personal medical assessment.")
    if not (OUT/"scenarios.csv").exists():
        st.warning("Scenario results not available.")
    else:
        scen=read_csv("scenarios.csv")
        name=st.radio("Fictional profile",scen.profile.unique().tolist(),horizontal=True)
        x=scen[scen.profile==name].sort_values("shap",key=abs).tail(12).sort_values("shap")
        fig=px.bar(x,y="label",x="shap",orientation="h",color=x.shap>0,color_discrete_map={True:palette[1],False:palette[0]},labels={"shap":"Contribution (log-odds)","label":"Feature","color":"Positive contribution"},hover_data=["value"])
        st.plotly_chart(fig,width="stretch")
        st.caption("Positive contributions raise model log-odds relative to the mean training background; negative ones lower them. Only the 12 largest absolute contributions are shown.")
        if (OUT/"lime.csv").exists():
            lime=read_csv("lime.csv");lime=lime[lime.profile==name].sort_values("weight")
            st.subheader("LIME local surrogate")
            st.plotly_chart(px.bar(lime,x="weight",y="condition",orientation="h",labels={"weight":"Local surrogate weight","condition":"Condition"}),width="stretch")
            st.caption(f"Local weighted R²: {lime.local_r2.iloc[0]:.3f}. LIME weights use a probability surrogate, not SHAP log-odds units; magnitude comparisons are invalid.")
with tabs[4]:
    st.markdown("""### Research question
How do complementary visualizations reveal model performance, attribution direction and subgroup differences?

### Methods and caveats
- Stratified 60/20/20 training, validation and held-out test partitions.
- ID excluded; invalid or missing records excluded; identical survey response patterns retained.
- Label is concurrent self-reported diabetes or prediabetes, not future incidence.
- Survey weights and geography are absent; population-level estimates and external validation are out of scope.
- Correlated variables and treatment-related behaviour may distort explanations.
- No causal interpretation, clinical use, human-subject study or external validation.
- Data source: [UCI CDC Diabetes Health Indicators, dataset 891](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators).
""")
    st.json(m["dataset"])

with tabs[5]:
    eda_view(OUT)
with tabs[6]:
    robustness_view(OUT)
with tabs[7]:
    compare_view(OUT)
