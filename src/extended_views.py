"""Interactive exploratory and robustness views for the research dashboard."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data import FEATURES,LABELS
from src.visual_compare import attribution_figure

def eda_view(out):
    st.subheader("Explore observed survey patterns")
    st.caption("Descriptive, unweighted survey fractions. Error bars are row-based Wilson intervals, not population estimates.")
    if not (out/"eda_groups.csv").exists():
        st.warning("Run python -m src.extended_analysis.");return
    feature=st.selectbox("Survey characteristic",FEATURES,index=18,format_func=lambda f:LABELS[f],key="eda_feature")
    d=pd.read_csv(out/"eda_groups.csv")
    d=d[d.feature==feature].copy()
    if feature!="BMI": d=d.assign(order=pd.to_numeric(d.category)).sort_values("order")
    d["category"]=d.category.astype(str);d["hi"]=d.upper-d.fraction;d["lo"]=d.fraction-d.lower
    a,b=st.columns(2)
    with a:
        fig=px.bar(d,x="category",y="n",labels={"n":"Survey records","category":LABELS[feature]})
        st.plotly_chart(fig,width="stretch")
    with b:
        fig=px.scatter(d,x="category",y="fraction",error_y="hi",error_y_minus="lo",size="n",
                       hover_data=["positive","n"],labels={"fraction":"Positive label fraction","category":LABELS[feature]})
        fig.update_yaxes(range=[0,1],tickformat=".0%")
        st.plotly_chart(fig,width="stretch")
    st.subheader("Rank correlation matrix")
    corr=pd.read_csv(out/"eda_spearman.csv",index_col=0)
    extent=st.radio("Matrix scope",["All features","Selected feature and outcome"],horizontal=True)
    if extent!="All features": corr=corr.loc[[feature,"Diabetes_binary"],:]
    fig=px.imshow(corr,color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
    fig.update_layout(height=620 if extent=="All features" else 220)
    st.plotly_chart(fig,width="stretch")
    st.caption("Correlations do not establish causality; ordinal codes are treated as ranked values.")

def robustness_view(out):
    st.subheader("Reproduction and grouped-split sensitivity")
    if not (out/"extended_metrics.json").exists():
        st.warning("Run python -m src.extended_analysis.");return
    r=json.loads((out/"extended_metrics.json").read_text())
    a,b,c=st.columns(3)
    a.metric("Unique feature patterns",f"{r['unique_feature_patterns']:,}")
    b.metric("Original test rows sharing a training pattern",f"{r['splits']['row_stratified']['pattern_overlap']['test_rows_with_train_pattern']:,}")
    c.metric("Grouped test rows sharing a training pattern",r['splits']['feature_grouped']['pattern_overlap']['test_rows_with_train_pattern'])
    st.caption(f"Largest absolute difference between recorded and independently reimplemented row-split metrics: {r['max_reproduction_difference']:.3g}.")
    d=pd.read_csv(out/"robustness.csv")
    metric=st.selectbox("Performance measurement",["roc_auc","average_precision","brier","sensitivity","specificity"])
    fig=px.bar(d,x="model",y=metric,color="split",barmode="group",text_auto=".3f",labels={"split":"Partition design"})
    fig.update_yaxes(range=[0,1]);st.plotly_chart(fig,width="stretch")
    st.dataframe(pd.DataFrame([{"Partition design":k,"Train":v["sizes"][0],"Validation":v["sizes"][1],"Test":v["sizes"][2],"Test positive fraction":v["positive_fractions"][2]} for k,v in r["splits"].items()]),hide_index=True)
    st.caption("Feature-group split is a sensitivity analysis, not external validation. Group sizes and class prevalence may differ.")

def compare_view(out):
    st.subheader("Compare visual encodings of the same SHAP values")
    d=pd.read_csv(out/"scenarios.csv")
    p=st.selectbox("Hypothetical profile",d.profile.unique(),key="compare_profile")
    g=d[d.profile==p]
    labels=st.checkbox("Show numerical labels",value=True)
    cols=st.columns(2)
    for col,encoding in zip(cols,["Signed bars","Lollipop"]):
        with col:
            st.markdown(f"**{encoding}**")
            st.plotly_chart(attribution_figure(g,encoding,annotate=labels),width="stretch",key=encoding)
    st.info("Both encodings use the same feature order, shared symmetric scale and signed values. No evidence of user preference or improved understanding is claimed.")
    st.markdown("**Comparison criteria:** position relative to zero, signed magnitude, rank comparison, label readability and redundant numerical cues.")
