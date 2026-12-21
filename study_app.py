"""Local pilot tool for a proposed human-centred comparison. No automatic data transmission."""
import time, csv, io, secrets
from pathlib import Path
import pandas as pd
import streamlit as st
from src.visual_compare import attribution_figure, answer_key, ranked

st.set_page_config(page_title="Visualization comparison pilot",layout="wide")
st.title("Visualization comprehension pilot")
st.caption("Research protocol demonstration • not a clinical study")
st.warning("Do not recruit or collect participant data until applicable ethics and consent requirements are satisfied. This local pilot stores responses in this browser session only; download is optional.")
if not st.checkbox("I understand this is a voluntary demonstration using hypothetical profiles; no health or identifying information is requested."):
    st.stop()
d=pd.read_csv(Path(__file__).resolve().parent/"outputs/scenarios.csv")
profiles=list(d.profile.unique())
if "pilot_order" not in st.session_state:
    assignment=secrets.randbelow(4)
    enc=["Signed bars","Lollipop"] if assignment%2==0 else ["Lollipop","Signed bars"]
    p=profiles if assignment<2 else profiles[::-1]
    st.session_state.update(pilot_order=list(zip(enc,p)),pilot_rows=[],pilot_id=secrets.token_hex(5),pilot_start=None)
i=len(st.session_state.pilot_rows)
if i>=2:
    st.success("Both demonstration tasks are complete.")
    st.dataframe(pd.DataFrame(st.session_state.pilot_rows),hide_index=True)
    st.download_button("Export this session's anonymous responses",pd.DataFrame(st.session_state.pilot_rows).to_csv(index=False),"pilot_responses.csv","text/csv")
    if st.button("Clear responses and restart"):
        for k in ["pilot_order","pilot_rows","pilot_id","pilot_start"]: st.session_state.pop(k,None)
        st.rerun()
    st.stop()
encoding,profile=st.session_state.pilot_order[i]
st.subheader(f"Task {i+1} of 2 • {encoding}")
if st.session_state.pilot_start is None:
    if st.button("Start task"):
        st.session_state.pilot_start=time.monotonic();st.rerun()
    st.stop()
g=d[d.profile==profile]
st.plotly_chart(attribution_figure(g,encoding),width="stretch")
choices=["Select an answer"]+sorted(ranked(g).label.tolist())
with st.form(f"trial_{i}"):
    pos=st.selectbox("Which feature has the largest positive contribution?",choices)
    neg=st.selectbox("Which feature has the most negative contribution?",choices)
    meaning=st.radio("Does a positive SHAP contribution prove that the feature caused the disease?",["Select an answer","Yes","No"])
    confidence=st.slider("Confidence in your answers",1,5,3)
    if st.form_submit_button("Submit answers"):
        if "Select an answer" in (pos,neg,meaning): st.error("Please answer all questions.")
        else:
            a,b=answer_key(g)
            st.session_state.pilot_rows.append(dict(session_id=st.session_state.pilot_id,trial=i+1,encoding=encoding,profile=profile,
                    positive_correct=int(pos==a),negative_correct=int(neg==b),causation_correct=int(meaning=="No"),
                    confidence=confidence,seconds=round(time.monotonic()-st.session_state.pilot_start,2)))
            st.session_state.pilot_start=None
            st.rerun()
