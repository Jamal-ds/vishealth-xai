"""Comparable, signed encodings of the exact same model attribution values."""
import pandas as pd
import plotly.graph_objects as go

def ranked(profile, limit=12):
    return profile.sort_values("shap",key=abs,ascending=False).head(limit).sort_values("shap").copy()

def attribution_figure(profile, encoding, limit=12, annotate=True):
    d=ranked(profile,limit)
    colors=["#BA632B" if v>=0 else "#187D90" for v in d.shap]
    fig=go.Figure()
    if encoding=="Signed bars":
        fig.add_trace(go.Bar(x=d.shap,y=d.label,orientation="h",marker_color=colors,
                    text=[f"{v:+.2f}" for v in d.shap] if annotate else None,textposition="outside",
                    hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>"))
    elif encoding=="Lollipop":
        for label,v,c in zip(d.label,d.shap,colors):
            fig.add_trace(go.Scatter(x=[0,v],y=[label,label],mode="lines",line=dict(color=c,width=2),showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d.shap,y=d.label,mode="markers+text" if annotate else "markers",marker=dict(color=colors,size=11),
                    text=[f"{v:+.2f}" for v in d.shap] if annotate else None,
                    textposition=["middle right" if v>=0 else "middle left" for v in d.shap],
                    hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>",showlegend=False))
    else:
        raise ValueError("Unknown encoding")
    extent=max(abs(profile.shap).max()*1.35,.1)
    fig.add_vline(x=0,line_color="#888",line_dash="dash")
    fig.update_layout(height=420,margin=dict(l=10,r=35,t=25,b=35),xaxis_title="Signed contribution (log-odds)",
                      xaxis_range=[-extent,extent],yaxis_title="",yaxis=dict(categoryorder="array",categoryarray=d.label.tolist()))
    return fig

def answer_key(profile):
    d=ranked(profile)
    return str(d.loc[d.shap.idxmax(),"label"]),str(d.loc[d.shap.idxmin(),"label"])
