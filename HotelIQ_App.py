"""Executive HotelIQ historical research prototype. Launch with Streamlit."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from risk_engine import ACTIONS, predict_booking, scenario

P = Path(__file__).resolve().parent
PAGES = ["Executive Overview", "Data Quality Center", "Cancellation Intelligence",
         "AI Model Performance", "Booking Risk Predictor", "Risk & Action Center",
         "Revenue Protection Simulator", "AI Governance"]
st.set_page_config(page_title="HotelIQ", page_icon="🏨", layout="wide")
st.markdown("""<style>
h1,h2,h3 {color:#294438}
[data-testid="stMetric"] {border:1px solid #DCD2BD;border-top:3px solid #AA8B50;
 padding:14px;border-radius:7px;background:#FFFFFF}
[data-testid="stSidebar"] {border-right:1px solid #DCD2BD}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load():
    return (json.loads((P / "results.json").read_text()),
            json.loads((P / "supplemental_results.json").read_text()),
            pd.read_csv(P / "hotels_cleaned.csv"), pd.read_csv(P / "scored_test.csv", float_precision="round_trip"))

@st.cache_resource
def load_model():
    # Only load this locally generated, trusted project artifact.
    return joblib.load(P / "model.joblib")

def eur(v):
    return f"€{v:,.0f}"

r, extra, d, scored = load()
st.sidebar.markdown("## HotelIQ")
st.sidebar.caption("Revenue intelligence")
page = st.sidebar.radio("Navigation", PAGES)
st.sidebar.divider()
st.sidebar.caption("Academic research prototype · Portugal · 2015–2017")
st.title(page)
st.caption("HotelIQ · Historical bookings, not live hotel operations")
a = d.loc[(d.guests > 0) & (d.adr >= 0)]

if page == PAGES[0]:
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Source bookings", f"{r['raw_count']:,}")
    c2.metric("Source cancellation rate", f"{r['raw_rate']:.2%}")
    c3.metric("Eligible bookings", f"{r['analysis_count']:,}")
    c4.metric("Eligible cancellation rate", f"{r['clean_rate']:.2%}")
    c1,c2,c3 = st.columns(3)
    c1.metric("Gross booked value", eur(r["value"]))
    c2.metric("Canceled booked value", eur(r["canceled_value"]))
    c3.metric("FRCI (test, top 10%)", f"{r['frci']:.2%}")
    st.caption("Booking value = ADR × nights. Values are gross proxies, not realized losses.")
    l,rr=st.columns(2)
    l.image(str(P/"hotel.png"))
    rr.image(str(P/"coverage.png"))
    st.info("At 10% targeting capacity, hybrid ranking captured 38.48% of observed canceled booking value on the historical holdout.")

elif page == PAGES[1]:
    c1,c2,c3=st.columns(3)
    c1.metric("Identical rows retained",f"{r['duplicates']:,}")
    c2.metric("Zero-guest records",f"{r['no_guests']:,}")
    c3.metric("Negative ADR records",f"{r['negative_adr']:,}")
    q=pd.DataFrame({"Missing records":r["missing"]})
    q["Share (%)"]=100*q["Missing records"]/r["raw_count"]
    st.dataframe(q.sort_values("Missing records",ascending=False))
    st.write(f"Raw: {r['raw_rate']:.2%} · Eligible: {r['clean_rate']:.2%} · Exact-row deduplicated sensitivity: {r['dedup_rate']:.2%}")
    st.caption("Identical rows are retained because there is no unique booking identifier. Zero-guest and negative-ADR rows are excluded from analysis.")

elif page == PAGES[2]:
    st.image(str(P/"eda_distribution.png"))
    st.image(str(P/"eda_patterns.png"))
    l,rr=st.columns(2)
    l.image(str(P/"hotel.png"))
    rr.image(str(P/"distribution_channel.png"))
    st.subheader("Hypothesis testing")
    st.dataframe(pd.DataFrame(r["stats"]).T)
    st.caption("Associations, not causal effects. Displayed numerical zero p-values are underflow (report p < .001).")
    st.subheader("Adjusted logistic regression")
    st.dataframe(pd.DataFrame(extra["logit"]))
    st.caption("Exploratory adjusted odds ratios and conventional confidence intervals; not the predictive model.")

elif page == PAGES[3]:
    model=r["models"][r["best"]]
    c1,c2,c3,c4=st.columns(4)
    c1.metric("ROC-AUC",f"{model['auc']:.3f}")
    c2.metric("F1",f"{model['f1']:.3f}")
    c3.metric("Recall",f"{model['recall']:.1%}")
    c4.metric("Brier score",f"{model['brier']:.3f}")
    st.write("Selected:",r["best"],"· lowest validation Brier score")
    st.dataframe(pd.DataFrame(r["models"]).T.drop(columns=["params","confusion"]))
    st.image(str(P/"model_checks.png"))
    st.subheader("Hotel-level performance diagnostic")
    st.dataframe(pd.DataFrame(extra["subgroup"]))
    st.caption("Grouped holdout; calibration and model selection share validation data. Hotel-level comparison is not a comprehensive fairness audit.")

elif page == PAGES[4]:
    st.write("Enter booking attributes to estimate cancellation probability and assign an operational review priority.")
    model=load_model()
    booking, baseline = {}, {}
    discrete = {"lead_time","nights","guests","is_repeated_guest","previous_cancellations","previous_bookings_not_canceled"}
    with st.form("booking_form"):
        cols=st.columns(3)
        for i,c in enumerate(r["features"]):
            with cols[i%3]:
                if a[c].dtype=="object":
                    options=sorted(a[c].dropna().unique().tolist())
                    baseline[c]=a[c].mode().iloc[0]
                    booking[c]=st.selectbox(c,options,index=options.index(baseline[c]))
                elif c=="is_repeated_guest":
                    baseline[c]=int(a[c].mode().iloc[0])
                    booking[c]=st.selectbox(c,[0,1],index=baseline[c])
                elif c in discrete:
                    baseline[c]=int(a[c].median())
                    minimum=1 if c=="guests" else 0
                    booking[c]=st.number_input(c,min_value=minimum,value=max(minimum,baseline[c]),step=1)
                else:
                    baseline[c]=float(a[c].median())
                    booking[c]=st.number_input(c,min_value=0.,value=max(0.,baseline[c]),step=1.)
        predict=st.form_submit_button("Predict")
    if predict:
        result=predict_booking(model,booking,r)
        x=pd.DataFrame([booking],columns=r["features"])
        c1,c2,c3=st.columns(3)
        c1.metric("Cancellation probability",f"{result['probability']:.1%}")
        c2.metric("Expected exposure proxy",f"€{result['exposure']:,.2f}")
        c3.metric("Review priority",f"P{result['priority']}")
        st.info(result["action"]+" · human approval required for consequential actions.")
        effects={}
        for c in r["features"]:
            z=x.copy()
            z[c]=baseline[c]
            effects[c]=result["probability"]-model.predict_proba(z)[0,1]
        st.bar_chart(pd.Series(effects,name="Probability difference"))
        st.caption("One-feature replacement against historical median/mode. Not SHAP, not causal, and not additive.")

elif page == PAGES[5]:
    st.image(str(P/"coverage.png"))
    capacities=pd.DataFrame(r["coverage"])
    st.dataframe(capacities[["fraction","probability","financial","hybrid"]].mul(100).rename(columns={"fraction":"Capacity (%)","probability":"Probability coverage (%)","financial":"Financial coverage (%)","hybrid":"Hybrid coverage (%)"}))
    selected=st.multiselect("Priority tiers",list(ACTIONS),default=list(ACTIONS),format_func=lambda p:f"P{p}")
    hotel=st.selectbox("Hotel",["All hotels"]+sorted(scored.hotel.unique().tolist()))
    queue=scored.loc[scored.priority.isin(selected)].copy()
    if hotel!="All hotels":
        queue=queue.loc[queue.hotel==hotel]
    queue=queue.sort_values(["priority","exposure"],ascending=[True,False])
    queue["review_action"]=queue.priority.map(ACTIONS)
    st.metric("Matching historical bookings",f"{len(queue):,}")
    st.dataframe(queue[["hotel","arrival","value","probability","exposure","priority","review_action"]].head(100))
    st.caption("First 100 historical held-out bookings, ranked by hybrid priority and exposure. Not a live action queue.")

elif page == PAGES[6]:
    exposure=st.number_input("Gross exposure proxy (€)",min_value=0.,value=float(r["test_exposure"]),step=10000.)
    reduction=st.slider("Assumed relative reduction (%)",0,50,20)
    protected=scenario(exposure,reduction/100)
    c1,c2=st.columns(2)
    c1.metric("Hypothetical reduction",eur(protected))
    c2.metric("Remaining exposure proxy",eur(exposure-protected))
    st.caption("Scenario assumption only. Excludes intervention costs, resale, refunds and retained deposits; no measured savings.")

else:
    st.subheader("Human-in-the-loop governance")
    st.write("Human approval for discounts, changes to deposit terms and adverse actions. No automatic cancellation or guest penalty.")
    st.subheader("Monitoring")
    st.write("Monitor discrimination, calibration, drift, false alerts, segment error rates and financial coverage. Verify booking-time feature availability and investigate performance differences.")
    st.subheader("Limitations")
    st.write("Historical Portuguese hotels, 2015–2017. No realized revenue or customer identifier. Validate with prospective booking snapshots and controlled interventions before deployment.")
