"""Adjuster dashboard.   Run: streamlit run app/dashboard.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference import Scorer  # noqa: E402

st.set_page_config(page_title="InsureShield", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_scorer():
    return Scorer()


try:
    scorer = get_scorer()
except FileNotFoundError:
    st.error("No trained model found. Run `python -m src.generate_data` then `python -m src.train`.")
    st.stop()

st.title("🛡️ InsureShield - Claims Fraud Intelligence")
tab_queue, tab_score, tab_perf = st.tabs(["Adjuster queue", "Score a claim", "Model performance"])

# ---------------- Adjuster queue ----------------
with tab_queue:
    st.caption("Claims ranked by fraud risk x claim amount, so adjusters see the costliest suspects first.")
    holdout = pd.read_csv(ROOT / "data" / "holdout_claims.csv")
    holdout["fraud_probability"] = scorer.score(holdout)
    holdout["priority_score"] = holdout["fraud_probability"] * holdout["claim_amount"]
    queue = holdout[holdout.fraud_probability >= scorer.threshold].sort_values("priority_score", ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Claims scored", f"{len(holdout):,}")
    c2.metric("Flagged for review", f"{len(queue):,}")
    c3.metric("Exposure in queue", f"${queue.claim_amount.sum():,.0f}")

    top_n = st.slider("Show top N claims", 5, 100, 20)
    shown = queue.head(top_n).copy()
    shown["reasons"] = [" | ".join(r) for r in scorer.reason_codes(shown)]
    cols = ["claim_id", "policy_type", "claim_amount", "fraud_probability", "priority_score", "reasons"]
    st.dataframe(shown[cols].style.format({"claim_amount": "${:,.0f}", "fraud_probability": "{:.1%}",
                                           "priority_score": "{:,.0f}"}), use_container_width=True, hide_index=True)

# ---------------- Score a claim ----------------
with tab_score:
    with st.form("claim"):
        a, b, c = st.columns(3)
        policy_type = a.selectbox("Policy type", ["auto", "health", "property"])
        region = a.selectbox("Region", ["north", "south", "east", "west"])
        claim_amount = a.number_input("Claim amount ($)", 100.0, 100000.0, 4500.0, step=100.0)
        annual_premium = b.number_input("Annual premium ($)", 100.0, 5000.0, 1200.0, step=50.0)
        policy_age_days = b.number_input("Policy age (days)", 0, 3650, 400)
        claimant_age = b.number_input("Claimant age", 16, 100, 40)
        prior_claims_12m = c.number_input("Prior claims (12 mo)", 0, 20, 0)
        days_to_file = c.number_input("Days to file", 0, 90, 7)
        incident_hour = c.slider("Incident hour", 0, 23, 14)
        d, e, f = st.columns(3)
        police_report = d.selectbox("Police report?", [1, 0], format_func=lambda x: "Yes" if x else "No")
        witnesses = e.number_input("Witnesses", 0, 20, 1)
        provider_risk_score = f.slider("Provider risk score", 0.0, 1.0, 0.2)
        vehicle_age = d.number_input("Vehicle age (yrs)", 0, 30, 5)
        go = st.form_submit_button("Score claim")
    if go:
        row = pd.DataFrame([dict(
            policy_type=policy_type, region=region, policy_age_days=policy_age_days, claimant_age=claimant_age,
            prior_claims_12m=prior_claims_12m, days_to_file=days_to_file, incident_hour=incident_hour,
            police_report=police_report, witnesses=witnesses, provider_risk_score=provider_risk_score,
            vehicle_age=vehicle_age, annual_premium=annual_premium, claim_amount=claim_amount)])
        p = float(scorer.score(row)[0])
        band = scorer.risk_band(p)
        st.metric("Fraud probability", f"{p:.1%}", help=f"Review threshold: {scorer.threshold:.1%}")
        {"HIGH": st.error, "REVIEW": st.warning, "LOW": st.success}[band](f"Risk band: {band}")
        for r in scorer.reason_codes(row, k=4)[0]:
            st.write(f"- {r}")

# ---------------- Model performance ----------------
with tab_perf:
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    st.subheader("Held-out test results")
    st.json(metrics)
    st.caption(f"Model: {scorer.meta['model_type']} | threshold: {scorer.threshold:.3f} | "
               f"review cost: ${scorer.meta['review_cost_usd']:.0f}/claim")
