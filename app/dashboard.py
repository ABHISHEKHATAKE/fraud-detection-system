"""Streamlit dashboard:  streamlit run app/dashboard.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraud.scorer import Scorer  # noqa: E402

ART, REP = ROOT / "artifacts", ROOT / "reports"
st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_scorer():
    return Scorer(ART)


if not (ART / "meta.json").exists():
    st.error("No trained model found. Run `python -m fraud train` first.")
    st.stop()

meta = json.loads((ART / "meta.json").read_text())
page = st.sidebar.radio("Page", ["Overview", "Live scoring simulator", "Experiments", "Monitoring"])
st.sidebar.caption(f"Model: {meta['version']} ({meta['backend']})")

if page == "Overview":
    st.title("🛡️ Fraud Detection System")
    m = meta["test_metrics"]
    c = st.columns(5)
    c[0].metric("PR-AUC (test)", f"{m['pr_auc']:.3f}", help=f"95% CI {m['pr_auc_ci95'][0]:.3f}-{m['pr_auc_ci95'][1]:.3f}")
    c[1].metric("Recall @ 1% FPR", f"{m['recall@1%FPR']:.1%}")
    c[2].metric("Precision @ top 1%", f"{m['precision@top1%']:.1%}")
    c[3].metric("Review rate", f"{m['review_rate']:.2%}")
    c[4].metric("Cost saved vs no model", f"{m['savings_pct']:.0f}%", f"INR {m['savings_inr']:,.0f}")
    st.caption("All numbers are from a strictly later TEST period than training/validation; thresholds were chosen on validation only.")
    a, b = st.columns(2)
    a.image(str(REP / "pr_curve.png")); b.image(str(REP / "cost_curve.png"))
    st.subheader("Decision policy")
    t = meta["thresholds"]
    st.write(f"approve < **{t['review']:.3f}** <= review < **{t['block']:.3f}** <= block")
    st.dataframe(pd.DataFrame(meta["decision_summary_test"]).T.rename(columns={"share": "share of traffic", "fraud_precision": "fraud rate in bucket"}))
    st.image(str(REP / "feature_importance.png"))

elif page == "Live scoring simulator":
    st.title("Live scoring simulator")
    scorer = get_scorer()
    presets = {
        "Normal grocery purchase": dict(card_id=7, amount=900.0, merchant_category="grocery", channel="pos", country="IN", device_id="T0042", email_domain="gmail.com", hour=13),
        "Account takeover (new device, night, foreign)": dict(card_id=5, amount=9500.0, merchant_category="gift_cards", channel="online", country="NG", device_id="DXDEMO", email_domain="tempmail.xyz", hour=2),
        "Card testing (tiny online charge, bot device)": dict(card_id=11, amount=60.0, merchant_category="entertainment", channel="online", country="US", device_id="DB001", email_domain="mailnesia.net", hour=15),
    }
    p = presets[st.selectbox("Preset", list(presets))]
    with st.form("txn"):
        c1, c2, c3 = st.columns(3)
        card_id = c1.number_input("Card id", value=int(p["card_id"]), step=1)
        amount = c2.number_input("Amount (INR)", value=float(p["amount"]), min_value=1.0)
        hour = c3.slider("Hour of day", 0, 23, int(p["hour"]))
        cats = ["grocery", "fuel", "restaurant", "travel", "electronics", "fashion", "utilities", "entertainment", "gift_cards", "crypto"]
        merchant = c1.selectbox("Merchant category", cats, index=cats.index(p["merchant_category"]))
        channel = c2.selectbox("Channel", ["online", "pos"], index=["online", "pos"].index(p["channel"]))
        country = c3.text_input("Country", p["country"])
        device = c1.text_input("Device id", p["device_id"])
        email = c2.text_input("Email domain", p["email_domain"])
        commit = c3.checkbox("Remember txn (updates velocity state)", value=True,
                             help="Submit several in a row to watch velocity features escalate the risk.")
        go = st.form_submit_button("Score transaction")
    if go:
        ts = pd.Timestamp("2024-05-29") + pd.Timedelta(hours=hour) + pd.Timedelta(seconds=len(st.session_state.get("log", [])) * 90)
        txn = dict(timestamp=ts, card_id=int(card_id), amount=amount, merchant_category=merchant, channel=channel,
                   country=country, device_id=device or None, email_domain=email or None)
        r = scorer.score(txn, commit=commit)
        st.session_state.setdefault("log", []).append({"time": ts, "amount": amount, "score": r["risk_score"], "decision": r["decision"]})
        icon = {"approve": "🟢", "review": "🟠", "block": "🔴"}[r["decision"]]
        st.subheader(f"{icon} {r['decision'].upper()}  -  risk {r['risk_score']:.3f}  ({r['latency_ms']:.1f} ms)")
        if r["reasons"]:
            st.write("**Why:**")
            for x in r["reasons"]:
                st.write(f"- {x['reason']}  _(contribution {x['contribution']:+.2f} log-odds)_")
        with st.expander("Computed features"):
            st.json(r["features"])
    if st.session_state.get("log"):
        st.subheader("Session log")
        st.dataframe(pd.DataFrame(st.session_state["log"]))

elif page == "Experiments":
    st.title("Experiments")
    st.dataframe(pd.read_csv(REP / "results.csv").round(3), use_container_width=True)
    a, b = st.columns(2)
    a.image(str(REP / "model_comparison.png"))
    st.caption("Differences between GBM variants are within bootstrap noise; the big, real gap is GBM vs logistic regression.")

else:
    st.title("Monitoring")
    a, b = st.columns(2)
    a.image(str(REP / "weekly_performance.png")); b.image(str(REP / "drift.png"))
    st.subheader("Retraining simulation (7-day label delay)")
    st.image(str(REP / "retrain_simulation.png"))
    st.dataframe(pd.read_csv(REP / "drift_table.csv").round(3))
