"""Activation Copilot: Streamlit demo for raising first-trade rates on new demat accounts.

Run with:  streamlit run app.py
All data is simulated. See README.md for limitations.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_gen import SOURCES, funnel_counts, generate_data
from model import explain, predict_proba, train

BANNER = "Demo on simulated data. Not real HDFC data."
PAGES = ["Overview", "Propensity Scoring", "Impact Simulator",
         "Single Customer", "About and Limitations"]
DEFAULT_THRESHOLD = 0.6
RM_CALL, WHATSAPP = "RM call", "WhatsApp nudge"

BLUE, LIGHT_BLUE, RED = "#004C8F", "#8FB4D9", "#ED1C24"


# --------------------------------------------------------------------------
# Data and model (trained once per server process)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Generating simulated data and training the model...")
def load_everything():
    df = generate_data()
    return df, train(df)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def inr(x: float) -> str:
    return f"INR {x:,.0f}"


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def threshold_slider(key: str) -> float:
    """Slider whose value is shared across pages through session_state."""
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get("threshold", DEFAULT_THRESHOLD)
    value = st.slider(
        "Probability threshold for an RM call", 0.0, 1.0, step=0.05, key=key,
        help="Customers at or above this probability get an RM call; the rest get a WhatsApp nudge.")
    st.session_state["threshold"] = value
    return value


def with_scores(df: pd.DataFrame, bundle, threshold: float) -> pd.DataFrame:
    out = df.copy()  # never modify the cached dataframe
    out["probability"] = bundle.scores
    out["action"] = np.where(out["probability"] >= threshold, RM_CALL, WHATSAPP)
    return out


# --------------------------------------------------------------------------
# Page 1: Overview
# --------------------------------------------------------------------------
def page_overview(df: pd.DataFrame):
    st.header("Overview")
    stages = funnel_counts(df)

    funded = df[df["funded"] == 1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("New accounts", f"{len(df):,}")
    c2.metric("Activation rate (first trade in 30 days)", f"{df['first_trade_30d'].mean():.1%}")
    c3.metric("Funded within 7 days", f"{df['funded'].mean():.1%}")
    c4.metric("Avg days to fund", f"{funded['days_to_fund'].mean():.1f}")

    fig = go.Figure(go.Funnel(
        y=[s for s, _ in stages], x=[n for _, n in stages],
        textinfo="value+percent previous",
        marker=dict(color=[LIGHT_BLUE, LIGHT_BLUE, BLUE, BLUE, RED])))
    fig.update_layout(title="Onboarding funnel (percent shown is versus the previous step)")
    st.plotly_chart(style(fig, 420), use_container_width=True)

    # Drop-off between consecutive steps
    rows = []
    for (prev_name, prev_n), (name, n) in zip(stages, stages[1:]):
        rows.append({"Step": f"{prev_name} to {name}", "From": f"{prev_n:,}",
                     "To": f"{n:,}", "Lost": f"{prev_n - n:,}",
                     "Drop-off": f"{1 - n / prev_n:.1%}"})
    st.subheader("Drop-off at each step")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Lead and KYC counts are simulated from assumed conversion rates "
               "(70% lead to KYC, 85% KYC to account). Later steps come from the "
               "5,000 simulated accounts. 'Funded' means funded within 7 days; a few "
               "accounts fund later and still trade, so the last step is not strictly "
               "a subset of the one before.")

    by_source = df.groupby("source")["first_trade_30d"].mean().reindex(SOURCES)
    fig2 = go.Figure(go.Bar(x=by_source.index, y=by_source.values, marker_color=BLUE,
                            text=[f"{v:.1%}" for v in by_source.values]))
    fig2.update_layout(title="Activation rate by acquisition source",
                       yaxis=dict(tickformat=".0%"))
    st.plotly_chart(style(fig2, 320), use_container_width=True)


# --------------------------------------------------------------------------
# Page 2: Propensity scoring
# --------------------------------------------------------------------------
def page_scoring(df: pd.DataFrame, bundle):
    st.header("Propensity Scoring")
    st.write("Each new account gets a predicted probability of placing a first trade "
             "within 30 days, scored at the end of day 7.")

    # Model quality
    m = bundle.metrics
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Model quality")
        st.metric("ROC-AUC (test set)", f"{m['roc_auc']:.3f}")
        st.metric("F1 (test set)", f"{m['f1']:.3f}")
        st.caption(f"20% stratified hold-out: {m['test_rows']:,} accounts, "
                   f"{m['test_rate']:.1%} activated. F1 uses a 0.5 cut-off on the raw score.")
    with right:
        imp = bundle.importances
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"],
                               orientation="h", marker_color=BLUE))
        fig.update_layout(title="Feature importance (Random Forest)")
        st.plotly_chart(style(fig, 360), use_container_width=True)

    # Action split
    st.subheader("Who gets which action")
    threshold = threshold_slider("threshold_scoring")
    scored = with_scores(df, bundle, threshold)

    counts = scored["action"].value_counts()
    observed = scored.groupby("action")["first_trade_30d"].mean()
    c1, c2 = st.columns(2)
    for col, action in zip((c1, c2), (RM_CALL, WHATSAPP)):
        n = int(counts.get(action, 0))
        rate = observed.get(action, float("nan"))
        col.metric(action, f"{n:,} customers ({n / len(scored):.1%})")
        col.caption(f"Simulated actual first-trade rate in this group: {rate:.1%}"
                    if n else "No customers in this group.")

    fig = go.Figure(go.Histogram(x=scored["probability"], nbinsx=40, marker_color=LIGHT_BLUE))
    fig.add_vline(x=threshold, line_color=RED, line_dash="dash",
                  annotation_text=f"Threshold {threshold:.2f}")
    fig.update_layout(title="Distribution of predicted probabilities",
                      xaxis_title="Predicted first-trade probability",
                      yaxis_title="Customers")
    st.plotly_chart(style(fig, 300), use_container_width=True)

    view = scored[["customer_id", "source", "funded", "app_opens_first_7d",
                   "watchlist_created", "probability", "action"]]
    view = view.sort_values("probability", ascending=False)
    st.dataframe(
        view, hide_index=True, use_container_width=True,
        column_config={"probability": st.column_config.ProgressColumn(
            "First-trade probability", min_value=0.0, max_value=1.0, format="%.2f")})
    st.caption("Scores are out-of-fold: each customer is scored by a model that did not "
               "train on them. Scores are recalibrated so they read as realistic rates.")


# --------------------------------------------------------------------------
# Page 3: Impact simulator
# --------------------------------------------------------------------------
def extra_prob(p: pd.Series, lift: float) -> pd.Series:
    """Added probability of a first trade: relative lift, capped at certainty."""
    return np.minimum(p * lift, 1 - p)


def page_simulator(df: pd.DataFrame, bundle):
    st.header("Impact Simulator")
    st.info("Every input below is an ASSUMPTION you can edit. None of these numbers come "
            "from real campaigns. A real pilot should measure them with an A/B test.")

    st.subheader("Assumptions (editable)")
    a, b, c = st.columns(3)
    rm_cost = a.number_input("RM cost per call (INR)", 0.0, 5000.0, 120.0, 10.0)
    wa_cost = a.number_input("WhatsApp cost per message (INR)", 0.0, 100.0, 2.0, 0.5)
    rm_lift = b.number_input("RM call uplift (relative, %)", 0.0, 300.0, 30.0, 5.0,
                             help="A 30% uplift raises a 20% chance to 26%.") / 100
    wa_lift = b.number_input("WhatsApp uplift (relative, %)", 0.0, 300.0, 10.0, 1.0) / 100
    revenue = c.number_input("Avg first-year revenue per activated customer (INR)",
                             0.0, 100000.0, 4500.0, 500.0)
    with c:
        threshold = threshold_slider("threshold_sim")

    scored = with_scores(df, bundle, threshold)
    p = scored["probability"]
    is_rm = scored["action"] == RM_CALL
    n_rm, n_wa = int(is_rm.sum()), int((~is_rm).sum())

    # Model-targeted plan: RM call above the threshold, WhatsApp below.
    extra_model = (extra_prob(p[is_rm], rm_lift).sum()
                   + extra_prob(p[~is_rm], wa_lift).sum())
    # Random baseline: same number of calls and messages, handed out at random.
    # Expected value = count x average gain across ALL customers.
    extra_random = (n_rm * extra_prob(p, rm_lift).mean()
                    + n_wa * extra_prob(p, wa_lift).mean())

    cost = n_rm * rm_cost + n_wa * wa_cost  # identical for both plans
    net_model = extra_model * revenue - cost
    net_random = extra_random * revenue - cost

    st.subheader("Results")
    left, right = st.columns(2)
    with left:
        st.markdown("**Model-targeted plan**")
        st.caption(f"{n_rm:,} RM calls and {n_wa:,} WhatsApp messages, chosen by score")
        st.metric("Extra activations", f"{extra_model:,.0f}")
        st.metric("Total cost", inr(cost))
        st.metric("Estimated net revenue", inr(net_model))
    with right:
        st.markdown("**Random nudge baseline**")
        st.caption("Same number of calls and messages, given to random customers")
        st.metric("Extra activations", f"{extra_random:,.0f}")
        st.metric("Total cost", inr(cost))
        st.metric("Estimated net revenue", inr(net_random))

    st.metric("Gain from targeting versus random",
              inr(net_model - net_random),
              delta=f"{extra_model - extra_random:,.0f} extra activations")

    fig = go.Figure(go.Bar(
        x=["Random nudge baseline", "Model-targeted plan"], y=[net_random, net_model],
        marker_color=[LIGHT_BLUE, BLUE],
        text=[inr(net_random), inr(net_model)], textposition="outside"))
    fig.update_layout(title="Estimated net revenue (INR)")
    st.plotly_chart(style(fig, 340), use_container_width=True)

    with st.expander("How this is calculated"):
        st.markdown(
            "- Each customer's baseline chance of a first trade is the model score.\n"
            "- An action adds that chance multiplied by the assumed relative uplift, "
            "capped so a probability cannot pass 100%.\n"
            "- Extra activations = sum of those added chances. Net revenue = extra "
            "activations x revenue per customer - total cost.\n"
            "- Because uplift is relative, a call to a high-score customer is worth more "
            "in this simulation. In real life, the customers who respond most are not "
            "always the most likely to trade. Only an A/B test can show that.")


# --------------------------------------------------------------------------
# Page 4: Single customer
# --------------------------------------------------------------------------
def page_single(df: pd.DataFrame, bundle):
    st.header("Single Customer")
    st.write("Enter a profile as it looks at the end of day 7 and press Score.")

    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 18, 80, 32)
        city_tier = c1.selectbox("City tier", [1, 2, 3], index=1)
        income = c1.selectbox("Income band", ["Low", "Mid", "High"], index=1)
        source = c2.selectbox("Source", SOURCES)
        kyc = c2.number_input("KYC minutes", 1.0, 90.0, 12.0, 1.0)
        opens = c2.number_input("App opens in first 7 days", 0, 40, 4)
        funded = c3.checkbox("Funded within 7 days", value=True)
        days = c3.number_input("Days to fund (ignored if not funded)", 0, 7, 2)
        watchlist = c3.checkbox("Watchlist created")
        sip = c3.checkbox("Existing MF SIP")
        st.form_submit_button("Score")

    row = pd.DataFrame([{
        "age": age, "city_tier": city_tier, "income_band": income, "source": source,
        "kyc_minutes": kyc, "funded": int(funded),
        "days_to_fund": float(days) if funded else np.nan,
        "app_opens_first_7d": opens, "watchlist_created": int(watchlist),
        "existing_mf_sip": int(sip)}])

    prob = float(predict_proba(bundle, row)[0])
    threshold = st.session_state.get("threshold", DEFAULT_THRESHOLD)
    action = RM_CALL if prob >= threshold else WHATSAPP

    st.subheader("Result")
    m1, m2, m3 = st.columns(3)
    m1.metric("First-trade probability", f"{prob:.1%}")
    m2.metric("Recommended action", action)
    m3.metric("Average for all accounts", f"{df['first_trade_30d'].mean():.1%}")
    st.caption(f"Threshold in use: {threshold:.2f}. Change it on the Propensity Scoring page.")

    st.subheader("Top 3 reasons")
    for r in explain(bundle, row, top_k=3):
        direction = "raises" if r["impact_pts"] >= 0 else "lowers"
        st.markdown(f"- **{r['text']}** {direction} the probability by about "
                    f"{abs(r['impact_pts']):.1f} percentage points versus a typical customer")
    st.caption("Reasons come from swapping each feature for the values of 200 typical "
               "customers and measuring how the probability moves.")


# --------------------------------------------------------------------------
# Page 5: About and limitations
# --------------------------------------------------------------------------
def page_about():
    st.header("About and Limitations")
    st.markdown("""
**What this demo does.** A new demat account is only valuable once it places a first trade.
This demo shows how a data and AI team could score new accounts at the end of their first
week, then pick a low-cost nudge (WhatsApp) or a higher-cost one (a call from a relationship
manager) for each customer.

**How the method works, in plain English.**
1. We create 5,000 made-up accounts with traits such as source, income band, whether the
   account was funded, app opens and whether a watchlist exists.
2. A Random Forest (many simple decision trees voting together) learns which traits go with a
   first trade in the next 30 days. 80% of accounts are used to learn and 20% are held back to
   measure accuracy with ROC-AUC and F1.
3. The probability table uses out-of-fold scoring, so no customer is scored by a model that
   saw their outcome. Scores are recalibrated so they behave like real probabilities.
4. Customers above the chosen threshold get an RM call; the rest get a WhatsApp nudge.
5. The Impact Simulator turns assumed uplift and cost numbers into extra activations and
   net revenue, compared with giving the same number of nudges to random customers.

**Limitations you should know about.**
- **The data is simulated.** The patterns were written by the demo author, so the model
  finds what was put in. Its accuracy says nothing about real customers.
- **Uplift numbers are assumptions.** Cost, uplift and revenue inputs are placeholders you can
  edit. They are not measured results.
- **Propensity is not persuadability.** A customer likely to trade anyway may not need a
  call. The simulator treats uplift as proportional to the score, which is a simplification.
- **A real pilot would use an A/B test.** Randomly hold back a control group, compare
  first-trade rates, and use the measured difference as uplift.
- **Production needs compliance and privacy review.** That includes SEBI suitability and
  conduct rules for any outreach, consent and opt-out handling for calls and WhatsApp, and
  data protection review (for example India's DPDP Act) covering what data is used, where it is
  stored and who can see it.
- **Other gaps.** No fairness testing, no monitoring for drift, and no integration with real
  CRM or onboarding systems.
""")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Activation Copilot", layout="wide")
    df, bundle = load_everything()

    st.sidebar.title("Activation Copilot")
    page = st.sidebar.radio("Navigate", PAGES)
    st.sidebar.caption("Synthetic data, fixed random seed.")

    st.title("Activation Copilot")
    st.warning(BANNER)  # shown on every page

    if page == "Overview":
        page_overview(df)
    elif page == "Propensity Scoring":
        page_scoring(df, bundle)
    elif page == "Impact Simulator":
        page_simulator(df, bundle)
    elif page == "Single Customer":
        page_single(df, bundle)
    else:
        page_about()


main()
