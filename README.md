# Activation Copilot

A small Streamlit demo showing how a data and AI team at a retail stockbroker
could raise the share of new demat accounts that place a first trade.

**Demo on simulated data. Not real HDFC data.** No real customer data, external
API calls, secrets or file uploads are used anywhere.

## What it does

| Page | Purpose |
|---|---|
| Overview | Onboarding funnel (Lead, KYC done, Account opened, Funded, First trade) with drop-off at each step, plus activation rate and average days to fund |
| Propensity Scoring | ROC-AUC, F1 and feature importance; predicted first-trade probability per customer; a threshold slider (default 0.6) splits customers into "RM call" and "WhatsApp nudge" |
| Impact Simulator | Editable cost, uplift and revenue assumptions produce extra activations, cost and net revenue versus a random-nudge baseline |
| Single Customer | Enter one profile to get a probability, a recommended action and the top 3 reasons |
| About and Limitations | Plain-English method and caveats |

## How to run

Requires Python 3.10 or newer.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first load takes a few seconds while
the model trains; it is then cached with `st.cache_resource`.

## Files

- `app.py` - Streamlit UI and the five pages
- `data_gen.py` - synthetic data for 5,000 accounts (fixed seed 42, about 18% activation)
- `model.py` - Random Forest (80/20 stratified split, balanced class weights), scoring, reasons
- `requirements.txt` - pinned dependencies

## Method notes

- The target is `first_trade_30d`. Features are things known at the end of day 7
  (source, funding, app opens, watchlist and so on), so the outcome does not leak
  into the inputs.
- Table scores are out-of-fold (5-fold), so no customer is scored by a model that
  trained on them.
- `class_weight="balanced"` inflates raw forest scores, so they are recalibrated
  with a simple logistic fit. Scores then match observed rates and can be used in
  the simulator. F1 on the test set is computed on the raw score at a 0.5 cut-off.
- Single-customer reasons come from swapping each feature group for values from 200
  typical customers and measuring the change in probability.

## Limitations

- The data is simulated. The patterns were written by the demo author, so the model
  recovers what was put in. Accuracy here says nothing about real customers.
- Lead and KYC funnel counts are back-calculated from assumed conversion rates.
- Cost, uplift and revenue inputs are editable assumptions, not measured results.
- Propensity is not persuadability. The simulator applies uplift in proportion to the
  score, which favors targeting likely traders. Measure real uplift with an A/B test.
- A production version needs compliance and privacy review: SEBI suitability and
  conduct rules, consent and opt-out for calls and WhatsApp, and data protection
  review (for example India's DPDP Act).
