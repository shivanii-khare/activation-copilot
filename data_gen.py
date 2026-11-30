"""Synthetic data generator for Activation Copilot.

All data is simulated with a fixed random seed. No real customer data is used.
The relationships below (for example "funded accounts trade more") are
assumptions written by the demo author, not facts about any real broker.
"""
import numpy as np
import pandas as pd

SEED = 42
N_ACCOUNTS = 5000
TARGET_RATE = 0.17  # overall first-trade rate we calibrate the simulation to

SOURCES = ["HDFC Bank customer", "Instagram ad", "Referral", "Branch"]
SOURCE_WEIGHTS = [0.35, 0.30, 0.15, 0.20]

# Assumed conversion rates for the stages BEFORE an account exists.
# The dataset only holds opened accounts, so Lead and KYC counts are
# back-calculated from these assumptions (see funnel_counts).
LEAD_TO_KYC = 0.70
KYC_TO_ACCOUNT = 0.85


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_data(n: int = N_ACCOUNTS, seed: int = SEED) -> pd.DataFrame:
    """Return a DataFrame of n simulated new demat accounts."""
    rng = np.random.default_rng(seed)

    # --- Profile and acquisition source -----------------------------------
    source = rng.choice(SOURCES, size=n, p=SOURCE_WEIGHTS)
    is_bank = source == "HDFC Bank customer"
    is_insta = source == "Instagram ad"
    is_ref = source == "Referral"
    is_branch = source == "Branch"

    age = np.clip(rng.normal(34, 9, n), 18, 70).round().astype(int)
    city_tier = rng.choice([1, 2, 3], size=n, p=[0.45, 0.35, 0.20])

    income_score = (
        rng.normal(0, 1, n)
        + 0.4 * (city_tier == 1)
        - 0.3 * (city_tier == 3)
        + 0.02 * (age - 34)
    )
    income_band = np.where(income_score < -0.4, "Low",
                           np.where(income_score < 0.7, "Mid", "High"))
    is_mid = income_band == "Mid"
    is_high = income_band == "High"

    existing_mf_sip = (
        rng.random(n)
        < _sigmoid(-1.4 + 0.5 * is_mid + 0.9 * is_high + 0.5 * is_bank
                   + 0.02 * (age - 34))
    ).astype(int)

    # --- Onboarding behaviour ---------------------------------------------
    kyc_minutes = rng.lognormal(mean=np.log(10), sigma=0.45, size=n)
    kyc_minutes *= 1 + 0.25 * is_insta - 0.20 * is_bank
    kyc_minutes = np.clip(kyc_minutes, 3, 60).round(1)

    # "funded" = money added within the first 7 days (the scoring moment).
    p_fund = _sigmoid(
        0.1 + 0.7 * is_bank + 0.5 * is_ref + 0.2 * is_branch - 0.4 * is_insta
        + 0.3 * is_mid + 0.7 * is_high - 0.04 * (kyc_minutes - 10)
    )
    funded = (rng.random(n) < p_fund).astype(int)

    days_raw = np.minimum(7, rng.poisson(1.2 + 0.5 * (kyc_minutes > 15) + 0.6 * is_insta))
    days_to_fund = np.where(funded == 1, days_raw, np.nan)

    # --- Engagement in the first 7 days -----------------------------------
    open_rate = np.maximum(
        0.3,
        1.5 + 3.0 * funded + 1.5 * is_bank + 0.8 * is_ref - 0.5 * is_insta
        + 0.5 * (age < 30),
    )
    app_opens = np.minimum(40, rng.poisson(open_rate))

    watchlist = (
        rng.random(n)
        < _sigmoid(-1.8 + 0.3 * app_opens + 0.3 * existing_mf_sip)
    ).astype(int)

    # --- Target: first trade within 30 days -------------------------------
    # Funding, app opens, watchlist and bank-customer source raise the odds.
    # Unfunded accounts keep a small chance (they may fund after day 7).
    days_filled = np.nan_to_num(days_to_fund, nan=0.0)
    logit = (
        2.0 * funded
        + 0.15 * np.minimum(app_opens, 15)
        + 0.9 * watchlist
        + 0.7 * is_bank + 0.4 * is_ref - 0.3 * is_insta
        + 0.5 * existing_mf_sip
        + 0.25 * is_mid + 0.5 * is_high
        + 0.15 * (city_tier == 1) - 0.2 * (city_tier == 3)
        - 0.02 * (age - 34)
        - 0.03 * np.clip(kyc_minutes - 10, -5, 30)
        - 0.12 * days_filled
        + rng.normal(0, 0.5, n)  # unexplained noise
    )

    # Find the intercept that gives an overall rate of about TARGET_RATE.
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(logit + mid).mean() < TARGET_RATE:
            lo = mid
        else:
            hi = mid
    p_trade = _sigmoid(logit + (lo + hi) / 2)
    first_trade = (rng.random(n) < p_trade).astype(int)

    return pd.DataFrame({
        "customer_id": [f"ACC{i:05d}" for i in range(1, n + 1)],
        "age": age,
        "city_tier": city_tier,
        "income_band": income_band,
        "source": source,
        "kyc_minutes": kyc_minutes,
        "funded": funded,
        "days_to_fund": days_to_fund,
        "app_opens_first_7d": app_opens,
        "watchlist_created": watchlist,
        "existing_mf_sip": existing_mf_sip,
        "first_trade_30d": first_trade,
    })


def funnel_counts(df: pd.DataFrame) -> list[tuple[str, int]]:
    """Funnel stage counts. Lead and KYC are back-calculated (assumed rates)."""
    accounts = len(df)
    kyc_done = round(accounts / KYC_TO_ACCOUNT)
    leads = round(kyc_done / LEAD_TO_KYC)
    return [
        ("Lead", leads),
        ("KYC done", kyc_done),
        ("Account opened", accounts),
        ("Funded", int(df["funded"].sum())),
        ("First trade", int(df["first_trade_30d"].sum())),
    ]
