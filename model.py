"""Train and score the first-trade propensity model.

Kept free of Streamlit imports so it can be tested on its own. Caching is
done in app.py.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from data_gen import SOURCES

TARGET = "first_trade_30d"
INCOME_LEVEL = {"Low": 0, "Mid": 1, "High": 2}
NOT_FUNDED_DAYS = 8  # placeholder for "not funded in the first 7 days"

# Model columns grouped under readable names (used for the importance chart).
IMPORTANCE_GROUPS = {
    "Funded within 7 days": ["funded"],
    "Days to fund": ["days_to_fund"],
    "App opens (first 7 days)": ["app_opens_first_7d"],
    "Watchlist created": ["watchlist_created"],
    "Acquisition source": [f"source_{s}" for s in SOURCES],
    "Existing MF SIP": ["existing_mf_sip"],
    "Income band": ["income_level"],
    "City tier": ["city_tier"],
    "Age": ["age"],
    "KYC minutes": ["kyc_minutes"],
}

# Raw customer columns grouped for per-customer reasons.
EXPLAIN_GROUPS = {
    "funding": ["funded", "days_to_fund"],
    "app_opens": ["app_opens_first_7d"],
    "watchlist": ["watchlist_created"],
    "source": ["source"],
    "mf_sip": ["existing_mf_sip"],
    "income": ["income_band"],
    "city": ["city_tier"],
    "age": ["age"],
    "kyc": ["kyc_minutes"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw customer columns into numeric model inputs.

    The target column is never used here, so there is no outcome leakage.
    """
    X = pd.DataFrame(index=df.index)
    X["age"] = df["age"]
    X["city_tier"] = df["city_tier"]
    X["income_level"] = df["income_band"].map(INCOME_LEVEL)
    X["kyc_minutes"] = df["kyc_minutes"]
    X["funded"] = df["funded"]
    X["days_to_fund"] = df["days_to_fund"].fillna(NOT_FUNDED_DAYS)
    X["app_opens_first_7d"] = df["app_opens_first_7d"]
    X["watchlist_created"] = df["watchlist_created"]
    X["existing_mf_sip"] = df["existing_mf_sip"]
    for s in SOURCES:
        X[f"source_{s}"] = (df["source"] == s).astype(int)
    return X.astype(float)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _new_forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced",
        random_state=seed, n_jobs=-1,
    )


@dataclass
class ModelBundle:
    model: RandomForestClassifier
    calibrator: LogisticRegression   # maps raw forest scores to real-world rates
    metrics: dict                    # test-set ROC-AUC, F1, sizes
    importances: pd.DataFrame        # grouped feature importance
    background: pd.DataFrame         # typical customers, used for reasons
    scores: pd.Series                # out-of-fold probability for every customer


def train(df: pd.DataFrame, seed: int = 42) -> ModelBundle:
    X, y = build_features(df), df[TARGET]

    # 80/20 stratified split for the headline metrics.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)
    model = _new_forest(seed).fit(X_tr, y_tr)
    raw_te = model.predict_proba(X_te)[:, 1]
    metrics = {
        "roc_auc": roc_auc_score(y_te, raw_te),
        "f1": f1_score(y_te, raw_te >= 0.5),  # 0.5 is natural for a balanced forest
        "test_rows": len(y_te),
        "test_rate": float(y_te.mean()),
    }

    # Out-of-fold scores: every customer is scored by a model that never saw
    # them, so the Propensity page is not inflated by memorisation.
    oof_raw = cross_val_predict(
        _new_forest(seed), X, y,
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        method="predict_proba")[:, 1]

    # class_weight="balanced" pushes scores up, so recalibrate with a simple
    # logistic fit. Scores then read as realistic probabilities.
    calibrator = LogisticRegression().fit(_logit(oof_raw), y)
    scores = pd.Series(calibrator.predict_proba(_logit(oof_raw))[:, 1],
                       index=df.index, name="probability")

    imp = pd.Series(model.feature_importances_, index=X.columns)
    importances = pd.DataFrame({
        "feature": list(IMPORTANCE_GROUPS),
        "importance": [imp[cols].sum() for cols in IMPORTANCE_GROUPS.values()],
    }).sort_values("importance")

    background = df.sample(200, random_state=seed).reset_index(drop=True)
    return ModelBundle(model, calibrator, metrics, importances, background, scores)


def predict_proba(bundle: ModelBundle, df: pd.DataFrame) -> np.ndarray:
    """Calibrated first-trade probability for raw customer rows."""
    raw = bundle.model.predict_proba(build_features(df))[:, 1]
    return bundle.calibrator.predict_proba(_logit(raw))[:, 1]


def _describe(group: str, r: pd.Series) -> str:
    """Plain-English description of a customer's value for a feature group."""
    if group == "funding":
        if r["funded"] == 1:
            return f"Funded the account in {int(r['days_to_fund'])} day(s)"
        return "Not funded in the first 7 days"
    if group == "app_opens":
        return f"{int(r['app_opens_first_7d'])} app opens in the first 7 days"
    if group == "watchlist":
        return "Created a watchlist" if r["watchlist_created"] else "No watchlist created"
    if group == "source":
        return f"Source: {r['source']}"
    if group == "mf_sip":
        return "Has an existing MF SIP" if r["existing_mf_sip"] else "No existing MF SIP"
    if group == "income":
        return f"Income band: {r['income_band']}"
    if group == "city":
        return f"City tier {int(r['city_tier'])}"
    if group == "age":
        return f"Age {int(r['age'])}"
    return f"KYC took {r['kyc_minutes']:.0f} minutes"


def explain(bundle: ModelBundle, row: pd.DataFrame, top_k: int = 3) -> list[dict]:
    """Top reasons for one customer.

    For each feature group we swap the customer's values for those of 200
    typical customers and see how the probability moves. A positive impact
    means this customer's value raises the probability versus a typical one.
    """
    base = predict_proba(bundle, row)[0]
    bg = bundle.background
    out = []
    for group, cols in EXPLAIN_GROUPS.items():
        tmp = pd.concat([row] * len(bg), ignore_index=True)
        for c in cols:
            tmp[c] = bg[c].values
        impact = base - predict_proba(bundle, tmp).mean()
        out.append({"text": _describe(group, row.iloc[0]), "impact_pts": impact * 100})
    out.sort(key=lambda d: abs(d["impact_pts"]), reverse=True)
    return out[:top_k]
