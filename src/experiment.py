"""Core experiment code: features, models, validation, backtest.

The notebook imports these functions so the logic lives in one tested place.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 5          # predict the direction of LHX over the next 5 trading days (1 week)
SEED = 42
COST_BPS = 10        # trading cost per buy or sell, in basis points (0.10%)


# ---------------------------------------------------------------- data
def load_prices() -> pd.DataFrame:
    px = pd.read_csv(ROOT / "data" / "prices.csv", index_col=0, parse_dates=True)
    return px.ffill().dropna()


def rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0).rolling(n).mean()
    down = (-delta.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / down)


def build_features(px: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Every feature uses only information available at that day's close."""
    lhx = px["LHX"]
    peers = px[["LMT", "NOC", "RTX", "GD"]]
    f = pd.DataFrame(index=px.index)
    # LHX's own price behaviour
    for n in (1, 5, 21, 63):
        f[f"lhx_ret_{n}d"] = lhx.pct_change(n)
    f["lhx_vol_21d"] = lhx.pct_change().rolling(21).std()
    f["lhx_rsi_14"] = rsi(lhx)
    f["lhx_vs_ma50"] = lhx / lhx.rolling(50).mean() - 1
    f["lhx_vs_ma200"] = lhx / lhx.rolling(200).mean() - 1
    # LHX relative to the defense sector and the market (the 'comps' idea from the pitch)
    for n in (5, 21):
        f[f"rel_ita_{n}d"] = lhx.pct_change(n) - px["ITA"].pct_change(n)
        f[f"rel_spy_{n}d"] = lhx.pct_change(n) - px["SPY"].pct_change(n)
        f[f"peers_ret_{n}d"] = peers.pct_change(n).mean(axis=1)
    # Macro backdrop
    f["vix"] = px["VIX"]
    f["vix_chg_5d"] = px["VIX"].diff(5)
    f["tnx_chg_21d"] = px["TNX"].diff(21)
    # oil went negative in Apr-2020, so use a $ change scaled by |price| and clipped
    f["oil_chg_21d"] = (px["OIL"].diff(21) / px["OIL"].shift(21).abs()).clip(-1, 1)

    fwd = lhx.shift(-horizon) / lhx - 1
    f["fwd_return"] = fwd
    f["target_up"] = (fwd > 0).astype(int)
    f.loc[fwd.isna(), "target_up"] = np.nan
    return f.dropna()




def feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in ("fwd_return", "target_up")]


# ---------------------------------------------------------------- models
def make_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=20,
                                                n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                            max_iter=300, random_state=SEED),
    }


# ---------------------------------------------------------------- the WRONG way
def naive_random_split(df: pd.DataFrame) -> pd.DataFrame:
    """Shuffle all days into train/test. Leaks the future: neighbouring days share
    4 of their 5 future trading days, so the test set is almost a copy of training."""
    X, y = df[feature_cols(df)], df["target_up"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, shuffle=True, random_state=SEED)
    rows = []
    for name, m in make_models().items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        rows.append({"model": name, "train_acc": accuracy_score(ytr, m.predict(Xtr)),
                     "test_acc": accuracy_score(yte, p > 0.5), "test_auc": roc_auc_score(yte, p)})
    rows.append({"model": "Always predict 'up'", "train_acc": ytr.mean(),
                 "test_acc": yte.mean(), "test_auc": 0.5})
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------- the RIGHT way
def walk_forward(df: pd.DataFrame, first_test_year: int = 2016, horizon: int = HORIZON) -> pd.DataFrame:
    """Expanding window: for each year, train only on data that ended `horizon` days
    before the year starts (the 'purge gap'), then predict every day of that year."""
    cols = feature_cols(df)
    out = []
    years = sorted(y for y in df.index.year.unique() if y >= first_test_year)
    for yr in years:
        test = df[df.index.year == yr]
        cutoff = test.index[0]
        train = df[df.index < cutoff].iloc[:-horizon]  # purge overlapping labels
        res = test[["fwd_return", "target_up"]].copy()
        for name, m in make_models().items():
            m.fit(train[cols], train["target_up"])
            res[name] = m.predict_proba(test[cols])[:, 1]
            res[f"{name}__train_acc"] = accuracy_score(train["target_up"], m.predict(train[cols]))
        res["Always predict 'up'"] = 1.0
        res["Last week's direction"] = (test["lhx_ret_5d"] > 0).astype(float)
        out.append(res)
    return pd.concat(out)


MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
BASELINES = ["Always predict 'up'", "Last week's direction"]


def score_table(wf: pd.DataFrame) -> pd.DataFrame:
    y = wf["target_up"]
    rows = []
    for name in MODEL_NAMES + BASELINES:
        p = wf[name]
        row = {"model": name, "test_acc": accuracy_score(y, p > 0.5)}
        row["test_auc"] = roc_auc_score(y, p) if p.nunique() > 2 else np.nan
        if name in MODEL_NAMES:
            row["train_acc"] = wf[f"{name}__train_acc"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")[["train_acc", "test_acc", "test_auc"]]


def yearly_accuracy(wf: pd.DataFrame) -> pd.DataFrame:
    y = wf["target_up"]
    t = {name: ((wf[name] > 0.5) == y).groupby(wf.index.year).mean() for name in MODEL_NAMES + BASELINES[:1]}
    return pd.DataFrame(t)


# ---------------------------------------------------------------- statistics
def binomial_pvalue(hits: int, n: int, p0: float) -> float:
    """One-sided P(X >= hits) for X ~ Binomial(n, p0)."""
    from scipy.stats import binom
    return float(binom.sf(hits - 1, n, p0))


def weekly_significance(wf: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Use every 5th day so the weeks don't overlap (overlapping weeks would fake
    extra 'independent' evidence), then test: does the model beat always-up?"""
    w = wf.iloc[::horizon]
    y = w["target_up"]
    base = y.mean()
    rows = []
    for name in MODEL_NAMES + BASELINES[1:]:
        hits = int(((w[name] > 0.5) == y).sum())
        rows.append({"model": name, "weeks": len(w), "accuracy": hits / len(w),
                     "always_up_rate": base, "p_value_vs_always_up": binomial_pvalue(hits, len(w), base)})
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------- backtest
def backtest(wf: pd.DataFrame, horizon: int = HORIZON, cost_bps: float = COST_BPS) -> pd.DataFrame:
    """Every 5 days: hold LHX for the next week if the model says 'up', else hold cash.
    Charges cost_bps each time the position changes."""
    w = wf.iloc[::horizon]
    curves = {"Buy & Hold LHX": (1 + w["fwd_return"]).cumprod()}
    for name in MODEL_NAMES:
        pos = (w[name] > 0.5).astype(float)
        trades = pos.diff().abs().fillna(pos.iloc[0])
        r = pos * w["fwd_return"] - trades * cost_bps / 1e4
        curves[name] = (1 + r).cumprod()
    return pd.DataFrame(curves)


def perf_stats(curves: pd.DataFrame, periods_per_year: float = 252 / HORIZON) -> pd.DataFrame:
    rets = curves.pct_change().fillna(curves.iloc[0] - 1)
    years = len(curves) / periods_per_year
    out = pd.DataFrame({
        "total_return": curves.iloc[-1] - 1,
        "CAGR": curves.iloc[-1] ** (1 / years) - 1,
        "sharpe": rets.mean() / rets.std() * np.sqrt(periods_per_year),
        "max_drawdown": (curves / curves.cummax() - 1).min(),
    })
    return out


# ---------------------------------------------------------------- feature stability
def importance_by_year(df: pd.DataFrame, first_test_year: int = 2016, horizon: int = HORIZON) -> pd.DataFrame:
    """Random-forest feature-importance rank for each yearly model.
    A real, durable signal should keep roughly the same rank year to year."""
    cols = feature_cols(df)
    ranks = {}
    for yr in sorted(y for y in df.index.year.unique() if y >= first_test_year):
        train = df[df.index < df[df.index.year == yr].index[0]].iloc[:-horizon]
        m = RandomForestClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
        m.fit(train[cols], train["target_up"])
        ranks[yr] = pd.Series(m.feature_importances_, index=cols).rank(ascending=False)
    return pd.DataFrame(ranks)


# ---------------------------------------------------------------- robustness
def horizon_check(px: pd.DataFrame, horizons=(5, 21)) -> pd.DataFrame:
    """Re-run the whole walk-forward test predicting 1 week vs 1 month ahead."""
    rows = []
    for h in horizons:
        d = build_features(px, horizon=h)
        wf = walk_forward(d, horizon=h)
        s = score_table(wf)
        for name in MODEL_NAMES:
            rows.append({"horizon_days": h, "model": name, "test_acc": s.loc[name, "test_acc"],
                         "always_up": s.loc["Always predict 'up'", "test_acc"], "test_auc": s.loc[name, "test_auc"]})
    return pd.DataFrame(rows).set_index(["horizon_days", "model"])
