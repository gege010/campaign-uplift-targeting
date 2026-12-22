"""Estimate the effect of the experimental email mix on purchases."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklift.datasets import fetch_hillstrom
from sklift.metrics import qini_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
SEED = 42


def load():
    x, y, group = fetch_hillstrom(target_col="conversion",
                                 data_home=str(ROOT / "data"), return_X_y_t=True)
    assert len(x) == 64000 and set(y) == {0, 1}
    assert set(group) == {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
    assert not x.isna().any().any()
    assert not set(x).intersection({"visit", "conversion", "segment", "spend"})
    return pd.get_dummies(x, dtype=float), y.to_numpy(), group.to_numpy()


def balance(x, group):
    control = x[group == "No E-Mail"]
    result = {}
    for arm in sorted(set(group) - {"No E-Mail"}):
        sample = x[group == arm]
        scale = np.sqrt((sample.var() + control.var()) / 2)
        result[arm] = (sample.mean() - control.mean()) / scale
    return pd.DataFrame(result)


def scores(x, y, t, train, test):
    scaler = StandardScaler().fit(x.iloc[train])
    z = scaler.transform(x)
    for name, constructor in [
        ("Logistic", lambda: LogisticRegression(max_iter=500)),
        ("Forest", lambda: RandomForestClassifier(
            n_estimators=200, min_samples_leaf=150, n_jobs=2, random_state=SEED)),
    ]:
        probs = []
        for arm in [0, 1]:
            idx = train[t[train] == arm]
            model = constructor().fit(z[idx], y[idx])
            probs.append(model.predict_proba(z[test])[:, 1])
        yield name, probs[1] - probs[0]


def effect(y, t, rng, reps=2000):
    # Resampling binary observations within each arm gives binomial counts.
    rates, samples = [], []
    for arm in [0, 1]:
        a = y[t == arm]
        rates.append(a.mean())
        samples.append(rng.binomial(len(a), rates[-1], reps) / len(a))
    return (rates[1] - rates[0], *np.quantile(samples[1] - samples[0], [.025, .975]))


def policy(y, t, s, pct, rng):
    n = round(len(y) * pct / 100)
    idx = np.argsort(-s, kind="stable")[:n]
    return effect(y[idx], t[idx], rng)


def main():
    x, y, group = load()
    t = (group != "No E-Mail").astype(int)
    rng = np.random.default_rng(SEED)
    balance(x, group).to_csv(OUT / "balance.csv")
    pd.DataFrame(dict(group=group, purchase=y)).groupby("group").purchase.agg(
        ["size", "sum", "mean"]).to_csv(OUT / "arms.csv")
    train, test = train_test_split(np.arange(len(y)), test_size=.3,
                                   stratify=group, random_state=SEED)
    predictions = dict(scores(x, y, t, train, test))
    cols = ["effect", "low", "high"]
    rows = [["All", 100, *effect(y, t, rng)]]
    y, t = y[test], t[test]
    metrics = []
    random = effect(y, t, rng)
    for name, s in predictions.items():
        values = []
        for _ in range(300):
            b = rng.integers(len(y), size=len(y))
            values.append(qini_auc_score(y[b], s[b], t[b]))
        metrics.append([name, qini_auc_score(y, s, t), *np.quantile(values, [.025, .975])])
        for pct in range(5, 101, 5):
            rows.append([name, pct, *(policy(y, t, s, pct, rng) if pct < 100 else random)])
    rows.append(["Random", 100, *random])
    pd.DataFrame(rows, columns=["model", "pct", *cols]).to_csv(
        OUT / "effects.csv", index=False)
    pd.DataFrame(metrics, columns=["model", "qini", "low", "high"]).to_csv(
        OUT / "qini.csv", index=False)
    pd.DataFrame(predictions, index=test).rename_axis("row_id").to_csv(OUT / "scores.csv")


if __name__ == "__main__":
    main()
