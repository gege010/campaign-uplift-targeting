"""Measure what the Hillstrom emails caused and whether targeting beats random choice.

Run from the repository root:  python -m src.analysis
Every number in the README, notebook, charts and app comes from the CSV files written here.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklift.datasets import fetch_hillstrom
from sklift.metrics import qini_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
SEED = 42
CONTROL, MENS, WOMENS = "No E-Mail", "Mens E-Mail", "Womens E-Mail"
RANKERS = ["Response model", "Uplift logistic", "Uplift forest", "Uplift on visits"]
SPLITS = range(SEED, SEED + 6)  # fold splits compared in the stability check
BINS = 20  # coverage is evaluated in steps of 5%


def load():
    data = fetch_hillstrom(target_col="all", data_home=str(ROOT / "data"))
    x, outcomes, group = data.data, data.target, data.treatment.to_numpy()
    assert len(x) == 64000 and set(group) == {CONTROL, MENS, WOMENS}
    assert not x.isna().any().any()
    assert not set(x) & {"visit", "conversion", "segment", "spend"}  # no leakage
    return x, outcomes, group


def balance(x, group):
    """Standardized mean difference of each email arm against control."""
    control = x[group == CONTROL]
    result = {}
    for arm in sorted(set(group) - {CONTROL}):
        sample = x[group == arm]
        scale = np.sqrt((sample.var() + control.var()) / 2)
        result[arm] = (sample.mean() - control.mean()) / scale
    return pd.DataFrame(result)


def difference(a, b):
    """Difference in means with a 95% normal interval (unequal variances)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a.mean() - b.mean()
    margin = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return diff, diff - margin, diff + margin


def arm_effects(outcomes, group):
    emailed = group != CONTROL
    comparisons = {
        "Any email vs none": (emailed, ~emailed),
        "Men's vs none": (group == MENS, ~emailed),
        "Women's vs none": (group == WOMENS, ~emailed),
        "Men's vs women's": (group == MENS, group == WOMENS),
    }
    rows = [[name, outcome, *difference(outcomes[outcome][a], outcomes[outcome][b])]
            for name, (a, b) in comparisons.items()
            for outcome in ["visit", "conversion", "spend"]]
    return pd.DataFrame(rows, columns=["comparison", "outcome", "effect", "low", "high"])


def past_purchases(x):
    return np.select([(x.mens == 1) & (x.womens == 1), x.mens == 1],
                     ["Both", "Men's only"], "Women's only")


def segment_effects(x, purchase, group):
    """Purchase effect of each email by what the customer bought in the past year."""
    past = past_purchases(x)
    rows = []
    for segment in ["Men's only", "Women's only", "Both"]:
        s = past == segment
        for name, a, b in [("Men's vs none", MENS, CONTROL),
                           ("Women's vs none", WOMENS, CONTROL),
                           ("Men's vs women's", MENS, WOMENS)]:
            rows.append([segment, int(s.sum()), name,
                         *difference(purchase[s & (group == a)], purchase[s & (group == b)])])
    return pd.DataFrame(rows, columns=["past_purchases", "customers", "comparison",
                                       "effect", "low", "high"])


def segment_gaps(x, purchase, group):
    """Is an email's effect in one segment different from its effect on everyone else?

    One interval above zero and another touching zero does not show that two segments
    differ. This compares them directly. `clears_six` uses a wider interval (Bonferroni,
    z = 2.638) because six gaps are examined at once.
    """
    past = past_purchases(x)
    rows = []
    for name, arm in [("Men's vs none", MENS), ("Women's vs none", WOMENS)]:
        for segment in ["Men's only", "Women's only", "Both"]:
            effect, half = [], []
            for s in [past == segment, past != segment]:
                e, _, high = difference(purchase[s & (group == arm)],
                                        purchase[s & (group == CONTROL)])
                effect.append(e)
                half.append(high - e)
            gap, margin = effect[0] - effect[1], np.hypot(*half)
            rows.append([segment, name, gap, gap - margin, gap + margin,
                         abs(gap) > margin * 2.638 / 1.96])
    return pd.DataFrame(rows, columns=["past_purchases", "comparison", "gap", "low", "high",
                                       "clears_six"])


def fit_scores(x, purchase, visit, t, train, test):
    """Train on `train`, return each ranker's score for `test`. High score = email first."""
    scaler = StandardScaler().fit(x.iloc[train])
    z = scaler.transform(x)

    def predict(model, y, arm):
        rows = train[t[train] == arm]
        return model.fit(z[rows], y[rows]).predict_proba(z[test])[:, 1]

    def logistic():
        return LogisticRegression(max_iter=500)

    def forest():
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=150,
                                      n_jobs=1, random_state=SEED)

    buys_if_emailed = predict(logistic(), purchase, 1)
    return pd.DataFrame({
        "Response model": buys_if_emailed,
        "Uplift logistic": buys_if_emailed - predict(logistic(), purchase, 0),
        "Uplift forest": predict(forest(), purchase, 1) - predict(forest(), purchase, 0),
        "Uplift on visits": predict(logistic(), visit, 1) - predict(logistic(), visit, 0),
    }, index=test)


def cross_fit(x, purchase, visit, t, seed=SEED):
    """Score every customer with models that never saw that customer (5 folds).

    Scores become within-fold percentile ranks because each fold has its own models.
    """
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    parts = [fit_scores(x, purchase, visit, t, train, test).rank(pct=True, method="first")
             for train, test in folds.split(x, 2 * t + purchase)]
    return pd.concat(parts).sort_index()


def qini(y, t, score, reps=300):
    """Normalized Qini (0 = random order) with a customer-bootstrap interval."""
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(reps):
        b = rng.integers(len(y), size=len(y))
        draws.append(qini_auc_score(y[b], score[b], t[b]))
    return (qini_auc_score(y, score, t), *np.quantile(draws, [.025, .975]))


def policy_curve(y, t, score, reps=2000):
    """Effect among the top 5%, 10%, ... 100% of customers, and the gap to random choice.

    Customers are resampled while the ranking stays fixed. Only four counts per 5% bin
    matter (emailed or not, bought or not), so a multinomial draw of those counts is the
    same as resampling 64,000 rows, only faster.
    """
    order = np.argsort(-score, kind="stable")
    bins = np.empty(len(y), int)
    bins[order] = np.arange(len(y)) * BINS // len(y)
    cells = np.bincount(bins * 4 + t * 2 + y, minlength=BINS * 4)
    draws = np.random.default_rng(SEED).multinomial(len(y), cells / len(y), size=reps)

    def effects(counts):
        c = counts.reshape(-1, BINS, 2, 2).cumsum(axis=1)
        rate = c[..., 1] / c.sum(axis=-1)
        return rate[..., 1] - rate[..., 0]

    point, sample = effects(cells)[0], effects(draws)
    gap, gap_sample = point - point[-1], sample - sample[:, -1:]
    low, high = np.quantile(sample, [.025, .975], axis=0)
    gap_low, gap_high = np.quantile(gap_sample, [.025, .975], axis=0)
    return pd.DataFrame({"pct": np.arange(1, BINS + 1) * 100 // BINS,
                         "effect": point, "low": low, "high": high,
                         "gap": gap, "gap_low": gap_low, "gap_high": gap_high})


def switch_gain(purchase, group, womens_better):
    """Purchases per customer gained by sending the women's email to some customers
    instead of sending the men's email to everyone.

    Only switched customers can change the result, and within them the two emails were
    randomized. So the gain is their share times women's minus men's purchase rate.
    """
    share = womens_better.mean()
    result = difference(purchase[womens_better & (group == WOMENS)],
                        purchase[womens_better & (group == MENS)])
    return share, *(share * value for value in result)


def best_email(x, purchase, visit, group, seed=SEED):
    """Three rules that choose one of the two emails for each customer."""
    z = pd.get_dummies(x, dtype=float).to_numpy()
    arm = np.select([group == MENS, group == WOMENS], [1, 2], 0)
    rules = {"Match past purchases": (x.mens == 0).to_numpy()}
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    for name, y in [("Purchase model", purchase), ("Visit model", visit)]:
        womens_better = np.zeros(len(y), bool)
        for train, test in folds.split(z, 2 * arm + purchase):
            scaler = StandardScaler().fit(z[train])
            chance = {}
            for a in (1, 2):
                rows = train[arm[train] == a]
                model = LogisticRegression(max_iter=500).fit(scaler.transform(z[rows]), y[rows])
                chance[a] = model.predict_proba(scaler.transform(z[test]))[:, 1]
            womens_better[test] = chance[2] > chance[1]
        rules[name] = womens_better
    rows = [[name, *switch_gain(purchase, group, chosen)] for name, chosen in rules.items()]
    return pd.DataFrame(rows, columns=["rule", "womens_share", "gain", "low", "high"])


def customers_per_group(base_rate, lift):
    """Customers needed in each of two groups to detect `lift` (5% two-sided, 80% power)."""
    return int(np.ceil(2 * base_rate * (1 - base_rate) * (1.96 + 0.8416) ** 2 / lift ** 2))


def evaluate(contrast, x, y, v, t, seed):
    """Qini for one email choice and fold split; intervals and curves for the main split."""
    ranks = cross_fit(x, y, v, t, seed)
    stability = [[seed, contrast, name, qini_auc_score(y, ranks[name].to_numpy(), t)]
                 for name in RANKERS]
    metrics, curves = [], []
    if seed == SEED:
        for name in RANKERS:
            score = ranks[name].to_numpy()
            metrics.append(["5-fold cross-fit", contrast, name, *qini(y, t, score)])
            curves.append(policy_curve(y, t, score).assign(contrast=contrast, ranker=name))
    return stability, metrics, curves


def main():
    raw, outcomes, group = load()
    x = pd.get_dummies(raw, dtype=float)
    purchase, visit = outcomes.conversion.to_numpy(), outcomes.visit.to_numpy()
    emailed = (group != CONTROL).astype(int)

    balance(x, group).to_csv(OUT / "balance.csv")
    arms = outcomes.assign(group=group).groupby("group").agg(
        customers=("conversion", "size"), purchases=("conversion", "sum"),
        purchase_rate=("conversion", "mean"), visit_rate=("visit", "mean"),
        spend_per_customer=("spend", "mean"))
    arms.to_csv(OUT / "arms.csv")
    effects = arm_effects(outcomes, group)
    effects.to_csv(OUT / "arm_effects.csv", index=False)
    segment_effects(raw, purchase, group).to_csv(OUT / "segments.csv", index=False)
    segment_gaps(raw, purchase, group).to_csv(OUT / "segment_gaps.csv", index=False)

    # The original 70/30 split, kept so the first published result stays traceable.
    train, test = train_test_split(np.arange(len(x)), test_size=.3,
                                   stratify=group, random_state=SEED)
    holdout = fit_scores(x, purchase, visit, emailed, train, test)
    metrics = [["70/30 holdout", "Any email", name,
                *qini(purchase[test], emailed[test], holdout[name].to_numpy())]
               for name in RANKERS]

    # Every email choice on every fold split, on all CPU cores.
    jobs = []
    for contrast, arms_used in {"Any email": [MENS, WOMENS], "Men's email": [MENS],
                                "Women's email": [WOMENS]}.items():
        keep = np.isin(group, [CONTROL, *arms_used])
        data = x[keep].reset_index(drop=True), purchase[keep], visit[keep], emailed[keep]
        jobs += [delayed(evaluate)(contrast, *data, seed) for seed in SPLITS]
    stability, curves = [], []
    for split_rows, metric_rows, curve_rows in Parallel(n_jobs=-1)(jobs):
        stability += split_rows
        metrics += metric_rows
        curves += curve_rows
    pd.DataFrame(metrics, columns=["design", "contrast", "ranker", "qini", "low", "high"]
                 ).to_csv(OUT / "qini.csv", index=False)
    pd.concat(curves).set_index(["contrast", "ranker"]).to_csv(OUT / "policy.csv")
    pd.DataFrame(stability, columns=["split", "contrast", "ranker", "qini"]
                 ).to_csv(OUT / "stability.csv", index=False)
    pd.concat([best_email(raw, purchase, visit, group, seed).assign(split=seed)
               for seed in SPLITS]).to_csv(OUT / "best_email.csv", index=False)

    # Size of a follow-up test: targeted 30% against random 30%, whole audience compared.
    # Assumes targeting makes the emails 1.5x as effective as sending them at random.
    effect = effects.query("comparison == 'Any email vs none' and outcome == 'conversion'"
                           ).effect.item()
    base = arms.loc[CONTROL, "purchase_rate"] + .3 * effect
    lift = .3 * .5 * effect
    pd.DataFrame([[.3, 1.5, base, lift, customers_per_group(base, lift)]],
                 columns=["coverage", "effect_multiple", "base_rate", "lift",
                          "customers_per_group"]).to_csv(OUT / "next_test.csv", index=False)


if __name__ == "__main__":
    main()
