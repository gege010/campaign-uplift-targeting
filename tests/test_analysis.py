from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analysis import (CONTROL, MENS, OUT, RANKERS, ROOT, WOMENS, balance,
                          customers_per_group, difference, policy_curve, segment_effects)
from src.decision import break_even_cost, profit_per_1000, recommend


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def test_difference_matches_hand_calculation():
    diff, low, high = difference([1, 1, 0, 0], [1, 0, 0, 0])
    assert diff == .25
    assert high - diff == pytest.approx(1.96 * np.sqrt((1 / 3) / 4 + .25 / 4))
    assert diff - low == pytest.approx(high - diff)


def test_balance_is_zero_for_identical_groups():
    x = pd.DataFrame({"x": [1, 2, 1, 2]})
    assert balance(x, np.array([CONTROL] * 2 + [MENS] * 2)).iloc[0, 0] == 0


def test_policy_curve_finds_a_planted_effect():
    # 4,000 customers; the email only works on the half with the high score.
    rng = np.random.default_rng(0)
    score, t = np.repeat([1.0, 0.0], 2000), np.tile([0, 1], 2000)
    y = (rng.random(4000) < np.where((score == 1) & (t == 1), .6, .1)).astype(int)
    curve = policy_curve(y, t, score, reps=200).set_index("pct")
    top = slice(0, 2000)
    expected = y[top][t[top] == 1].mean() - y[top][t[top] == 0].mean()
    assert curve.effect[50] == pytest.approx(expected)
    assert curve.effect[100] == pytest.approx(y[t == 1].mean() - y[t == 0].mean())
    assert curve.gap_low[50] > 0 and curve.gap[100] == 0


def test_segments_use_past_purchases():
    x = pd.DataFrame({"mens": [1, 0, 1] * 6, "womens": [0, 1, 1] * 6})
    group = np.repeat([CONTROL, MENS, WOMENS], 6)
    result = segment_effects(x, (group == MENS).astype(int), group)
    assert set(result.customers) == {6}
    assert (result.query("comparison == \"Men's vs none\"").effect == 1).all()


def test_sample_size_matches_textbook_example():
    # 5% vs 6%, using the 5% variance in both groups: 2 * .0475 * 7.85 / .0001
    assert customers_per_group(.05, .01) == pytest.approx(7457, abs=3)


def test_money():
    assert profit_per_1000(.01, .5, 30, .05) == pytest.approx(125)
    assert profit_per_1000(break_even_cost(.01, 30) / 30, 1, 30, break_even_cost(.01, 30)) == 0


@pytest.mark.parametrize("cost, pct, gap, status, text", [
    (.05, 100, (0, 0), "go", "Email everyone"),
    (.05, 30, (-.001, .001), "go", "at random"),
    (.05, 30, (.001, .002), "test", "Test this ranking"),
    (.05, 30, (-.002, -.001), "go", "not with this ranking"),
    (.20, 100, (0, 0), "test", "Not enough evidence"),
    (.50, 100, (0, 0), "stop", "Do not send"),
])
def test_recommendation(cost, pct, gap, status, text):
    everyone = SimpleNamespace(low=.005, high=.009)
    chosen = SimpleNamespace(pct=pct, gap_low=gap[0], gap_high=gap[1])
    result = recommend(everyone, chosen, 30, cost)
    assert result[0] == status and text in result[1]


def test_reports_are_complete_and_consistent():
    arms = read("arms").set_index("group")
    assert arms.customers.sum() == 64000
    assert arms.purchases.sum() == 578
    policy = read("policy")
    assert len(policy) == 3 * len(RANKERS) * 20
    effects = read("arm_effects").query("outcome == 'conversion'").set_index("comparison").effect
    for contrast, comparison in [("Any email", "Any email vs none"),
                                 ("Men's email", "Men's vs none"),
                                 ("Women's email", "Women's vs none")]:
        full = policy.query("contrast == @contrast and pct == 100").effect
        assert np.allclose(full, effects[comparison])
    assert read("segments").groupby("past_purchases").customers.first().sum() == 64000


def readme_numbers():
    """Every result quoted in the README and methods note, formatted from the reports."""
    arms = read("arms").set_index("group")
    effects = read("arm_effects").set_index(["comparison", "outcome"])
    segments = read("segments").set_index(["past_purchases", "comparison"])
    qini = read("qini").set_index(["design", "contrast", "ranker"])
    policy = read("policy")

    def points(row):
        return f"{row.effect * 100:+.2f} pp ({row.low * 100:+.2f} to {row.high * 100:+.2f})"

    for group in arms.index:
        yield f"{arms.purchases[group]} of {arms.customers[group]:,}"
        yield f"{arms.purchase_rate[group]:.2%}"
    for name in ["Men's vs none", "Women's vs none", "Men's vs women's", "Any email vs none"]:
        yield points(effects.loc[(name, "conversion")])
    for past in ["Men's only", "Women's only", "Both"]:
        yield f"{segments.loc[(past, MENS_VS_NONE)].customers:,.0f}"
        for comparison in [MENS_VS_NONE, "Women's vs none", "Men's vs women's"]:
            yield points(segments.loc[(past, comparison)])
    for key, row in qini.iterrows():
        yield f"{row.qini:.3f} ({row.low:.3f} to {row.high:.3f})"
    for name in ["Men's vs none", "Women's vs none"]:
        effect = effects.loc[(name, "conversion")]
        yield f"${break_even_cost(effect.effect, 30):.3f}"
        yield f"${profit_per_1000(effect.effect, 1, 30, .05):.0f}"
    top = policy.query("contrast == \"Men's email\" and ranker == 'Uplift logistic' and pct == 30")
    row = top.iloc[0]
    yield (f"{300 * row.gap:+.2f} purchases per 1,000 customers "
           f"({300 * row.gap_low:+.2f} to {300 * row.gap_high:+.2f})")
    yield f"{round(read('next_test').customers_per_group.item(), -3):,}"
    yield f"{read('balance').set_index('Unnamed: 0').abs().max().max():.3f}"


MENS_VS_NONE = "Men's vs none"


def test_readme_numbers_match_reports():
    text = " ".join((ROOT / name).read_text(encoding="utf-8") for name in
                    ["README.md", "docs/METHODS.md"])
    text = " ".join(text.split())
    missing = [n for n in readme_numbers() if n not in text]
    assert not missing


def test_app_changes_its_recommendation():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception
    assert "Pick the 30% at random" in app.success[0].value
    app.slider[0].set_value(100).run()
    assert "Email everyone" in app.success[0].value
    app.number_input[1].set_value(1.0).run()
    assert "Do not send" in app.error[0].value
    for email in app.selectbox[0].options:
        for ranker in app.selectbox[1].options:
            app.selectbox[0].select(email)
            app.selectbox[1].select(ranker).run()
            assert not app.exception
