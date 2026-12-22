import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.analysis import effect, policy, balance, OUT


def test_increment():
    y = np.array([0, 1, 1, 0])
    t = np.array([0, 1, 0, 1])
    rng = np.random.default_rng(42)
    assert effect(y, t, rng)[0] == 0
    assert policy(y, t, np.array([4, 3, 2, 1]), 50, rng) == (1, 1, 1)


def test_balance():
    x = pd.DataFrame({"x": [1, 2, 1, 2]})
    assert balance(x, np.array(["No E-Mail"] * 2 + ["email"] * 2)).iloc[0, 0] == 0


def test_reports():
    scores = pd.read_csv(OUT / "scores.csv")
    assert scores.row_id.nunique() == len(scores) == 19200
    assert scores.iloc[:, 1:].abs().le(1).all().all()
    effects = pd.read_csv(OUT / "effects.csv")
    assert effects.query("pct == 100 and model != 'All'").effect.nunique() == 1
    assert pd.read_csv(OUT / "arms.csv")["size"].sum() == 64000


def test_dashboard():
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    app.selectbox[0].select("Forest")
    app.slider[0].set_value(100).run()
    assert not app.exception
    assert app.metric[0].value == "19,200"
