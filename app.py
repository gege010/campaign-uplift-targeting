from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.decision import break_even_cost, profit_per_1000, recommend

st.set_page_config(page_title="Which customers should get the email?", layout="wide")
REPORTS = Path(__file__).parent / "reports"
policy = pd.read_csv(REPORTS / "policy.csv")
qini = pd.read_csv(REPORTS / "qini.csv")

RANKERS = {
    "Uplift logistic": "P(buy | email) minus P(buy | no email), logistic regressions",
    "Uplift forest": "The same difference, random forests",
    "Uplift on visits": "The same difference for website visits, a more frequent outcome",
    "Response model": "P(buy | email) only: likely buyers, not persuadable ones",
}


def money(value, decimals=0):
    """Format dollars; the backslash stops Streamlit from reading $...$ as a formula."""
    return f"{'-' if value < 0 else ''}\\${abs(value):,.{decimals}f}"


st.title("Which customers should get the email?")
st.write("A campaign planner built on the Hillstrom experiment, where 64,000 customers were "
         "randomly sent a men's email, a women's email or nothing.")

with st.container(border=True):
    left, middle, right = st.columns(3)
    email = left.selectbox("Email", ["Men's email", "Women's email", "Any email"],
                           help="Any email is the 50/50 mix of both emails used in the experiment.")
    ranker = left.selectbox("Rank customers with", list(RANKERS))
    left.caption(RANKERS[ranker])
    pct = middle.slider("Share of customers the budget can reach (%)", 5, 100, 30, 5)
    margin = right.number_input("Margin per purchase ($)", 0.0, value=30.0, step=5.0)
    cost = right.number_input("Cost per email ($)", 0.0, value=0.05, step=0.01)
    right.caption("Both amounts are assumptions. The dataset has no margin or cost.")

curve = policy[(policy.contrast == email) & (policy.ranker == ranker)]
everyone = curve[curve.pct == 100].iloc[0]
chosen = curve[curve.pct == pct].iloc[0]

status, headline, why = recommend(everyone, chosen, margin, cost)
box = {"go": st.success, "test": st.warning, "stop": st.error}[status]
box(f"**{headline}.** {why}")

st.subheader("Expected result per 1,000 customers")
share = pct / 100
options = [(f"Ranked top {pct}%", chosen, share)] if pct < 100 else []
options += [(f"Random {pct}%", everyone, share)] if pct < 100 else []
options += [("Everyone", everyone, 1.0)]
table = pd.DataFrame([{
    "Who gets the email": name,
    "Extra purchases": f"{1000 * c * r.effect:.1f}",
    "Extra profit": money(profit_per_1000(r.effect, c, margin, cost)),
    "95% range of profit": money(profit_per_1000(r.low, c, margin, cost)) + " to "
                           + money(profit_per_1000(r.high, c, margin, cost)),
} for name, r, c in options])
st.table(table.set_index("Who gets the email"))
st.write(f"Sending to everyone breaks even at **{money(break_even_cost(everyone.effect, margin), 3)} "
         f"per email** (95% range {money(break_even_cost(everyone.low, margin), 3)} to "
         f"{money(break_even_cost(everyone.high, margin), 3)}).")
if pct < 100:
    st.write(f"Ranked choice minus random choice: **{1000 * share * chosen.gap:+.1f} purchases** per "
             f"1,000 customers (95% range {1000 * share * chosen.gap_low:+.1f} to "
             f"{1000 * share * chosen.gap_high:+.1f}).")

st.subheader("Does the ranking beat random choice?")
plot = pd.DataFrame({"pct": curve.pct, "ranked": curve.effect * curve.pct * 10,
                     "low": curve.low * curve.pct * 10, "high": curve.high * curve.pct * 10,
                     "random": everyone.effect * curve.pct * 10})
base = alt.Chart(plot).encode(x=alt.X("pct:Q", title="Customers emailed (%)"))
band = base.mark_area(opacity=.18, color="#1f5a92").encode(
    y=alt.Y("low:Q", title="Extra purchases per 1,000 customers"), y2="high:Q")
lines = base.transform_fold(["ranked", "random"], as_=["Choice", "value"]).mark_line(
    strokeWidth=2.5).encode(
    y="value:Q",
    color=alt.Color("Choice:N", scale=alt.Scale(domain=["ranked", "random"],
                                                range=["#1f5a92", "#6b7280"]),
                    legend=alt.Legend(orient="top", title=None)),
    strokeDash=alt.StrokeDash("Choice:N", legend=None, scale=alt.Scale(
        domain=["ranked", "random"], range=[[1, 0], [6, 4]])),
    tooltip=["pct:Q", "Choice:N", alt.Tooltip("value:Q", format=".2f")])
marker = alt.Chart(pd.DataFrame({"pct": [pct]})).mark_rule(color="#c25a1f").encode(x="pct:Q")
st.altair_chart(band + lines + marker, use_container_width=True)
q = qini[(qini.design == "5-fold cross-fit") & (qini.contrast == email)
         & (qini.ranker == ranker)].iloc[0]
st.caption(f"The band is the 95% interval at each share. Normalized Qini for this ranking: "
           f"{q.qini:.3f} (95% interval {q.low:.3f} to {q.high:.3f}); 0 equals random order.")

with st.expander("How to read this, and its limits"):
    st.write("- Extra purchases are the purchase rate with the email minus the rate without it, "
             "measured within the randomized experiment.\n"
             "- Each customer was ranked by models that had not seen that customer.\n"
             "- This is exploratory. The same data was used to compare several rankings, so a "
             "promising one still needs a new experiment.\n"
             "- The dataset was published in 2008 and outcomes cover two weeks. Effects today may "
             "differ, and unsubscribes were not recorded.")
