# Which customers should get the email?

[![tests](https://github.com/gege010/campaign-uplift-targeting/actions/workflows/tests.yml/badge.svg)](https://github.com/gege010/campaign-uplift-targeting/actions/workflows/tests.yml)

A retailer can send a men's email, a women's email or nothing. This project uses a public randomized experiment on 64,000 customers to answer three questions: which email works, whether a model can choose recipients better than a random pick, and whether each customer should get a different email.

[Bahasa Indonesia](README.id.md) · [Methods in plain language](docs/METHODS.md) · [Notebook](notebooks/hillstrom.ipynb)

![Extra purchases caused by each email, for all customers and by past purchases](reports/figures/email_effect.png)

## Recommendation

**Send the men's email to everyone. If the budget only covers part of the list, choose recipients at random.**

- **The men's email works best.** It raised the two-week purchase rate by +0.68 pp (+0.50 to +0.86). The women's email added +0.31 pp (+0.15 to +0.47). The gap between them is +0.37 pp (+0.17 to +0.56).
- **No ranking model was shown to beat random choice for the men's email.** Emailing the top 30% by the logistic uplift model instead of a random 30% changes the result by -0.28 purchases per 1,000 customers (-1.12 to +0.56).
- **Choosing an email per customer did not beat the men's email for everyone.** Three rules were tried, and the gain of each could be zero, positive or negative.
- **The women's email should skip men's-only buyers.** Customers who had only bought men's items showed no clear response, +0.06 pp (-0.15 to +0.28). Women's-only buyers gained +0.51 pp (+0.26 to +0.76). This is a pattern to confirm in a new test.
- **The men's email pays for itself up to $0.204 per email** ($0.150 to $0.258) if a purchase earns a $30 margin. The women's email breaks even at $0.093. At $0.05 per email, sending to 1,000 customers earns about $154 for the men's email and $43 for the women's. The dataset has no margin or cost, so $30 and $0.05 are assumptions to replace. For scale, the average purchase was $116, so $30 is a 26% margin.

Ranges in brackets are 95% intervals. "pp" means percentage points.

## Results

| Group | Purchases | Purchase rate |
|---|---:|---:|
| Men's email | 267 of 21,307 | 1.25% |
| Women's email | 189 of 21,387 | 0.88% |
| No email | 122 of 21,306 | 0.57% |

Both emails pooled: +0.50 pp (+0.35 to +0.64) over no email.

| Bought in the past year | Customers | Men's vs none | Women's vs none | Men's vs women's |
|---|---:|---:|---:|---:|
| Men's items only | 28,818 | +0.60 pp (+0.34 to +0.86) | +0.06 pp (-0.15 to +0.28) | +0.54 pp (+0.27 to +0.80) |
| Women's items only | 28,734 | +0.57 pp (+0.32 to +0.82) | +0.51 pp (+0.26 to +0.76) | +0.06 pp (-0.23 to +0.35) |
| Both | 6,448 | +1.50 pp (+0.74 to +2.26) | +0.53 pp (-0.12 to +1.19) | +0.97 pp (+0.14 to +1.79) |

Two differences between these segments stand out when each is compared directly with all other customers:

- The women's email did less for men's-only buyers: -0.45 pp (-0.77 to -0.13). This holds even after allowing for the six segment comparisons made.
- The men's email did more for customers who bought both: +0.91 pp (+0.13 to +1.70). This does not hold after the same allowance, so it is a group to test first, not a rule to use yet.

### Can a model choose better than random?

![Normalized Qini with 95% intervals for four rankings and three email choices](reports/figures/ranking_quality.png)

| Ranking | Men's email | Women's email | Any email |
|---|---:|---:|---:|
| Response model | 0.018 (-0.033 to 0.072) | 0.060 (-0.007 to 0.115) | 0.012 (-0.036 to 0.068) |
| Uplift logistic | -0.067 (-0.124 to 0.004) | 0.077 (0.009 to 0.150) | -0.001 (-0.053 to 0.057) |
| Uplift forest | -0.004 (-0.062 to 0.058) | 0.071 (0.013 to 0.137) | -0.039 (-0.088 to 0.022) |
| Uplift on visits | 0.006 (-0.057 to 0.061) | 0.097 (0.025 to 0.162) | 0.054 (-0.004 to 0.113) |

Normalized Qini is 0 for a random order. For the women's email, three of the four intervals sit above zero, in line with the past-purchase pattern above. For the men's email and for the pooled emails, every interval includes zero.

The way customers are cut into five folds is itself random, so the calculation was repeated with six different cuts. Across all four rankings, Qini ranged from 0.049 to 0.109 for the women's email and from -0.100 to 0.035 for the men's email. The conclusion does not depend on one lucky split.

![Extra purchases by share of customers emailed, ranked against random](reports/figures/targeting_curves.png)

### Should each customer get a different email?

Each rule below switches some customers from the men's to the women's email. The gain is measured against sending the men's email to everyone.

| Rule | Switched to women's email | Extra purchases per 1,000 customers |
|---|---:|---:|
| Women's email to women's-only buyers | 45% | -0.27 (-1.57 to +1.03) |
| Email with the higher predicted chance of a purchase | 26% | -0.16 (-1.21 to +0.89) |
| Email with the higher predicted chance of a visit | 30% | +0.16 (-0.91 to +1.23) |

All three intervals include zero, and so do those from the other five fold cuts. One email for everyone is simpler, and this data shows no rule that beats it.

## Campaign planner

The Streamlit app turns these estimates into a decision for a chosen email, budget, margin and cost. It says so when the evidence is too weak to act on.

![Campaign planner recommending a random pick for a 30% budget](docs/app.png)

## Data

[MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), published by Kevin Hillstrom in 2008, downloaded through [scikit-uplift](https://www.uplift-modeling.com/en/latest/api/datasets/fetch_hillstrom.html). It covers customers who bought within the previous twelve months, each randomly assigned to one of three groups and followed for two weeks. It contains no names or email addresses.

I found no explicit reuse license, so the raw data is not stored here. The pipeline downloads it to `data/`, which Git ignores.

Randomization looks sound: the largest standardized difference between an email group and the control group is 0.016.

## Limitations

- **Exploratory, not independent validation.** An earlier version of this project had already looked at a 70/30 test split of the same data, and this version compares four rankings on three email choices, plus three rules for choosing an email. A ranking that looks good here needs a new experiment.
- **Purchases are rare.** Only 578 customers bought. If targeting made emails 1.5 times as effective, confirming it at 30% coverage would take about 204,000 customers in each of two groups.
- **"Not shown to beat random" is not "proven equal to random".** The intervals still allow modest gains or losses.
- Outcomes stop at two weeks. Unsubscribes, returns and repeat sends are not in the data, and a 2008 dataset may not describe customers today.

## Reproduce

Python 3.11. On Windows PowerShell:

~~~powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
~~~

On macOS or Linux use `.venv/bin/python` instead. The app reads the saved reports, so it works without retraining. To rebuild everything (the analysis takes about two minutes on four cores):

~~~powershell
.venv\Scripts\python -m src.analysis
.venv\Scripts\python -m src.charts
.venv\Scripts\python -m nbconvert --execute --to notebook --inplace notebooks/hillstrom.ipynb
.venv\Scripts\python -m pytest -q
~~~

The tests check every result quoted here against the generated reports.

| Path | Contents |
|---|---|
| `src/analysis.py` | Effects, segment comparisons, rankings, email choice and intervals |
| `src/decision.py` | Profit, break-even and recommendation rules |
| `src/charts.py` | Charts on this page |
| `app.py` | Campaign planner |
| `reports/` | Generated results |
