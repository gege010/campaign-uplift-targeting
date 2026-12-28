# Methods in plain language

**Effect of an email.** Customers were assigned at random, so the purchase rate with an email minus the rate without it estimates what the email caused. The 95% interval uses the normal approximation for a difference in means.

**Comparing segments.** One interval above zero and another that touches zero do not prove that two segments differ. So the effect in a segment is subtracted from the effect among all other customers, with its own interval. Six such gaps are examined, which makes a false alarm more likely. A gap is only called solid if it also clears a wider interval (Bonferroni correction).

**Uplift.** Uplift is the change in one customer's chance of buying because of the email. It cannot be observed directly, since nobody is both emailed and not emailed. It has to be estimated from similar customers in both groups.

**The four rankings.**

- *Response model*: a logistic regression for the chance of buying when emailed. This is the common baseline. It finds likely buyers, including those who would buy anyway.
- *Uplift logistic*: two logistic regressions, one trained on emailed customers and one on the control group. The score is the difference between their predictions. This design is called a T-learner.
- *Uplift forest*: the same idea with random forests, which can pick up non-linear patterns.
- *Uplift on visits*: the logistic version trained on website visits. Visits are about 16 times as common as purchases, so there is more signal to learn from. It is still judged on purchases.

**Cross-fitting.** The data is cut into five parts. Models trained on four parts score the fifth, and this repeats until everyone has a score from models that never saw them. All 64,000 customers can then be used for evaluation. Scores are turned into ranks within each part because each part has its own models.

**Other fold cuts.** Which customers land in which part is random. The whole cross-fitting is repeated with six different cuts to see how much Qini moves for that reason alone.

**Choosing an email per customer.** A rule that switches some customers from the men's to the women's email can only change the result for those customers. Among them the two emails were still randomly assigned, so their purchase rates can be compared directly. The gain per customer in the whole audience is the share switched × (women's rate − men's rate among the switched). The two model rules choose with cross-fitted logistic regressions, one per email.

**Qini.** Sort customers from highest to lowest score, then track how many extra purchases accumulate as more of them are emailed. Qini measures the area between that curve and the straight line of a random order, scaled so that a perfect order scores 1. Its interval resamples customers 300 times with the scores held fixed.

**Targeting curve.** At each share of customers, the effect is measured inside the selected group and compared with the effect across everyone, which is what a random pick would achieve on average. Its interval resamples customers 2,000 times with the ranking held fixed. The intervals leave out the uncertainty from retraining the models.

**Profit.** Extra purchases × margin − emails × cost. The break-even cost per email is effect × margin.

**Next test size.** The follow-up would compare a targeted 30% with a random 30% and count purchases across each whole group. It assumes 5% two-sided significance and 80% power.

## The first evaluation

The first version of this project used one 70/30 split with 19,200 test customers. It is still computed so the earlier result can be traced:

| Ranking, any email | Normalized Qini on the 70/30 split |
|---|---:|
| Response model | 0.027 (-0.077 to 0.116) |
| Uplift logistic | -0.000 (-0.111 to 0.089) |
| Uplift forest | -0.030 (-0.130 to 0.055) |
| Uplift on visits | 0.089 (0.002 to 0.182) |

The original logistic and forest scores are unchanged. Their intervals moved slightly because the resampling draws differ. The visits ranking looks positive on this split, but its interval includes zero once all customers are evaluated by cross-fitting.
