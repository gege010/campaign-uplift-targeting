"""Draw the README charts from reports/*.csv:  python -m src.charts"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.analysis import OUT, RANKERS

FIGURES = OUT / "figures"
BLUE, ORANGE, GREY, INK = "#1f5a92", "#c25a1f", "#8a929b", "#22272e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "savefig.dpi": 150, "savefig.bbox": "tight"})


def interval(ax, x, row, color, label=None, scale=1000):
    ax.errorbar(x, row.effect * scale,
                yerr=[[(row.effect - row.low) * scale], [(row.high - row.effect) * scale]],
                fmt="o", color=color, markersize=9, capsize=0, elinewidth=3, label=label)
    ax.annotate(f"{row.effect * scale:+.1f}", (x, row.effect * scale), xytext=(10, 0),
                textcoords="offset points", va="center", color=color, weight="bold")


def email_effect():
    effects = pd.read_csv(OUT / "arm_effects.csv").query("outcome == 'conversion'")
    segments = pd.read_csv(OUT / "segments.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, width_ratios=[1, 2])
    emails = [("Men's vs none", "Men's email", BLUE), ("Women's vs none", "Women's email", ORANGE)]
    for i, (comparison, label, color) in enumerate(emails):
        interval(a, i, effects[effects.comparison == comparison].iloc[0], color)
        for j, past in enumerate(["Men's only", "Women's only", "Both"]):
            row = segments[(segments.comparison == comparison) & (segments.past_purchases == past)]
            interval(b, j + (i - .5) * .42, row.iloc[0], color, label if j == 0 else None)
    a.set(title="All customers", xticks=[0, 1], xticklabels=["Men's\nemail", "Women's\nemail"],
          xlim=(-.5, 1.6), ylabel="Extra purchases per 1,000 emails")
    b.set(title="By what they bought in the past year", xticks=[0, 1, 2], xlim=(-.5, 2.75),
          xticklabels=["Men's items only", "Women's items only", "Both"])
    b.legend(frameon=False, loc="upper left")
    for ax in (a, b):
        ax.axhline(0, color=INK, linewidth=1)
        ax.grid(axis="y", alpha=.25)
    fig.text(.01, -.04, "Lines are 95% intervals. Compared with customers who got no email, "
             "two weeks after sending.", color="#59616b", fontsize=10)
    fig.savefig(FIGURES / "email_effect.png")
    plt.close(fig)


def ranking_quality():
    qini = pd.read_csv(OUT / "qini.csv").query("design == '5-fold cross-fit'")
    stability = pd.read_csv(OUT / "stability.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    for ax, contrast in zip(axes, ["Men's email", "Women's email", "Any email"]):
        rows = qini[qini.contrast == contrast].set_index("ranker").loc[RANKERS]
        for i, row in enumerate(rows.itertuples()):
            color = GREY if row.low <= 0 <= row.high else BLUE
            ax.plot([row.low, row.high], [i, i], color=color, linewidth=3)
            ax.plot(row.qini, i, "o", color=color, markersize=9)
            splits = stability[(stability.contrast == contrast) & (stability.ranker == row.Index)]
            ax.plot(splits.qini, [i + .28] * len(splits), "|", color=color, markersize=8)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set(title=contrast, yticks=range(len(RANKERS)), yticklabels=RANKERS)
        ax.grid(axis="x", alpha=.25)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Normalized Qini (0 = random order, higher is better)")
    fig.text(.01, -.1, "Lines are 95% intervals. Grey intervals include zero: "
             "not shown to beat random choice.\nTicks repeat the "
             "calculation with six different ways of cutting the data into folds.",
             color="#59616b", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "ranking_quality.png")
    plt.close(fig)


def targeting_curves(ranker="Uplift logistic"):
    policy = pd.read_csv(OUT / "policy.csv").query("ranker == @ranker")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, contrast, color in zip(axes, ["Men's email", "Women's email"], [BLUE, ORANGE]):
        c = policy[policy.contrast == contrast]
        scale = c.pct * 10  # emails sent per 1,000 customers
        ax.fill_between(c.pct, c.low * scale, c.high * scale, color=color, alpha=.15, linewidth=0)
        ax.plot(c.pct, c.effect * scale, color=color, linewidth=2.5, label=ranker)
        ax.plot(c.pct, c.effect.iloc[-1] * scale, "--", color=INK, label="Random choice")
        ax.set(title=contrast, xlabel="Customers emailed (%)", xlim=(5, 100))
        ax.grid(alpha=.25)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Extra purchases per 1,000 customers")
    fig.text(.01, -.04, "Bands are 95% intervals at each coverage.", color="#59616b", fontsize=10)
    fig.savefig(FIGURES / "targeting_curves.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    email_effect()
    ranking_quality()
    targeting_curves()
