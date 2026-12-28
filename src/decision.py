"""Turn measured effects into money and a plain recommendation."""


def profit_per_1000(effect, coverage, margin, cost):
    """Incremental profit per 1,000 customers in the audience when `coverage` get an email."""
    return 1000 * coverage * (effect * margin - cost)


def break_even_cost(effect, margin):
    """Highest cost per email at which the campaign still pays for itself."""
    return effect * margin


def verdict(low, high, threshold=0.0):
    """Compare a 95% interval with a threshold."""
    if low > threshold:
        return "yes"
    if high < threshold:
        return "no"
    return "unclear"


def recommend(everyone, chosen, margin, cost):
    """Recommendation from two rows of reports/policy.csv.

    everyone: row at 100% coverage. chosen: row at the coverage the budget allows.
    Returns (status, headline, explanation).
    """
    pays = verdict(everyone.low * margin, everyone.high * margin, cost)
    if pays == "no":
        return ("stop", "Do not send this email at this cost",
                "Even the high end of the estimated effect does not cover the cost per email.")
    if pays == "unclear":
        return ("test", "Not enough evidence that this email pays for itself",
                "The cost per email falls inside the uncertainty range of its value. "
                "Test on a small random group before a full send.")
    if chosen.pct == 100:
        return ("go", "Email everyone",
                "The low end of the estimated effect already covers the cost per email.")
    ranking = verdict(chosen.gap_low, chosen.gap_high)
    if ranking == "yes":
        return ("test", f"Test this ranking on {chosen.pct:.0f}% of customers against a random pick",
                "The ranking beat random choice at this coverage in this data. Many rankings and "
                "coverages were compared, so confirm it in a new experiment first.")
    if ranking == "no":
        return ("go", f"Pick the {chosen.pct:.0f}% at random, not with this ranking",
                "This ranking did worse than random choice at this coverage.")
    return ("go", f"Pick the {chosen.pct:.0f}% at random",
            "Emailing pays, but there is not enough evidence that this ranking "
            "finds better customers than random choice.")
