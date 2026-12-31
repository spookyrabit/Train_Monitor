"""Label rules for Label.py without torch or CLIP imports, so they can be tested anywhere.

A row is one car as Label.py stores it: filename, label, confidence, height (px), height_category.
A car image that could not be classified is stored with height 0 ("failed" row).
"""
ENGINE_LABEL = "Diesel Engine"
SHORT_FACTOR = 0.9  # a car under 90% of the median height counts as short


def is_failed(row):
    """True for a row whose image could not be read (no height)."""
    try:
        return float(row.get("height", 0)) <= 0
    except (TypeError, ValueError):
        return True


def infer_engines_bidirectional(results):
    """Guess diesel engines at both ends of the train.

    Walks in from each end and relabels short cars as ENGINE_LABEL until the first car that is not short.
    Failed rows are left as they are: they count neither in the median nor as short, and the walk passes over them.
    """
    heights = sorted(r["height"] for r in results if not is_failed(r))
    if not heights:
        return results
    limit = heights[len(heights) // 2] * SHORT_FACTOR

    for ordered in (results, reversed(results)):
        for r in ordered:
            if is_failed(r):
                continue
            if r["height"] < limit:
                r["label"] = ENGINE_LABEL
            else:
                break
    return results
