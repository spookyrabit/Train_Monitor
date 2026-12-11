"""ID rules for Read_IDs: which regions to read and how their texts become one ID (no OCR imports, so testable anywhere).

A rule (Settings/car_ID_rules.json, per car type) has:
  regions_to_use    how many of the car's regions (main first, then second location) are read
  join_mode         "concat" or "underscore": how the texts are joined for strategy "all"
  combine_strategy  "all"         join every text
                    "first"       the first region's text, even if empty
                    "first_valid" the first region whose cleaned text is not empty; the next region is
                                  read only when the one before gave nothing
"""
import re

FIRST_VALID = "first_valid"


def clean_text(raw_text):
    return re.sub(r'[^A-Za-z0-9]+', '', raw_text).strip()


def get_rule(rules, label):
    return rules.get(label, rules.get("Unknown", {}))


def read_regions(rule, crops, read_fn):
    """Reads the regions the rule uses with read_fn(index, crop) -> text; returns the texts in region order.

    Regions beyond regions_to_use are not read. With "first_valid" the reading stops at the first
    region that gave a usable text.
    """
    limit = rule.get("regions_to_use", len(crops))
    stop_at_valid = rule.get("combine_strategy", "all") == FIRST_VALID
    texts = []
    for idx, crop in enumerate(crops[:limit]):
        text = read_fn(idx, crop)
        texts.append(text)
        if stop_at_valid and clean_text(text):
            break
    return texts


def apply_car_rules(rules, label, raw_texts):
    """The cleaned ID for a car type from its regions' texts ("" if there is none)."""
    rule = get_rule(rules, label)
    regions_to_use = rule.get("regions_to_use", len(raw_texts))
    join_mode = rule.get("join_mode", "concat")
    combine_strategy = rule.get("combine_strategy", "all")

    selected_texts = raw_texts[:regions_to_use]
    if not selected_texts:
        return ""

    if combine_strategy == "first":
        combined = selected_texts[0]
    elif combine_strategy == FIRST_VALID:
        combined = next((t for t in selected_texts if clean_text(t)), "")
    else:
        combined = "_".join(selected_texts) if join_mode == "underscore" else "".join(selected_texts)

    return clean_text(combined)
