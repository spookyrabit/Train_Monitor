"""Settings/car_ID_rules.json matches the ID regions that exist (no dead config).

Each car type's regions_to_use cannot be more than its regions (main + second location), and a car type with a
second-location region must use it: that is the Diesel bug, where the second region was read and thrown away.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Car_Proccessing"))
from id_rules import FIRST_VALID  # noqa: E402

SETTINGS = REPO / "Settings"
STRATEGIES = {"all", "first", FIRST_VALID}


def load(name):
    return json.loads((SETTINGS / name).read_text())


def main():
    rules = load("car_ID_rules.json")
    main_regions = load("car_ID_regions.json")
    second_regions = load("car_ID_regions_second_location.json")

    for label, rule in rules.items():
        assert rule.get("combine_strategy", "all") in STRATEGIES, (label, rule)
        assert rule.get("join_mode", "concat") in ("concat", "underscore"), (label, rule)
        # Read_IDs reads the car's own main region (or the Unknown one) plus its second-location region.
        available = (1 if (label in main_regions or "Unknown" in main_regions) else 0) + (1 if label in second_regions else 0)
        assert rule["regions_to_use"] <= available, f"{label}: regions_to_use {rule['regions_to_use']} but only {available} region(s) exist"

    for label in second_regions:
        rule = rules.get(label, rules.get("Unknown"))
        assert rule["regions_to_use"] >= 2, f"{label} has a second-location region its rule never uses"
        assert rule.get("combine_strategy", "all") != "first", f"{label}: strategy 'first' throws the second region's text away"
    for label in second_regions:
        assert label in main_regions, f"{label} has a second-location region but no main one"
    print("OK")


if __name__ == "__main__":
    main()
