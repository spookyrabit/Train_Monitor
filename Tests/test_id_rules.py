"""ID rules (Car_Proccessing/id_rules.py): which regions are read and how their texts become one ID.

No OCR or OpenCV needed. Covers the new "first_valid" strategy and the real rules for Diesel Engine and Boxcar.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Car_Proccessing"))
import id_rules as R  # noqa: E402

REAL_RULES = json.loads((REPO / "Settings" / "car_ID_rules.json").read_text())


def reader(texts):
    """A fake region reader: returns texts[idx] and records which regions were read."""
    calls = []

    def read(idx, crop):
        calls.append(idx)
        return texts[idx]
    return read, calls


def main():
    # 1. clean_text keeps letters and digits only.
    assert R.clean_text(" ab-12 .cd ") == "ab12cd" and R.clean_text("-- ..") == ""

    # 2. apply_car_rules, first_valid: the first region with a usable text wins; none -> "".
    rules = {"X": {"regions_to_use": 2, "combine_strategy": R.FIRST_VALID}}
    assert R.apply_car_rules(rules, "X", ["AB 12", "CD34"]) == "AB12"
    assert R.apply_car_rules(rules, "X", ["", "CD34"]) == "CD34"
    assert R.apply_car_rules(rules, "X", ["--", "CD34"]) == "CD34", "text that cleans to nothing must not count"
    assert R.apply_car_rules(rules, "X", ["", "  "]) == ""
    assert R.apply_car_rules(rules, "X", []) == ""
    rules["X"]["regions_to_use"] = 1
    assert R.apply_car_rules(rules, "X", ["", "CD34"]) == "", "regions beyond regions_to_use are not used"

    # 3. The older strategies behave as before.
    first = {"F": {"regions_to_use": 2, "combine_strategy": "first"}}
    assert R.apply_car_rules(first, "F", ["", "CD34"]) == "", '"first" takes the first region even if empty'
    alln = {"A": {"regions_to_use": 3, "join_mode": "concat", "combine_strategy": "all"},
            "U": {"regions_to_use": 3, "join_mode": "underscore", "combine_strategy": "all"}}
    assert R.apply_car_rules(alln, "A", ["a-1", "b2"]) == "a1b2"
    assert R.apply_car_rules(alln, "U", ["a1", "b2"]) == "a1b2"   # cleaning drops the underscore
    assert R.apply_car_rules(alln, "A", ["a1", "b2", "c3", "d4"]) == "a1b2c3"
    assert R.apply_car_rules(alln, "Other", ["a1", "b2"]) == "a1b2", "no rule at all: every text, joined"
    assert R.apply_car_rules({"Unknown": {"regions_to_use": 1, "combine_strategy": "all"}}, "Other", ["z9", "y8"]) == "z9"

    # 4. read_regions: first_valid reads the next region only when the previous gave nothing.
    rule = {"regions_to_use": 2, "combine_strategy": R.FIRST_VALID}
    read, calls = reader(["AB12", "CD34"])
    assert R.read_regions(rule, ["c0", "c1"], read) == ["AB12"] and calls == [0]
    read, calls = reader(["", "CD34"])
    assert R.read_regions(rule, ["c0", "c1"], read) == ["", "CD34"] and calls == [0, 1]
    read, calls = reader(["--", "CD34"])
    assert R.read_regions(rule, ["c0", "c1"], read) == ["--", "CD34"] and calls == [0, 1]
    read, calls = reader(["", ""])
    assert R.read_regions(rule, ["c0", "c1"], read) == ["", ""] and calls == [0, 1]

    # 5. read_regions never reads more regions than regions_to_use; the other strategies read them all.
    read, calls = reader(["a", "b", "c"])
    assert R.read_regions({"regions_to_use": 1, "combine_strategy": "all"}, ["c0", "c1", "c2"], read) == ["a"] and calls == [0]
    read, calls = reader(["a", "b", "c"])
    assert R.read_regions({"regions_to_use": 3, "combine_strategy": "all"}, ["c0", "c1", "c2"], read) == ["a", "b", "c"]
    read, calls = reader(["a", "b", "c"])
    assert R.read_regions({"regions_to_use": 3, "combine_strategy": "first"}, ["c0", "c1"], read) == ["a", "b"], "fewer crops than regions_to_use"
    read, calls = reader(["a", "b"])
    assert R.read_regions({}, ["c0", "c1"], read) == ["a", "b"], "no regions_to_use: all crops"

    # 6. The real Diesel Engine rule: the second-location text is used when the main region reads nothing.
    diesel = REAL_RULES["Diesel Engine"]
    assert diesel["combine_strategy"] == R.FIRST_VALID and diesel["regions_to_use"] >= 2
    assert R.apply_car_rules(REAL_RULES, "Diesel Engine", ["", "UP 8123"]) == "UP8123"
    assert R.apply_car_rules(REAL_RULES, "Diesel Engine", ["BNSF 5", "UP 8123"]) == "BNSF5"
    # A car with one region reads the same as before (the text of that region, cleaned).
    for label in ("Boxcar", "Hopper"):
        assert R.apply_car_rules(REAL_RULES, label, ["ab 12-3"]) == "ab123", label
    print("OK")


if __name__ == "__main__":
    main()
