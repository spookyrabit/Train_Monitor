"""Car_Proccessing/label_rules.infer_engines_bidirectional (no torch or CLIP needed): an image that could not be
classified (label Unknown, height 0) is never relabelled Diesel Engine and does not pull the median down;
a short real car at an end still becomes Diesel Engine, as before.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Car_Proccessing"))
from label_rules import infer_engines_bidirectional  # noqa: E402


def rows(*cars):
    return [{"filename": f"car_{i:02d}.jpg", "label": label, "height": h} for i, (label, h) in enumerate(cars, 1)]


def labels(cars):
    return [r["label"] for r in infer_engines_bidirectional(rows(*cars))]


def main():
    # A failed image at the front stays Unknown; the real short engine at the back is kept.
    assert labels([("Unknown", 0), ("Boxcar", 600), ("Boxcar", 600), ("Diesel Engine", 450)]) == \
        ["Unknown", "Boxcar", "Boxcar", "Diesel Engine"]
    # A short real car at an end still becomes Diesel Engine (unchanged rule).
    assert labels([("Short Boxcar", 450), ("Boxcar", 600), ("Hopper", 600), ("Boxcar", 600)]) == \
        ["Diesel Engine", "Boxcar", "Hopper", "Boxcar"]
    # The walk passes over a failed last row and still finds the short car before it.
    assert labels([("Boxcar", 600), ("Boxcar", 600), ("Passenger", 450), ("Unknown", 0)]) == \
        ["Boxcar", "Boxcar", "Diesel Engine", "Unknown"]
    # Failed rows don't count in the median: three zeros used to make it 0, so nothing was relabelled.
    assert labels([("Unknown", 0), ("Unknown", 0), ("Unknown", 0), ("Boxcar", 600), ("Short Boxcar", 450)]) == \
        ["Unknown", "Unknown", "Unknown", "Boxcar", "Diesel Engine"]
    # All rows failed: left as they are.
    assert labels([("Unknown", 0), ("Unknown", 0)]) == ["Unknown", "Unknown"]
    assert infer_engines_bidirectional([]) == []
    print("OK")


if __name__ == "__main__":
    main()
