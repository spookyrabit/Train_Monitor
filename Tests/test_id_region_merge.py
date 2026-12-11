"""Tools/ID_Region_Maker.merge_regions: writes the new box into a copy of Settings/car_ID_regions.json, keeps the other types, backs up the old file first."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Tools"))
import ID_Region_Maker as maker  # noqa: E402
from ID_Region_Maker import REGIONS_FILE, normalize_box  # noqa: E402


def main():
    real = REPO / REGIONS_FILE  # only read here; the merge runs on a temp copy
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "car_ID_regions.json"
        shutil.copy(real, target)
        original = json.loads(target.read_text())
        new_box = normalize_box((120, 60), (20, 10), 200, 100)  # a reversed drag
        new_regions = {"Boxcar": dict(zip(("x1", "y1", "x2", "y2"), new_box))}

        backup = maker.merge_regions(str(target), new_regions)
        assert backup and Path(backup).exists(), backup
        assert json.loads(Path(backup).read_text()) == original, "backup is the old file"

        merged = json.loads(target.read_text())
        assert merged["Boxcar"] == new_regions["Boxcar"], merged["Boxcar"]
        assert list(merged) == list(original), "same types, same order"
        for label in original:
            if label != "Boxcar":
                assert merged[label] == original[label], label

        # A second merge makes a second backup and does not overwrite the first.
        backup2 = maker.merge_regions(str(target), {"Hopper": new_regions["Boxcar"]})
        assert backup2 != backup and Path(backup2).exists() and Path(backup).exists()
        assert json.loads(target.read_text())["Hopper"] == new_regions["Boxcar"]

        # No file yet: nothing to back up, the file is created.
        fresh = Path(tmp) / "new_regions.json"
        assert maker.merge_regions(str(fresh), new_regions) is None
        assert json.loads(fresh.read_text()) == new_regions
    print("merge regions ok")


if __name__ == "__main__":
    main()
