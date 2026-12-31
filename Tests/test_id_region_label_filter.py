"""Tools/ID_Region_Maker --label: only the CSV rows of that label are used; an unknown label stops with exit 1."""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Tools"))
import ID_Region_Maker as maker  # noqa: E402

ROWS = [
    {"filename": "car_001.jpg", "label": "Boxcar"},
    {"filename": "car_002.jpg", "label": "Diesel Engine"},
    {"filename": "car_003.jpg", "label": "Boxcar"},
]


def main():
    assert [r["filename"] for r in maker.filter_rows(ROWS, "Boxcar")] == ["car_001.jpg", "car_003.jpg"]
    assert [r["filename"] for r in maker.filter_rows(ROWS, "Diesel Engine")] == ["car_002.jpg"]
    assert maker.filter_rows(ROWS, "boxcar") == [], "label match is exact"
    assert len(maker.filter_rows(ROWS)) == len(ROWS), "no label = all rows"

    # main() with a label that has no rows: exit code 1, no window opened (cv2 is not imported yet).
    real_labels = maker.LABELS_FILE
    with tempfile.TemporaryDirectory() as tmp:
        labels = Path(tmp) / "train_car_labels.csv"
        labels.write_text("filename,label\n" + "".join(f"{r['filename']},{r['label']}\n" for r in ROWS))
        maker.LABELS_FILE = labels
        try:
            assert maker.main(["--label", "Hopper"]) == 1
        finally:
            maker.LABELS_FILE = real_labels
    print("label filter ok")


if __name__ == "__main__":
    main()
