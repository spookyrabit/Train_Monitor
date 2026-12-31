"""Read_IDs.main run from another folder: it uses the repo's own Settings/ and writes no Settings/ or TEMP/
into the current folder (needs OpenCV; skipped without it). easyocr and torch are tiny fakes, no models load.
"""
import csv
import json
import os
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Car_Proccessing"))

try:
    import cv2
except ImportError:
    print("SKIPPED: OpenCV (cv2) is not installed for this Python")
    sys.exit(0)

import numpy as np  # noqa: E402

BOX = [[0, 0], [5, 0], [5, 5], [0, 5]]


class FakeReader:
    def readtext(self, image):
        return [(BOX, "ab12", 0.9)]


def main():
    sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["easyocr"] = types.SimpleNamespace(Reader=lambda *a, **k: FakeReader())
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cwd, work = tmp / "elsewhere", tmp / "work"
        cwd.mkdir()
        (work / "cropped").mkdir(parents=True)
        cv2.imwrite(str(work / "cropped" / "car_01.jpg"), np.full((120, 400, 3), 128, np.uint8))
        (work / "labels.csv").write_text("filename,label,confidence,height,height_category\n"
                                         "car_01.jpg,Boxcar,0.8,120,Short\n")
        os.chdir(cwd)
        try:
            import Read_IDs as RI
            assert RI.SETTINGS_DIR == REPO / "Settings", RI.SETTINGS_DIR
            assert RI.REGIONS_MAIN == json.loads((REPO / "Settings" / "car_ID_regions.json").read_text())
            assert RI.RULES == json.loads((REPO / "Settings" / "car_ID_rules.json").read_text())
            RI.INPUT_FOLDER, RI.LABELS_CSV = work / "cropped", work / "labels.csv"
            RI.OUTPUT_FOLDER, RI.CSV_OUTPUT = work / "filtered", work / "ids.csv"
            RI.main()
        finally:
            os.chdir(old_cwd)
        assert list(cwd.iterdir()) == [], f"files made in the current folder: {list(cwd.iterdir())}"
        with open(work / "ids.csv", newline="") as f:
            assert list(csv.reader(f)) == [["filename", "Car_Type", "ID"], ["car_01.jpg", "Boxcar", "ab12"]]
        assert (work / "filtered" / "car_01_region1.jpg").exists()

        # A missing labels CSV stops the run; no placeholder file is written.
        RI.LABELS_CSV = work / "missing.csv"
        try:
            RI.main()
            raise AssertionError("main() went on without a labels CSV")
        except SystemExit as e:
            assert "labels CSV" in str(e.code), e.code
        assert not (work / "missing.csv").exists(), "placeholder labels CSV written"
    print("OK")


if __name__ == "__main__":
    main()
