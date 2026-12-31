"""Read_IDs.process_car with the real Settings and a fake OCR reader (needs OpenCV; skipped without it).

Diesel Engine: the main region reads nothing -> the second-location text is the ID; the main region reads a
text -> the second region is not read at all; both empty -> UNKNOWN. Boxcar: one region, one read.
easyocr and torch are replaced by tiny fakes, so no models are loaded.
"""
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
    """readtext() returns the next prepared answer (a list of texts) and counts the calls."""

    def __init__(self):
        self.answers, self.calls = [], 0

    def readtext(self, image):
        texts = self.answers[self.calls] if self.calls < len(self.answers) else []
        self.calls += 1
        return [(BOX, t, 0.9) for t in texts]


def main():
    fake = FakeReader()
    sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["easyocr"] = types.SimpleNamespace(Reader=lambda *a, **k: fake)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "TEMP" / "train_cars_cropped").mkdir(parents=True)
        (tmp / "TEMP" / "train_cars_filtered").mkdir()
        for name in ("diesel.png", "box.png"):
            cv2.imwrite(str(tmp / "TEMP" / "train_cars_cropped" / name), np.full((120, 400, 3), 128, np.uint8))
        import Read_IDs as RI   # reads the real repo Settings/
        RI.INPUT_FOLDER = tmp / "TEMP" / "train_cars_cropped"
        RI.OUTPUT_FOLDER = tmp / "TEMP" / "train_cars_filtered"

        def run(filename, label, answers):
            fake.answers, fake.calls = answers, 0
            return RI.process_car(filename, label), fake.calls

        overlay = lambda n: (tmp / "TEMP" / "train_cars_filtered" / n).exists()  # noqa: E731

        # Diesel: main region empty, second region reads the number.
        assert run("diesel.png", "Diesel Engine", [[], ["UP", "8123"]]) == ("UP 8123".replace(" ", ""), 2)
        # Text that cleans to nothing counts as empty.
        assert run("diesel.png", "Diesel Engine", [["--"], ["UP", "8123"]]) == ("UP8123", 2)
        # Main region reads a text: the second region is not read.
        for f in (tmp / "TEMP" / "train_cars_filtered").glob("*"):
            f.unlink()
        assert run("diesel.png", "Diesel Engine", [["BNSF", "5"], ["UP", "8123"]]) == ("BNSF5", 1)
        assert overlay("diesel_region1.jpg") and not overlay("diesel_region2.jpg"), "second region was read for nothing"
        # Both empty: UNKNOWN.
        assert run("diesel.png", "Diesel Engine", [[], []]) == ("UNKNOWN", 2)
        # Boxcar: one region, one read, text unchanged by the new code.
        assert run("box.png", "Boxcar", [["ab", "12-3"]]) == ("ab123", 1)
        assert run("box.png", "Hopper", [["x9"]]) == ("x9", 1)
    print("OK")


if __name__ == "__main__":
    main()
