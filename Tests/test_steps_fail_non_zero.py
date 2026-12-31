"""Label.main and Read_IDs.main return 1 on a real failure (no pictures folder, every picture failed, no labels
CSV) so the run is not saved as done; a folder with no pictures gives a header-only CSV and 0.
torch, CLIP and easyocr are tiny fakes (no models load). Needs OpenCV, Pillow and tqdm; skipped without them.
"""
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Car_Proccessing"))

try:
    import cv2  # noqa: F401
    import tqdm  # noqa: F401
    from PIL import Image
except ImportError as err:
    print(f"SKIPPED: {err}")
    sys.exit(0)


def broken_classify(path, category):
    raise RuntimeError("model failed")


def main():
    sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["clip"] = types.SimpleNamespace(load=lambda *a, **k: (None, None))
    sys.modules["easyocr"] = types.SimpleNamespace(Reader=lambda *a, **k: None)
    import Label as L
    import Read_IDs as RI

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        empty, cars = tmp / "empty", tmp / "cars"
        empty.mkdir()
        cars.mkdir()
        Image.new("RGB", (400, 120), (90, 90, 90)).save(cars / "car_01.jpg")

        # Label.py
        L.OUTPUT_CSV = tmp / "labels.csv"
        L.INPUT_FOLDER = tmp / "missing"
        assert L.main() == 1 and not L.OUTPUT_CSV.exists(), "no pictures folder must fail with no CSV"
        L.INPUT_FOLDER = empty
        assert L.main() == 0
        assert L.OUTPUT_CSV.read_text().splitlines() == [",".join(L.FIELDNAMES)], "empty train = header-only CSV"
        L.INPUT_FOLDER, L.classify_image_with_height = cars, broken_classify
        assert L.main() == 1, "every picture failed but the step passed"

        # Read_IDs.py
        RI.OUTPUT_FOLDER, RI.CSV_OUTPUT = tmp / "filtered", tmp / "ids.csv"
        RI.LABELS_CSV = tmp / "no_labels.csv"
        assert RI.main() == 1, "no labels CSV must fail"
        RI.LABELS_CSV = L.OUTPUT_CSV
        RI.INPUT_FOLDER = tmp / "missing"
        assert RI.main() == 1 and not RI.CSV_OUTPUT.exists(), "no pictures folder must fail with no CSV"
        RI.INPUT_FOLDER = empty
        assert RI.main() == 0 and RI.CSV_OUTPUT.read_text().splitlines() == ["filename,Car_Type,ID"]
        RI.INPUT_FOLDER, RI.process_car = cars, lambda f, label: 1 / 0
        assert RI.main() == 1, "every car failed but the step passed"
    print("OK")


if __name__ == "__main__":
    main()
