"""Tools/ID_Region_Maker.normalize_box: a reversed drag gives the same box, corners are clamped to 0..1."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Tools"))
from ID_Region_Maker import normalize_box, average_boxes  # noqa: E402


def main():
    w, h = 200, 100
    forward = normalize_box((20, 10), (120, 60), w, h)
    assert forward == (0.1, 0.1, 0.6, 0.6), forward

    # Drag right-to-left and bottom-to-top: same box as the forward drag.
    assert normalize_box((120, 60), (20, 10), w, h) == forward
    assert normalize_box((120, 10), (20, 60), w, h) == (0.1, 0.1, 0.6, 0.6)
    assert normalize_box((20, 60), (120, 10), w, h) == forward

    # Outside the picture (mouse past the edge) is clamped to 0..1.
    assert normalize_box((-30, -5), (250, 120), w, h) == (0.0, 0.0, 1.0, 1.0)
    assert normalize_box((250, 120), (-30, -5), w, h) == (0.0, 0.0, 1.0, 1.0)
    x1, y1, x2, y2 = normalize_box((300, 40), (150, 80), w, h)
    assert (x1, y1, x2, y2) == (0.75, 0.4, 1.0, 0.8), (x1, y1, x2, y2)

    # Averaging keeps x1 <= x2 and y1 <= y2 when every input box is normalised.
    avg = average_boxes([normalize_box((120, 60), (20, 10), w, h), normalize_box((20, 10), (60, 30), w, h)])
    expected = {"x1": 0.1, "y1": 0.1, "x2": 0.45, "y2": 0.45}
    assert all(abs(avg[k] - expected[k]) < 1e-9 for k in expected), avg
    print("box normalise ok")


if __name__ == "__main__":
    main()
