"""cv2.minAreaRect on drawn rectangles gives the right tilt after normalize_angle (needs OpenCV; skipped without it).

The raw angle depends on the OpenCV version (a level rectangle gives 0, 90, -90 or 180); the normalised one must not.
"""
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Prep"))

try:
    import cv2
except ImportError:
    print("SKIPPED: OpenCV (cv2) is not installed for this Python")
    sys.exit(0)

import numpy as np  # noqa: E402
from align_angle import normalize_angle, MIN_ROTATE_ANGLE  # noqa: E402


def rect_polygon(w, h, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    pts = [[300 + dx * c - dy * s, 300 + dx * s + dy * c] for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
    return np.round(np.array(pts)).astype(np.int32).reshape(-1, 1, 2)


def main():
    print("OpenCV", cv2.__version__)
    for w, h in ((200, 60), (60, 200)):                     # long side horizontal, then vertical
        for deg in (0, 3, -3, 10, -10, 30, -30, 40):
            raw = cv2.minAreaRect(rect_polygon(w, h, deg))[2]
            got = normalize_angle(raw)
            assert abs(got - deg) < 0.6, f"{w}x{h} tilted {deg}: raw {raw}, normalised {got}"
        level = normalize_angle(cv2.minAreaRect(rect_polygon(w, h, 0))[2])
        assert abs(level) < MIN_ROTATE_ANGLE, f"level {w}x{h} rectangle reads as {level}"
    print("OK")


if __name__ == "__main__":
    main()
