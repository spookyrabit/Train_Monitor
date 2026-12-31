"""Crop_To_Car_Height on drawn cars (needs OpenCV; skipped without it).

detect_top_bottom: a bright car above a strong horizontal rail line gives a top TOP_PADDING above the car's roof
and a bottom BOTTOM_PADDING below the rail. crop_all crops a folder once per picture and writes a debug picture
for each; a picture with no room for a car below the found top keeps its full height and counts as a fallback.
A white car under a pale blue sky, whose roof line is a stronger edge than the rail (as in real sunny videos),
is cropped from its roof to the rail, not to a thin band at the roof. A flat picture (no rail) falls back.
"""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Image_Prep"))

try:
    import cv2
    import tqdm  # noqa: F401
except ImportError as err:
    print(f"SKIPPED: {err}")
    sys.exit(0)

import numpy as np  # noqa: E402
import Crop_To_Car_Height as cc  # noqa: E402

W, H = 400, 260
ROOF, CAR_BOTTOM = 70, 190          # rows of the drawn car body
RAIL_TOP, RAIL_BOTTOM = 205, 210    # rows of the drawn rail (rail_bottom excluded)


def make_car():
    img = np.full((H, W, 3), 30, np.uint8)
    img[ROOF:CAR_BOTTOM, 20:W - 20] = (150, 150, 150)
    img[RAIL_TOP:RAIL_BOTTOM, :] = (255, 255, 255)
    return img


def make_sunny_car():
    """White car under a deep blue sky on bright grass: the roof line is the strongest edge in the picture,
    and the dim rail is the strongest edge below the car."""
    img = np.full((H, W, 3), (200, 120, 40), np.uint8)   # BGR sky
    img[150:, :] = (200, 210, 200)                       # bright grass
    img[ROOF:CAR_BOTTOM, 10:W - 10] = (235, 235, 235)
    img[RAIL_TOP:RAIL_BOTTOM, :] = (150, 150, 150)
    return img


def make_upside_down():
    """No crop fits: the strongest horizontal edge (the "rail") is near the top, the "roof" near the bottom,
    so the bottom is found above the top."""
    img = np.full((H, W, 3), 130, np.uint8)
    img[0:5] = 60
    img[5:10] = 200   # top rows: a full-width 140-step edge, the strongest in the picture (each row stays near their mean)
    img[H - 10:] = 255  # 125 from the top rows' mean: counts as the roof, but a weaker edge than the top one
    return img


def main():
    car_top, car_bottom = top, bottom = cc.detect_top_bottom(make_car())
    assert top == ROOF - cc.TOP_PADDING, f"top {top}, roof at {ROOF}"
    want_bottom = RAIL_BOTTOM + cc.BOTTOM_PADDING
    assert abs(bottom - want_bottom) <= 2, f"bottom {bottom}, rail ends at {RAIL_BOTTOM}"

    top, bottom = cc.detect_top_bottom(make_sunny_car())
    assert top == ROOF - cc.TOP_PADDING, f"sunny car: top {top}, roof at {ROOF}"
    assert abs(bottom - want_bottom) <= 2, f"sunny car: bottom {bottom}, rail ends at {RAIL_BOTTOM}"

    for flat in (np.full((200, 300, 3), 90, np.uint8), np.zeros((1, 1, 3), np.uint8)):
        assert cc.crop_box(flat)[2], f"a flat {flat.shape[:2]} picture should fall back to the full picture"

    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "train_cars", Path(tmp) / "train_cars_cropped"
        src.mkdir()
        cv2.imwrite(str(src / "car_01.jpg"), make_car())
        cv2.imwrite(str(src / "car_02.png"), make_upside_down())
        (src / "notes.txt").write_text("not a picture")

        calls = []
        real = cc.detect_top_bottom
        cc.detect_top_bottom = lambda img: calls.append(1) or real(img)
        try:
            total, fallbacks = cc.crop_all(src, out)
        finally:
            cc.detect_top_bottom = real
        assert (total, fallbacks) == (2, 1), (total, fallbacks)
        assert len(calls) == 2, f"detect_top_bottom ran {len(calls)} times for 2 pictures"

        car = cv2.imread(str(out / "car_01.jpg"))
        assert car is not None and abs(car.shape[0] - (car_bottom - car_top)) <= 1 and car.shape[1] == W, car.shape
        flat = cv2.imread(str(out / "car_02.png"))
        assert flat is not None and flat.shape[:2] == (H, W), "the fallback did not keep the full picture"
        for name in ("car_01.jpg", "car_02.png"):
            assert (out / "debug_visual" / name).is_file(), name
        assert not (out / "notes.txt").exists()
    print("OK")


if __name__ == "__main__":
    main()
