"""Split_Panorama on a synthetic panorama of bright cars with dark gaps (needs OpenCV and scipy; skipped without them).

N cars give N segments in split_metadata.csv, each boundary within a few px of a drawn gap,
and one car_NN.jpg per segment. The outputs go into a temp TEMP folder, never the repo's.
"""
import csv
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Image_Prep"))

try:
    import cv2
    import scipy  # noqa: F401
except ImportError as err:
    print(f"SKIPPED: {err}")
    sys.exit(0)

import numpy as np  # noqa: E402
import Split_Panorama as sp  # noqa: E402

CARS, CAR_W, GAP_W, H = 6, 420, 24, 200
TOLERANCE = 6  # px; the profile is smoothed over SAVGOL_WINDOW columns


def make_panorama():
    """Cars side by side from the first column to the last, a dark gap between each pair.
    Returns (image, gap centres)."""
    width = CARS * CAR_W + (CARS - 1) * GAP_W
    img = np.full((H, width, 3), 25, np.uint8)
    rng = np.random.default_rng(7)
    centres = []
    x = 0
    for i in range(CARS):
        shade = 170 + 12 * i  # cars differ a little, as real ones do
        img[:, x:x + CAR_W] = (shade, shade - 30, shade - 60)
        img[:, x:x + CAR_W] += rng.integers(0, 6, (H, CAR_W, 1), dtype=np.uint8)  # faint paint noise
        x += CAR_W
        if i < CARS - 1:
            centres.append(x + GAP_W // 2)
            x += GAP_W
    return img, centres


def main():
    img, centres = make_panorama()
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp) / "TEMP"
        temp.mkdir()
        pano = temp / "pano.png"
        cv2.imwrite(str(pano), img)
        rows = sp.main(input_path=pano, temp_dir=temp)

        with open(temp / "split_metadata.csv", newline="") as f:
            on_disk = list(csv.reader(f))
        assert on_disk[0] == ["car_id", "x1", "x2", "width_px", "filename"], on_disk[0]
        assert [r[1:3] for r in on_disk[1:]] == [[str(r[1]), str(r[2])] for r in rows[1:]], "csv differs from main()'s rows"

        cars = rows[1:]
        assert len(cars) == CARS, f"{len(cars)} segments for {CARS} cars: {cars}"
        inner = [c[2] for c in cars[:-1]]  # where each car but the last ends
        for got, want in zip(inner, centres):
            assert abs(got - want) <= TOLERANCE, f"split at {got}, gap centre at {want}"
        assert cars[0][1] == 0 and cars[-1][2] == img.shape[1], (cars[0], cars[-1])
        for car_id, x1, x2, w, name in cars:
            assert w == x2 - x1, (x1, x2, w)
            picture = cv2.imread(str(temp / "train_cars" / name))
            assert picture is not None and picture.shape[1] == w, (name, None if picture is None else picture.shape)
        for name in ("train_car_boundaries.jpg", "edge_profile.png"):
            assert (temp / name).is_file(), name
    print("OK")


if __name__ == "__main__":
    main()
