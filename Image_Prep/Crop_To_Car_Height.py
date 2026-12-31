"""Crop each car picture to the car's height: from just above the car's top to just below the rail.

Reads TEMP/train_cars/*; writes TEMP/train_cars_cropped/ (same file names) and
TEMP/train_cars_cropped/debug_visual/ (the top line in green, the bottom line in red).
`detect_top_bottom` and `crop_box` work on one picture; `crop_all` does a folder; `main()` runs it on TEMP.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import TEMP_DIR  # noqa: E402

# ======================
# SETTINGS
# ======================
INPUT_FOLDER = TEMP_DIR / "train_cars"            # one picture per car, from Split_Panorama
OUTPUT_FOLDER = TEMP_DIR / "train_cars_cropped"   # height-cropped pictures
TOP_PADDING = 20                            # pixels to add above detected top
BOTTOM_PADDING = 10                         # pixels to add below detected rail
RAIL_THRESHOLD_RATIO = 0.99                 # fraction of max Sobel response to detect rail
TOP_PIXEL_DIFF = 40                         # a pixel differs from the sky when any colour channel is this far off
TOP_ROW_SHARE = 0.5                         # the car's top is the first row where this share of pixels differs
MIN_CAR_SHARE = 0.35                        # a car is at least this share of the picture's height; the rail is searched below that
IMAGE_EXTENSIONS = (".jpg", ".png", ".jpeg")


def detect_top_bottom(img):
    """Approximate top and bottom crop rows of a train car picture.

    Top: the first row below the top 10 rows where most pixels differ in colour from those rows (the sky) (colour, not
    brightness, so a white roof under a pale blue sky still counts). Bottom: the strongest horizontal edge
    (the rail) at least MIN_CAR_SHARE of the height below the top, so a bright roof line is never taken
    for the rail. With no room below the top for a car, bottom is returned equal to top (crop_box falls back).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # --- TOP DETECTION ---
    colour = img.astype(np.int16)
    bg_rows = 10
    bg_mean = colour[0:bg_rows].mean(axis=0)
    differs = (np.abs(colour[bg_rows:] - bg_mean).max(axis=2) > TOP_PIXEL_DIFF).mean(axis=1)
    car_rows = np.flatnonzero(differs >= TOP_ROW_SHARE)
    top = max(0, bg_rows + int(car_rows[0]) - TOP_PADDING) if car_rows.size else 0

    # --- BOTTOM DETECTION (RAIL) ---
    search_from = top + int(MIN_CAR_SHARE * h)
    if search_from >= h:
        return top, top
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_strength = np.abs(sobel_y).sum(axis=1)[search_from:]
    rail_rows = np.flatnonzero(edge_strength > RAIL_THRESHOLD_RATIO * edge_strength.max())
    if not rail_rows.size:  # flat below the car: no rail to find
        return top, top
    bottom = min(h, search_from + int(rail_rows[-1]) + BOTTOM_PADDING)
    return top, bottom


def crop_box(img):
    """(top, bottom, fallback) rows to keep. fallback=True: the detected crop was too small, keep the whole picture."""
    h, w = img.shape[:2]
    top, bottom = detect_top_bottom(img)
    top = max(0, min(top, h - 1))
    bottom = max(top + 1, min(bottom, h))
    if bottom - top <= 1 or w <= 1:
        return 0, h, True
    return top, bottom, False


def crop_all(in_dir=INPUT_FOLDER, out_dir=OUTPUT_FOLDER):
    """Crop every picture in in_dir into out_dir, with a debug picture each. Returns (total, fallback count)."""
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    debug_dir = out_dir / "debug_visual"
    os.makedirs(debug_dir, exist_ok=True)

    total = fallbacks = 0
    for fname in tqdm(sorted(os.listdir(in_dir))):
        if not fname.lower().endswith(IMAGE_EXTENSIONS):
            continue
        img = cv2.imread(str(in_dir / fname))
        if img is None:
            print(f"⚠️ Skipping {fname}: could not read image file.")
            continue

        total += 1
        h = img.shape[0]
        top, bottom, fallback = crop_box(img)
        if fallback:
            print(f"⚠️ {fname}: invalid crop (h={h}) — saving original image instead.")
            fallbacks += 1
        cropped = img[top:bottom, :]

        if cv2.imwrite(str(out_dir / fname), cropped):
            print(f"✅ {fname}: saved (crop height={cropped.shape[0]}px, original height={h}px)")
        else:
            print(f"❌ Failed to save image: {fname}")

        vis = img.copy()
        cv2.line(vis, (0, top), (vis.shape[1]-1, top), (0, 255, 0), 2)
        cv2.line(vis, (0, bottom), (vis.shape[1]-1, bottom), (0, 0, 255), 2)
        if fallback:
            cv2.putText(vis, "FALLBACK USED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.imwrite(str(debug_dir / fname), vis)
    return total, fallbacks


def main(in_dir=INPUT_FOLDER, out_dir=OUTPUT_FOLDER):
    total, fallbacks = crop_all(in_dir, out_dir)
    print("\nHeight cropping complete.")
    print(f"Cropped images saved in: {out_dir}")
    print(f"Debug visualizations saved in: {Path(out_dir) / 'debug_visual'}")
    print(f"Total images processed: {total}")
    print(f"Fallback (full image used): {fallbacks}")
    print(f"Effective success rate: {100 * (1 - fallbacks / max(1, total)):.1f}%")


if __name__ == "__main__":
    main()
