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
TOP_DIFF_THRESHOLD = 85                     # threshold for detecting top of car
IMAGE_EXTENSIONS = (".jpg", ".png", ".jpeg")


def detect_top_bottom(img):
    """Detect approximate top and bottom crop boundaries of a train car image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # --- TOP DETECTION ---
    bg_rows = gray[0:10, :]
    bg_mean = np.mean(bg_rows, axis=0)

    top = 0
    for y in range(h):
        row = gray[y, :]
        diff = np.mean(np.abs(row - bg_mean))
        if diff > TOP_DIFF_THRESHOLD:
            top = max(0, y - TOP_PADDING)
            break

    # --- BOTTOM DETECTION (RAIL) ---
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_strength = np.abs(sobel_y).sum(axis=1)
    edge_thresh = RAIL_THRESHOLD_RATIO * np.max(edge_strength)

    bottom = h - 1
    for y in range(h - 1, -1, -1):
        if edge_strength[y] > edge_thresh:
            bottom = min(h, y + BOTTOM_PADDING)
            break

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
