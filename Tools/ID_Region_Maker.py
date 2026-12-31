"""Draw the ID region of each car type on its cropped car pictures.

  python3 Tools/ID_Region_Maker.py                 -> all labels -> Settings/New_car_region.json
  python3 Tools/ID_Region_Maker.py --label Boxcar  -> only the cars labelled Boxcar
  python3 Tools/ID_Region_Maker.py --label Boxcar --merge
                                                   -> also put the averaged box into
                                                      Settings/car_ID_regions.json (backup first)

Import-safe: the OpenCV window and the image work only run in main(), so the pure helpers
below can be imported and tested without cv2.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import ROOT, TEMP_DIR  # noqa: E402

LABELS_FILE = TEMP_DIR / "train_car_labels.csv"
IMAGES_FOLDER = TEMP_DIR / "train_cars_cropped"
OUTPUT_FILE = ROOT / "Settings" / "New_car_region.json"
REGIONS_FILE = ROOT / "Settings" / "car_ID_regions.json"


def normalize_box(start, end, w, h):
    """Drag start and end (pixels, any direction) -> (x1, y1, x2, y2) in 0..1 with x1 <= x2, y1 <= y2."""
    xs = sorted((start[0], end[0]))
    ys = sorted((start[1], end[1]))

    def clamp01(v):
        return min(1.0, max(0.0, v))

    return (clamp01(xs[0] / w), clamp01(ys[0] / h),
            clamp01(xs[1] / w), clamp01(ys[1] / h))


def filter_rows(rows, label=None):
    """The CSV rows with this label (exact match); all rows when label is None."""
    if label is None:
        return list(rows)
    return [r for r in rows if r["label"] == label]


def average_boxes(boxes):
    """List of (x1, y1, x2, y2) -> {"x1", "y1", "x2", "y2"} averaged, as floats."""
    n = len(boxes)
    keys = ("x1", "y1", "x2", "y2")
    return {k: float(sum(b[i] for b in boxes) / n) for i, k in enumerate(keys)}


def merge_regions(regions_file, new_regions):
    """Writes new_regions into regions_file: same-named types are replaced, other types kept.

    The existing file is copied first to <regions_file>.<timestamp>.bak. Returns the backup path
    (None when the file did not exist yet).
    """
    backup = None
    existing = {}
    if os.path.exists(regions_file):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = f"{regions_file}.{stamp}.bak"
        n = 2
        while os.path.exists(backup):
            backup = f"{regions_file}.{stamp}-{n}.bak"
            n += 1
        shutil.copy2(regions_file, backup)
        with open(regions_file) as f:
            existing = json.load(f)
    existing.update(new_regions)
    with open(regions_file, "w") as f:
        json.dump(existing, f, indent=4)
    return backup


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw ID regions for each car type.")
    parser.add_argument("--label", help="only show the cars with this label (exact match)")
    parser.add_argument("--merge", action="store_true",
                        help=f"also write the averaged boxes into {REGIONS_FILE} (backup first)")
    args = parser.parse_args(argv)

    # --- Load data ---
    with open(LABELS_FILE, newline='') as f:
        data = filter_rows(csv.DictReader(f), args.label)
    if not data:
        print(f"No cars with label {args.label!r} in {LABELS_FILE}" if args.label
              else f"No cars in {LABELS_FILE}")
        return 1

    import cv2  # only needed for the window and the images

    # --- Group by label ---
    label_groups = {}
    for row in data:
        label_groups.setdefault(row["label"], []).append(row["filename"])

    print("\n📸 Define ID regions for each label type.")
    print("Instructions:")
    print("  → Click and drag with LEFT mouse button to draw the ID area.")
    print("  → Press ENTER (RETURN) to accept and move to next image.")
    print("  → Press 'r' to reset the selection for the current image.")
    print("  → Press ESC to skip this image.\n")

    # --- State used by the mouse callback ---
    state = {"drawing": False, "start": None, "current_img": None, "roi": None}

    def draw_rectangle(event, x, y, flags, param):
        temp_img = state["current_img"].copy()

        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            state["start"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            cv2.rectangle(temp_img, state["start"], (x, y), (0, 255, 0), 2)
            cv2.imshow("Select ROI", temp_img)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drawing"] = False
            state["roi"] = (state["start"], (x, y))
            cv2.rectangle(temp_img, state["start"], (x, y), (0, 255, 0), 2)
            cv2.imshow("Select ROI", temp_img)

    # --- Results dict: label -> averaged box ---
    results = {}

    for label, filenames in label_groups.items():
        print(f"🟦 Label: {label} ({len(filenames)} examples)")
        boxes = []

        for fname in filenames:
            img_path = os.path.join(IMAGES_FOLDER, fname)
            if not os.path.exists(img_path):
                print(f"⚠️ Missing {img_path}, skipping.")
                continue

            img = cv2.imread(img_path)
            if img is None:
                print(f"⚠️ Could not read {img_path}, skipping.")
                continue

            h, w = img.shape[:2]

            state["current_img"] = img.copy()
            state["roi"] = None

            cv2.namedWindow("Select ROI", cv2.WINDOW_NORMAL)
            cv2.setMouseCallback("Select ROI", draw_rectangle)

            while True:
                cv2.imshow("Select ROI", state["current_img"])
                key = cv2.waitKey(1) & 0xFF

                if key == 13:  # ENTER
                    if state["roi"] is not None:
                        boxes.append(normalize_box(*state["roi"], w, h))
                        print(f"✅ Saved ROI for {fname}")
                        break
                    else:
                        print("⚠️ No ROI selected, skipping.")
                        break
                elif key == ord('r'):
                    state["roi"] = None
                    state["current_img"] = img.copy()
                    print("↩️  Reset current selection.")
                elif key == 27:  # ESC
                    print("⏭️  Skipped this image.")
                    break

            cv2.destroyAllWindows()

        if boxes:
            results[label] = average_boxes(boxes)
            print(f"📊 Averaged box for {label}: {results[label]}")
        else:
            print(f"⚠️ No boxes selected for {label}")

    # --- Save results ---
    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n✅ Saved averaged region definitions → {OUTPUT_FILE}")

    if args.merge:
        if not results:
            print(f"Nothing to merge; {REGIONS_FILE} is unchanged.")
            return 0
        backup = merge_regions(REGIONS_FILE, results)
        if backup:
            print(f"🗂  Backup of the old file → {backup}")
        print(f"✅ Merged {', '.join(results)} into {REGIONS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
