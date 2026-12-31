import os
import json
import csv
import cv2
import torch
import numpy as np
import easyocr
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import ROOT, TEMP_DIR  # noqa: E402
from id_rules import apply_car_rules, get_rule, read_regions  # noqa: E402

# =======================================
# GPU AUTO-FALLBACK HANDLER
# =======================================
def init_easyocr():
    use_gpu = False
    if torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability(0)
            if major >= 7:
                print(f"🟢 GPU detected (Compute {major}.{minor}) — using GPU mode.")
                use_gpu = True
            else:
                print(f"⚠️ GPU detected (Compute {major}.{minor}) — unsupported. Using CPU mode.")
        except Exception as e:
            print(f"⚠️ GPU query failed: {e}")
            use_gpu = False
    else:
        print("ℹ️ No CUDA device found — running on CPU.")

    try:
        reader = easyocr.Reader(['en'], gpu=use_gpu)
    except Exception as e:
        print(f"❌ GPU init failed ({e.__class__.__name__}: {e}) — retrying CPU.")
        reader = easyocr.Reader(['en'], gpu=False)
        use_gpu = False

    print(f"✅ OCR Engine ready → {'GPU' if use_gpu else 'CPU'} mode")
    return reader

# =======================================
# SETTINGS
# =======================================
INPUT_FOLDER = TEMP_DIR / "train_cars_cropped"
LABELS_CSV = TEMP_DIR / "train_car_labels.csv"
OUTPUT_FOLDER = TEMP_DIR / "train_cars_filtered"
CSV_OUTPUT = TEMP_DIR / "Train_car_IDs.csv"

SETTINGS_DIR = ROOT / "Settings"
REGION_FILE_MAIN = "car_ID_regions.json"
REGION_FILE_SECOND = "car_ID_regions_second_location.json"
RULES_FILE = "car_ID_rules.json"


# =======================================
# SETTINGS FILES (never invented: a missing or broken file stops the run)
# =======================================
class SettingsError(Exception):
    """A Settings file is missing, is not valid JSON, or is not a JSON object."""


def load_settings_json(path):
    path = Path(path)
    if not path.exists():
        raise SettingsError(f"Missing settings file {path}")
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise SettingsError(f"Could not read settings file {path}: {e}") from e
    if not isinstance(data, dict):
        raise SettingsError(f"Settings file {path} must hold a JSON object, not {type(data).__name__}")
    return data


def load_settings(settings_dir=SETTINGS_DIR):
    """(main regions, second-location regions, rules) from settings_dir; raises SettingsError."""
    settings_dir = Path(settings_dir)
    return tuple(load_settings_json(settings_dir / name)
                 for name in (REGION_FILE_MAIN, REGION_FILE_SECOND, RULES_FILE))


try:
    REGIONS_MAIN, REGIONS_SECOND, RULES = load_settings()
except SettingsError as e:
    sys.exit(f"[FATAL] {e}")

reader = init_easyocr()

# =======================================
# LOAD LABELS (SAFE)
# =======================================
def load_labels(csv_path):
    """filename -> car type from Label.py's CSV. A missing or unreadable CSV raises (no placeholder is written)."""
    label_map = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            fname = (row.get("filename") or "").strip()
            label = (row.get("label") or "").strip() or "Unknown"
            if fname:
                label_map[fname] = label
    print(f"✅ Loaded {len(label_map)} label entries.")
    return label_map

# =======================================
# REGION HANDLING
# =======================================
def extract_text_regions(image, label):
    h, w = image.shape[:2]
    regions_to_check = []

    if label in REGIONS_MAIN:
        regions_to_check.append(REGIONS_MAIN[label])
    elif "Unknown" in REGIONS_MAIN:
        regions_to_check.append(REGIONS_MAIN["Unknown"])

    if label in REGIONS_SECOND:
        regions_to_check.append(REGIONS_SECOND[label])

    crops = []
    for r in regions_to_check:
        try:
            x1, y1, x2, y2 = int(r["x1"] * w), int(r["y1"] * h), int(r["x2"] * w), int(r["y2"] * h)
            crops.append(image[y1:y2, x1:x2])
        except Exception as e:
            print(f"[WARN] Bad region for {label}: {e}")
    return crops if crops else [image]  # fallback to whole image

# =======================================
# IMAGE PREPROCESSING
# =======================================
def preprocess_image(img, allow_color=False):
    if not allow_color:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    return img

# =======================================
# OCR PROCESS
# =======================================
def process_car(filename, label):
    path = os.path.join(INPUT_FOLDER, filename)
    if not os.path.exists(path):
        print(f"⚠️ Missing file: {filename}")
        return ""

    image = cv2.imread(path)
    if image is None:
        print(f"⚠️ Failed to load: {filename}")
        return ""

    rule = get_rule(RULES, label)
    allow_color = rule.get("allow_color", False)
    crops = extract_text_regions(image, label)

    def read_region(idx, crop):
        """OCR of one region plus its debug overlay. A failure gives "" so the region numbers stay in place."""
        try:
            proc = preprocess_image(crop, allow_color)
            results = reader.readtext(proc)
            merged_text = " ".join([t[1] for t in results])

            # Debug overlay
            debug = crop.copy()
            for (bbox, text, conf) in results:
                pts = np.array(bbox, dtype=np.int32)
                cv2.polylines(debug, [pts], True, (0, 255, 0), 2)
                cv2.putText(debug, text, (pts[0][0], pts[0][1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"{filename[:-4]}_region{idx+1}.jpg"), debug)
            return merged_text
        except Exception as e:
            print(f"[ERROR] OCR failure on {filename} region {idx+1}: {e}")
            return ""

    raw_texts = read_regions(rule, crops, read_region)
    final_id = apply_car_rules(RULES, label, raw_texts)
    return final_id or "UNKNOWN"

# =======================================
# MAIN LOOP
# =======================================
def main():
    """Reads the ID of every car picture and writes CSV_OUTPUT. Returns the exit code: 0 when the CSV is
    written (no pictures = a valid empty CSV), 1 when the run failed (no labels CSV, the pictures could not
    be listed, every car failed, or the CSV could not be written), so the video is not saved as done."""
    try:
        label_map = load_labels(LABELS_CSV)
    except (OSError, csv.Error) as e:
        print(f"[FATAL] Could not read the labels CSV {LABELS_CSV} (did Label.py run?): {e}")
        return 1
    try:
        image_files = sorted(f for f in os.listdir(INPUT_FOLDER) if f.lower().endswith(('.jpg', '.png')))
    except OSError as e:
        print(f"[FATAL] Could not list images in {INPUT_FOLDER}: {e}")
        return 1
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print(f"🟩 Processing {len(image_files)} cars...")
    all_rows, errors = [], 0
    for filename in image_files:
        label = label_map.get(filename, "Unknown")
        print(f"🟩 {filename} → {label}")
        try:
            id_text = process_car(filename, label)
        except Exception as e:
            print(f"❌ Error on {filename}: {e}")
            id_text, errors = "UNKNOWN", errors + 1
        all_rows.append([filename, label, id_text])

    try:
        os.makedirs(os.path.dirname(CSV_OUTPUT), exist_ok=True)
        with open(CSV_OUTPUT, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "Car_Type", "ID"])
            writer.writerows(all_rows)
    except OSError as e:
        print(f"[FATAL] Could not write output CSV {CSV_OUTPUT}: {e}")
        return 1
    print(f"🖼️ Overlays saved → {OUTPUT_FOLDER}")
    if image_files and errors == len(image_files):
        print(f"[FATAL] Every one of the {errors} cars failed.")
        return 1
    print(f"✅ Finished → {CSV_OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
