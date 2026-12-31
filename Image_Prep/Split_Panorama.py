"""Split the train panorama into one picture per car.

Reads PANORAMA_FILE; writes, in TEMP/: train_car_boundaries.jpg, train_cars/car_NN.jpg,
split_metadata.csv (car_id, x1, x2, width_px, filename) and edge_profile.png.
The steps are plain functions so they can be tested on their own; `main()` runs them in order.
"""
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import PANORAMA_FILE, TEMP_DIR  # noqa: E402

# === CONFIG ===
GAUSS_BLUR = 5
SAVGOL_WINDOW = 101
SAVGOL_POLY = 3
MIN_PEAK_DISTANCE = 150
MIN_PEAK_PROMINENCE = 10
EDGE_THRESHOLD_FRACTION = 0.55   # relative threshold factor
MIN_SEGMENT_WIDTH_RATIO = 0.5
SUSTAINED_COLS = 10
PADDING = 140
# A panorama narrower than this cannot hold a car (a short clip, or a train that barely moved): stop with a message.
MIN_PANORAMA_WIDTH = MIN_PEAK_DISTANCE


def savgol_window(n):
    """SAVGOL_WINDOW, or the largest odd window that fits n columns (scipy refuses a window longer than the data).
    None when n is too short for any window above SAVGOL_POLY."""
    window = min(SAVGOL_WINDOW, n if n % 2 else n - 1)
    return window if window > SAVGOL_POLY else None


def edge_profile(img):
    """Mean horizontal edge strength of each column, smoothed. One value per panorama column."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (GAUSS_BLUR, GAUSS_BLUR), 0)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    column_profile = np.abs(sobelx).mean(axis=0)
    window = savgol_window(len(column_profile))
    if window is None:
        return column_profile  # too few columns to smooth
    return savgol_filter(column_profile, window, SAVGOL_POLY)


def edge_threshold(smoothed):
    """Returns (threshold, base_level, peak_level) for a smoothed profile."""
    base_level = np.percentile(smoothed, 20)
    peak_level = np.percentile(smoothed, 95)
    threshold = base_level + EDGE_THRESHOLD_FRACTION * (peak_level - base_level)

    # adaptive sanity rescaling
    if threshold > peak_level:
        threshold = (base_level + peak_level) / 2
    if threshold < base_level + 0.1 * (peak_level - base_level):
        threshold = base_level + 0.15 * (peak_level - base_level)
    return threshold, base_level, peak_level


def find_train_range(smoothed, threshold):
    """(train_start, train_end) in panorama columns, padded by PADDING and kept inside the panorama."""
    train_start = 0
    for i in range(len(smoothed) - SUSTAINED_COLS):
        if all(smoothed[i:i + SUSTAINED_COLS] < threshold):
            train_start = i
            break

    train_end = len(smoothed)
    for i in range(len(smoothed) - SUSTAINED_COLS, 0, -1):
        if all(smoothed[i - SUSTAINED_COLS:i] < threshold):
            train_end = i
            break

    train_start = max(0, train_start - PADDING)
    train_end = min(len(smoothed), train_end + PADDING)
    return train_start, train_end


def find_split_peaks(train_profile, threshold, base_level, peak_level):
    """Columns (inside train_profile) where one car ends and the next starts. Raises RuntimeError if none."""
    prominence_val = (peak_level - base_level) * 0.25
    peaks, _ = find_peaks(train_profile, distance=MIN_PEAK_DISTANCE, prominence=prominence_val)
    peaks = [p for p in peaks if train_profile[p] >= threshold]

    if not peaks:
        print("[WARN] No peaks found with current threshold — retrying with relaxed settings...")
        relax_prom = prominence_val * 0.5
        relax_thresh = base_level + 0.2 * (peak_level - base_level)
        peaks, _ = find_peaks(train_profile, distance=MIN_PEAK_DISTANCE, prominence=relax_prom)
        peaks = [p for p in peaks if train_profile[p] >= relax_thresh]
        print(f"[INFO] Retry found {len(peaks)} peaks (relaxed threshold={relax_thresh:.1f})")
        if not peaks:
            raise RuntimeError("No peaks found after relaxed retry — image may be flat or contrastless.")
    return peaks


def find_boundaries(peaks, train_width):
    """Car boundaries from the split peaks, with too-narrow pieces dropped.

    Returns (boundaries, median_w): boundaries run from 0 to train_width (columns inside the train range).
    """
    boundaries = [0] + sorted(peaks) + [train_width]
    widths = np.diff(boundaries)

    # === MEDIAN WIDTH AND OUTLIER FILTER ===
    if len(widths) > 2:
        median_w = np.median(sorted(widths)[1:-1])
    else:
        median_w = np.median(widths) if len(widths) else 0

    filtered_boundaries = [boundaries[0]]
    for i in range(1, len(boundaries)):
        w = boundaries[i] - filtered_boundaries[-1]
        if w >= median_w * MIN_SEGMENT_WIDTH_RATIO:
            filtered_boundaries.append(boundaries[i])

    boundaries = filtered_boundaries
    print(f"[INFO] {len(boundaries)-1} car segments detected after cleanup.")
    print(f"[INFO] Estimated median car width ≈ {median_w:.1f}px")

    # === MERGE TOO-SMALL SEGMENTS IF CARS ARE UNIFORM ===
    widths = np.diff(boundaries)
    if len(widths) > 5:
        std_ratio = np.std(widths) / np.mean(widths)
        if std_ratio < 0.2:
            # if cars are fairly uniform, remove spurious internal splits
            new_bounds = [boundaries[0]]
            for i in range(1, len(boundaries)):
                if (boundaries[i] - new_bounds[-1]) >= 0.6 * median_w:
                    new_bounds.append(boundaries[i])
            boundaries = new_bounds
            print(f"[INFO] Uniform-length heuristic applied — reduced to {len(boundaries)-1} cars.")
    return boundaries, median_w


def save_cars(train_img, boundaries, median_w, train_start, out_dir):
    """Writes car_NN.jpg into out_dir. Returns the CSV rows (header first); x1/x2 are panorama columns."""
    csv_data = [["car_id", "x1", "x2", "width_px", "filename"]]
    car_num = 1
    for i in range(len(boundaries) - 1):
        x1, x2 = int(boundaries[i]), int(boundaries[i + 1])
        w = x2 - x1
        if w < median_w * MIN_SEGMENT_WIDTH_RATIO:
            continue
        out_file = f"car_{car_num:02d}.jpg"
        cv2.imwrite(os.path.join(out_dir, out_file), train_img[:, x1:x2])
        csv_data.append([car_num, x1 + train_start, x2 + train_start, w, out_file])
        print(f"Saved: {out_file} ({w}px wide)")
        car_num += 1
    return csv_data


def save_profile_plot(smoothed, peaks, train_start, train_end, path):
    """Debug plot of the edge profile, the split peaks and the padded train range."""
    import matplotlib
    matplotlib.use("Agg")  # file only; no window
    import matplotlib.pyplot as plt
    plt.figure(figsize=(14, 6))
    plt.plot(smoothed, label="Smoothed profile", color="orange")
    plt.scatter([p + train_start for p in peaks],
                [smoothed[p + train_start] for p in peaks],
                c='red', s=40, label="Peaks")
    plt.axvline(train_start, color='green', linestyle='--', label="Train start (padded)")
    plt.axvline(train_end, color='green', linestyle='--', label="Train end (padded)")
    plt.title("v12e: Train Car Boundaries (Adaptive Threshold + Uniform Merge)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main(input_path=PANORAMA_FILE, temp_dir=TEMP_DIR):
    """Split the panorama at input_path; outputs go into temp_dir (see the module docstring)."""
    temp_dir = Path(temp_dir)
    out_dir = temp_dir / "train_cars"
    out_vis = temp_dir / "train_car_boundaries.jpg"
    out_csv = temp_dir / "split_metadata.csv"
    os.makedirs(out_dir, exist_ok=True)

    img = cv2.imread(str(input_path))
    if img is None:
        raise FileNotFoundError(f"Cannot open {input_path}")
    if img.shape[1] < MIN_PANORAMA_WIDTH:
        raise SystemExit(f"[ERROR] The panorama {input_path} is {img.shape[1]} px wide, too narrow to hold a car "
                         f"(under {MIN_PANORAMA_WIDTH} px; a very short clip, or the train barely moved). No cars split.")

    smoothed = edge_profile(img)
    threshold, base_level, peak_level = edge_threshold(smoothed)
    print(f"[INFO] Adjusted EDGE_THRESHOLD = {threshold:.2f} (base={base_level:.1f}, peak={peak_level:.1f})")

    train_start, train_end = find_train_range(smoothed, threshold)
    print(f"[INFO] Train range with padding: {train_start} → {train_end}")
    train_profile = smoothed[train_start:train_end]
    train_img = img[:, train_start:train_end]

    peaks = find_split_peaks(train_profile, threshold, base_level, peak_level)
    boundaries, median_w = find_boundaries(peaks, train_end - train_start)

    vis = train_img.copy()
    for i, x in enumerate(boundaries):
        color = (0, 255, 0) if i in (0, len(boundaries)-1) else (0, 0, 255)
        cv2.line(vis, (int(x), 0), (int(x), vis.shape[0]), color, 2)
    cv2.imwrite(str(out_vis), vis)
    print(f"Saved visualization → {out_vis}")

    csv_data = save_cars(train_img, boundaries, median_w, train_start, out_dir)
    with open(out_csv, "w", newline="") as f:
        csv.writer(f).writerows(csv_data)
    print(f"Metadata saved → {out_csv}")

    save_profile_plot(smoothed, peaks, train_start, train_end, temp_dir / "edge_profile.png")
    return csv_data


if __name__ == "__main__":
    main()
