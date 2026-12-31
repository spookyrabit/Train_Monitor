#!/usr/bin/env python3
"""
Align_Video.py
---------------------------------------
Estimates and corrects train video tilt by analyzing frame geometry.
Uses two indicators:
  (1) Dominant rectangular shapes on the train body
  (2) Horizontal line segments (the visible rail) near the bottom of the frame

The rail angle is used when a rail is found; otherwise the body angle alone (clamped to +-RAIL_MAX_ANGLE).
The angle rules are in align_angle.py.

Creates: TEMP/first_rotated_preview.jpg and overwrites the input video with an aligned version,
unless the tilt is under MIN_ROTATE_ANGLE: then the video stays as it is.
The input is replaced only when every frame was written and the aligned file reads back; else exit 1, input untouched.
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os
import sys

from align_angle import (RAIL_MAX_ANGLE, ANGLE_SAMPLE_FRAMES, MIN_ROTATE_ANGLE, normalize_angle,
                         sample_frame_indexes, choose_angle, needs_rotation)

# -------------------------
# CONFIGURATION
# -------------------------
VIDEO_PATH = "train.mp4"
TEMP_DIR = Path("TEMP")
TEMP_DIR.mkdir(exist_ok=True)
OUTPUT_PREVIEW = TEMP_DIR / "first_rotated_preview.jpg"

# Detection params
MIN_RECT_AREA = 250
RECT_APPROX_EPS = 0.05
MIN_ASPECT = 0.05
MAX_ASPECT = 20.0
MIN_SOLIDITY = 0.1
RAIL_REGION_HEIGHT_RATIO = 0.35  # bottom 35% of frame used to detect rail lines
FRAME_COUNT_SLACK = 2  # frames a video's header count may be off by (container rounding)
FORCE_CPU = False

# -------------------------
# HELPER FUNCTIONS
# -------------------------
def has_cuda():
    try:
        if FORCE_CPU:
            return False
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        return False

def edges_cpu(gray):
    edges = cv2.Canny(gray, 80, 200)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.bilateralFilter(gray, 5, 75, 75)
    return gray

def find_rectangles(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_RECT_AREA:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, RECT_APPROX_EPS * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        xs = approx[:, 0, 0]
        ys = approx[:, 0, 1]
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        w = float(x2 - x1)
        h = float(y2 - y1)
        if h <= 0 or w <= 0:
            continue
        aspect = w / h
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < MIN_SOLIDITY:
            continue
        rects.append(approx)
    return rects

def compute_frame_body_angle(rects):
    angles = []
    for poly in rects:
        # The tilt is the rectangle's angle modulo 90, whichever side OpenCV calls its width.
        angles.append(normalize_angle(cv2.minAreaRect(poly)[2]))
    return np.median(angles) if len(angles) > 0 else None

def compute_rail_angle(gray):
    """Detect near-horizontal lines near the bottom of the frame."""
    h, w = gray.shape
    bottom_region = gray[int(h * (1 - RAIL_REGION_HEIGHT_RATIO)):, :]
    edges = cv2.Canny(bottom_region, 100, 200)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=w // 5, maxLineGap=15)
    if lines is None:
        return None
    frame_angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):  # (N,1,4) in OpenCV 4, (N,4) in OpenCV 5
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < RAIL_MAX_ANGLE:
            frame_angles.append(a)
    return np.median(frame_angles) if len(frame_angles) > 0 else None

# -------------------------
# MAIN
# -------------------------
def estimate_angle(video_path):
    """The tilt of the video in degrees (0.0 if nothing was found). The same video always gives the same angle."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    body_angles = []
    rail_angles = []

    for idx in sample_frame_indexes(total_frames, ANGLE_SAMPLE_FRAMES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = preprocess(frame)
        edges = edges_cpu(gray)

        rects = find_rectangles(edges)
        body_angle = compute_frame_body_angle(rects)
        rail_angle = compute_rail_angle(gray)

        if body_angle is not None:
            body_angles.append(body_angle)
        if rail_angle is not None:
            rail_angles.append(rail_angle)

    cap.release()

    angle, source = choose_angle(rail_angles, body_angles)
    if source == "rail":
        print(f"[INFO] Using rail angle ({len(rail_angles)} frames): {angle:.2f}°")
    elif source == "body":
        print(f"[INFO] No rail found; using body angle ({len(body_angles)} frames, limit ±{RAIL_MAX_ANGLE}°): {angle:.2f}°")
    else:
        print("[INFO] No rail and no train body found: angle 0.00°")
    return angle


def save_preview(video_path):
    """Writes the first frame of the video to OUTPUT_PREVIEW."""
    cap = cv2.VideoCapture(str(video_path))
    ret, preview = cap.read()
    cap.release()
    if ret and not cv2.imwrite(str(OUTPUT_PREVIEW), preview):
        raise RuntimeError(f"Cannot save preview {OUTPUT_PREVIEW}")


def main():
    use_cuda = has_cuda()
    print(f"[INFO] CUDA available: {use_cuda} (not used in this step)")
    print(f"[INFO] Analyzing: {VIDEO_PATH}")

    combined_angle = estimate_angle(VIDEO_PATH)
    print(f"[INFO] Estimated dominant train angle: {combined_angle:.2f}°")

    if not needs_rotation(combined_angle):
        save_preview(VIDEO_PATH)
        print(f"[INFO] Tilt is under {MIN_ROTATE_ANGLE}°: video left as it is.")
        return 0

    # -------------------------
    # Apply rotation (corrected sign)
    # -------------------------
    problem = rotate_video(VIDEO_PATH, combined_angle)
    if problem:
        print(f"[ERROR] {problem}. {VIDEO_PATH} was left as it is.")
        return 1
    print(f"[INFO] Saved verified aligned video → {Path(VIDEO_PATH).absolute()}")
    print(f"[INFO] Overwrote input safely with aligned version.")
    return 0


def frames_close(got, want, share=0.0):
    """True when got frames is about want: within FRAME_COUNT_SLACK frames, or share of want if that is more."""
    return want > 0 and got > 0 and abs(got - want) <= max(FRAME_COUNT_SLACK, int(want * share))


def check_aligned(path, written):
    """Reads the new file back. Returns why it can't replace the video, or None when it opens,
    has the `written` frames (within FRAME_COUNT_SLACK) and its first frame reads."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return f"the aligned video {path} does not open"
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not frames_close(count, written):
            return f"the aligned video {path} has {count} frames, {written} were written"
        if not cap.read()[0]:
            return f"the first frame of the aligned video {path} does not read"
    finally:
        cap.release()
    return None


def rotate_video(video_path, angle):
    """Writes video_path rotated by angle into <name>.aligned.mp4 and replaces video_path with it only when
    every frame was written and the new file reads back. Returns None, or why nothing was replaced
    (the .aligned.mp4 file is then removed and video_path is untouched)."""
    safe_path = Path(video_path).with_suffix(".aligned.mp4")
    try:
        problem = _write_rotated(video_path, safe_path, angle)
        if problem is None:
            os.replace(safe_path, video_path)
    finally:
        safe_path.unlink(missing_ok=True)  # left only by a failed or interrupted write
    if problem is None:
        save_preview(video_path)
    return problem


def _write_rotated(video_path, safe_path, angle):
    """Writes the rotated frames to safe_path and checks the file. Returns None, or why it can't replace video_path."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out = cv2.VideoWriter(str(safe_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    opened = out.isOpened()
    written = 0
    try:
        if opened:
            print(f"[INFO] Rotating {frame_count} frames by {angle:+.2f}°...")
            rot_mat = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
            bar = tqdm(total=frame_count or None, desc="Aligning")
            while True:  # read to the end: the reported count can be 0 or a little off
                ret, frame = cap.read()
                if not ret:
                    break
                out.write(cv2.warpAffine(frame, rot_mat, (width, height),
                                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
                written += 1
                bar.update(1)
            bar.close()
    finally:
        cap.release()
        out.release()

    problem = None
    if not opened:
        problem = f"the video writer for {safe_path} did not open"
    elif written == 0:
        problem = f"no frame of {video_path} could be read"
    elif frame_count and not frames_close(written, frame_count, share=0.01):
        # The source's header count can be off by more on a long video, so 1% is allowed here.
        problem = f"only {written} of {frame_count} frames of {video_path} were read"
    if problem is None:
        problem = check_aligned(safe_path, written)
    return problem


if __name__ == "__main__":
    sys.exit(main())
