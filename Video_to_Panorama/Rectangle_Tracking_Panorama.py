#!/usr/bin/env python3
"""
Shapes_Track_Panorama.py

Post-alignment rectangle tracking and panorama generation:

1) Reads a pre-aligned video
2) Detects rectangles per frame
3) Tracks motion using rectangle matching
4) Produces:
   - debug tracking preview
   - panorama strip image: every frame adds a strip as wide as the train moved (|ema_dx| px),
     so cars keep their real proportions at any train speed
   - metadata CSV
"""

import cv2
import numpy as np
import math
import sys
from pathlib import Path
from tqdm import tqdm
import csv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import PANORAMA_FILE  # noqa: E402
from panorama_io import PanoramaBuffer, StripWidths, MIN_STEP_PX, reading_order, save_image  # noqa: E402

# =========================
# USER-TUNABLE PARAMETERS
# =========================
VIDEO_PATH = "train.mp4"

# Rectangle detection / tracking
DETECT_DOWNSCALE = 0.45
MIN_RECT_AREA = 250
MAX_MATCH_DIST = 80.0
MAX_POINT_DX = 120.0
MAX_ANGLE_DEG = 30.0

# Polygon approximation factor
RECT_APPROX_EPS = 0.07
MIN_ASPECT = 0.5
MAX_ASPECT = 10.0
MIN_SOLIDITY = 0.1

# Panorama sampling
SCAN_X = 0.5
# Each frame's strip is |ema_dx| px wide (the distance the train moved since the last frame);
# a frame with less movement than MIN_STEP_PX adds none (train stopped, or no train yet / any more:
# NO_MATCH_HOLD_FRAMES frames without motion at the slit set the speed to 0).
# MIN_STEP_PX comes from panorama_io. The slit around SCAN_X must hold the largest step one frame can
# have: the flow speed is clamped to MAX_POINT_DX, so no strip is wider than MAX_STRIP_WIDTH.
MAX_STRIP_WIDTH = int(MAX_POINT_DX) + 1
# Only sizes the panorama buffer (frames x this); it does not cut anything.
TYPICAL_STRIP_WIDTH = 35

# Preview / debug
SHOW_PREVIEW = False
PREVIEW_FPS = 30
DRAW_MATCHES = True
DRAW_RECTS = True

# GPU
FORCE_CPU = False

# EMA smoothing
EMA_ALPHA = 0.25
# After this many frames in a row with no train motion at the slit, the train counts as gone (left the frame, or
# stopped): the speed drops to 0, so those frames add no strip. A shorter gap keeps the last speed,
# so a frame or two without motion in the middle of a train does not cut distance out of the panorama.
NO_MATCH_HOLD_FRAMES = 5

# Train speed from dense optical flow in a band around the slit (SCAN_X). Rectangle matches alone gave a speed
# on real hand-held videos while no train was in view (tree branches kept matching), which added empty scene
# to the panorama. The flow sees only what moves through the slit.
FLOW_BAND = 0.2         # band width around SCAN_X, as a share of the frame width
FLOW_MIN_PX = 2.0       # a pixel moves when its horizontal flow is at least this (full-size px per frame)
FLOW_MIN_SHARE = 0.03   # the train is at the slit when at least this share of the band moves

# Output files
DEBUG_VIDEO = "TEMP/debug_shapetrack.mp4"
OUTPUT_PANORAMA = str(PANORAMA_FILE)  # PNG: JPEG fails above 65,500 px wide
OUTPUT_META = "TEMP/panorama_meta.csv"

# =========================
# Utility: CUDA detection
def has_cuda():
    try:
        if FORCE_CPU:
            return False
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        return False

USE_CUDA = has_cuda()
cuda_canny = None
if USE_CUDA:
    try:
        cuda_canny = cv2.cuda.createCannyEdgeDetector(50,150)
    except Exception:
        USE_CUDA = False
        cuda_canny = None

def edges_cpu(gray):
    return cv2.Canny(gray,80,200)
def edges_cuda(gray):
    gpu = cv2.cuda_GpuMat()
    gpu.upload(gray)
    edges_gpu = cuda_canny.detect(gpu)
    return edges_gpu.download()

# -------------------------
# Rectangle detection
# -------------------------
def find_rectangles(frame, min_area, eps_factor=RECT_APPROX_EPS):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray,5,75,75)
    if USE_CUDA and cuda_canny:
        edges = edges_cuda(gray)
    else:
        edges = edges_cpu(gray)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c,True)
        approx = cv2.approxPolyDP(c, eps_factor*peri, True)
        if len(approx) !=4 or not cv2.isContourConvex(approx):
            continue
        xs = approx[:,0,0]; ys = approx[:,0,1]
        x1,y1,x2,y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        w,h = x2-x1, y2-y1
        if h<=0 or w<=0:
            continue
        aspect = w/h
        if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull) if hull is not None else 0
        solidity = area/hull_area if hull_area>0 else 0
        if solidity<MIN_SOLIDITY:
            continue
        cx,cy = xs.mean(), ys.mean()
        rects.append({"centroid":(cx,cy),"w":w,"h":h,"area":area,"bbox":(x1,y1,x2,y2),"poly":approx})
    return rects

# -------------------------
# Match rectangles
# -------------------------
def match_rects(prev, cur, max_dist=MAX_MATCH_DIST):
    if len(prev)==0 or len(cur)==0:
        return [], list(range(len(prev))), list(range(len(cur)))
    prev_cent = np.array([p["centroid"] for p in prev])
    cur_cent = np.array([c["centroid"] for c in cur])
    dists = np.linalg.norm(prev_cent[:,None,:]-cur_cent[None,:,:],axis=2)
    matches=[]
    used_prev=set(); used_cur=set()
    INF=np.max(dists)+1.0
    while True:
        idx = np.unravel_index(np.argmin(dists,axis=None),dists.shape)
        p,c = idx
        if dists[p,c]==INF or dists[p,c]>max_dist:
            break
        matches.append((p,c))
        used_prev.add(p); used_cur.add(c)
        dists[p,:]=INF; dists[:,c]=INF
        if np.all(dists==INF):
            break
    unmatched_prev = [i for i in range(len(prev)) if i not in used_prev]
    unmatched_cur = [j for j in range(len(cur)) if j not in used_cur]
    return matches, unmatched_prev, unmatched_cur

# -------------------------
# Optical flow speed at the slit
# -------------------------
def slit_speed(prev_gray, gray, scale_x, scan_x_small,
               band=FLOW_BAND, min_px=FLOW_MIN_PX, min_share=FLOW_MIN_SHARE):
    """Horizontal speed (full-size px per frame) of what moves through the slit, or None when nothing does.

    prev_gray, gray: the detection-size grey frames. The speed is the median flow of the moving pixels in a
    band around the slit; None when fewer than min_share of the band's pixels move (no train at the slit)."""
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 21, 3, 5, 1.1, 0)
    half = max(1, int(gray.shape[1] * band / 2))
    lo, hi = max(0, scan_x_small - half), min(gray.shape[1], scan_x_small + half)
    fx = flow[:, lo:hi, 0] * scale_x
    moving = fx[np.abs(fx) >= min_px]
    if moving.size < min_share * fx.size:
        return None
    return float(np.clip(np.median(moving), -MAX_POINT_DX, MAX_POINT_DX))

# -------------------------
# Main pipeline
# -------------------------
def main():
    print("Shapes_Track_Panorama.py starting...")
    print(f"CUDA available: {USE_CUDA}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {VIDEO_PATH}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Opened {VIDEO_PATH} | frames={total_frames} | fps={fps:.2f}")

    # tracking downscale
    det_w = max(64, int(w * DETECT_DOWNSCALE))
    det_h = max(64, int(h * DETECT_DOWNSCALE))
    scale_x = w / det_w
    scale_y = h / det_h
    scan_x_px = int(w * SCAN_X)

    max_strip_w = min(MAX_STRIP_WIDTH, w)  # the slit must fit in the frame
    widths = StripWidths(MIN_STEP_PX, max_strip_w)

    prev_rects = []
    prev_gray = None
    scan_x_small = int(det_w * SCAN_X)
    panorama = None  # PanoramaBuffer, made with the first strip
    meta = []
    ema_dx = 0.0
    first_measure = True
    frames_without_match = 0
    cumulative_distance_full = 0.0

    pbar = tqdm(total=total_frames, desc="Track+Panorama")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # downscale for detection
        small = cv2.resize(frame, (det_w, det_h))
        rects = find_rectangles(small, MIN_RECT_AREA)

        # match rectangles
        matches, unmatched_prev, unmatched_cur = match_rects(prev_rects, rects)
        dxs = []
        for p, c in matches:
            cx_prev, cy_prev = prev_rects[p]["centroid"]
            cx_cur, cy_cur = rects[c]["centroid"]
            dx = (cx_cur - cx_prev) * scale_x
            dy = (cy_cur - cy_prev) * scale_y
            # angle from the horizontal; abs(dx) so a train moving left (dx < 0, atan2 gives about 180)
            # is measured like one moving right. The strip width needs the speed in both directions.
            angle_deg = math.degrees(math.atan2(dy, abs(dx)))
            if abs(dx) > MAX_POINT_DX or abs(angle_deg) > MAX_ANGLE_DEG:
                continue
            dxs.append(dx)
            if SHOW_PREVIEW and DRAW_MATCHES:
                x0, y0 = int(cx_prev * scale_x), int(cy_prev * scale_y)
                x1, y1 = int(cx_cur * scale_x), int(cy_cur * scale_y)
                cv2.line(frame, (x0, y0), (x1, y1), (0, 255, 0), 1)

        # Speed: the optical flow at the slit (the rectangle matches above are drawn in the preview only)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        flow_dx = slit_speed(prev_gray, gray, scale_x, scan_x_small) if prev_gray is not None else None
        prev_gray = gray
        dxs = [] if flow_dx is None else [flow_dx]

        # EMA smoothing
        if len(dxs) > 0:
            med_dx = np.median(dxs)
            if first_measure:
                ema_dx = med_dx
                first_measure = False
            else:
                ema_dx = EMA_ALPHA * med_dx + (1 - EMA_ALPHA) * ema_dx
        else:
            med_dx = 0.0
        # Frames with no motion at the slit count toward the hold.
        frames_without_match = frames_without_match + 1 if not dxs else 0
        if not dxs:
            if frames_without_match >= NO_MATCH_HOLD_FRAMES and ema_dx != 0.0:
                # The train is gone: stop adding strips, and start fresh from the next measured speed.
                ema_dx = 0.0
                first_measure = True

        # Panorama strip sampling: as wide as the train moved (0 = this frame adds nothing)
        strip_w = widths.next(ema_dx)
        if strip_w > 0:
            strip_x = min(max(scan_x_px - strip_w // 2, 0), w - strip_w)
            if panorama is None:
                panorama = PanoramaBuffer(frame.shape[0], TYPICAL_STRIP_WIDTH, total_frames,
                                          frame.shape[2], any_width=True)
            strip = frame[:, strip_x:strip_x + strip_w, :]
            if ema_dx > 0:
                # Train moving right: the strips come in reverse order, so mirror each one too; the whole panorama
                # is then a mirror image, and reading_order flips it back at the end (without this mirror each strip
                # stays upright inside a reversed row of strips, which is no better).
                strip = strip[:, ::-1, :]
            panorama.add(strip)
        cumulative_distance_full += ema_dx

        # Preview
        if SHOW_PREVIEW:
            if DRAW_RECTS:
                for r in rects:
                    x1, y1, x2, y2 = r["bbox"]
                    cv2.rectangle(frame, (int(x1 * scale_x), int(y1 * scale_y)),
                                  (int(x2 * scale_x), int(y2 * scale_y)), (255, 0, 0), 1)
            cv2.imshow("Tracking Preview", frame)
            if cv2.waitKey(int(1000 / PREVIEW_FPS)) & 0xFF == ord('q'):
                break

        # Metadata
        meta.append({
            "frame": frame_idx,
            "scan_x": scan_x_px,
            "strip_w": strip_w,
            "ema_dx": ema_dx,
            "med_dx_full": med_dx,
            "near_shapes": len(rects)
        })

        prev_rects = rects
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    cv2.destroyAllWindows()

    # write metadata
    if len(meta) > 0:
        with open(OUTPUT_META, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
            writer.writeheader()
            writer.writerows(meta)
        print(f"Saved metadata CSV: {Path(OUTPUT_META).resolve()}")

    # build panorama
    if panorama is None or panorama.count == 0:
        raise SystemExit(f"No frame of {VIDEO_PATH} moved the train by {MIN_STEP_PX} px or more: no panorama made")
    image = reading_order(panorama.image(), cumulative_distance_full)
    save_image(OUTPUT_PANORAMA, image)
    print(f"Saved panorama: {Path(OUTPUT_PANORAMA).resolve()} width={image.shape[1]} "
          f"({panorama.count} of {frame_idx} frames used; train moved {widths.travelled:.0f} px)")

if __name__=="__main__":
    main()
