"""Rectangle_Tracking_Panorama.main on a synthetic train video: the strip width follows the train speed
(needs OpenCV and tqdm; skipped without them).

The train runs fast, stops, then crawls, once to the left and once to the right. Checks: the panorama is as
wide as the distance the train moved (the sum of |ema_dx| in panorama_meta.csv, and the true distance), the
strips are wide when fast, thin when slow and absent while stopped, and a car is about as wide in the
panorama at every steady speed (the old strip was 35 px whatever the speed, so slow cars were stretched), and
the panorama reads like the frames: a window sits 14 px in from each car's left edge, for both directions.
At the end the train drives out of the frame and EMPTY_FRAMES empty frames follow: those add no strip
(the speed drops to 0 once nothing moves at the slit), so the panorama gets no tail of empty background.
"""
import csv
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Video_to_Panorama"))

try:
    import cv2
    import tqdm  # noqa: F401
except ImportError:
    print("SKIPPED: OpenCV (cv2) or tqdm is not installed for this Python")
    sys.exit(0)

import numpy as np  # noqa: E402
import Rectangle_Tracking_Panorama as RTP  # noqa: E402
from panorama_io import MIN_STEP_PX  # noqa: E402

W, H, FPS = 640, 240, 25.0
CAR_W, GAP = 100, 20          # bright car bodies with dark gaps between them
CAR_Y0, CAR_Y1 = 70, 170
ROW = 150                     # a row through the bodies only (the windows are above it)
WINDOW_ROW = 110              # a row through the windows
WINDOW_AT = 14                # px from a car's left edge to the centre of the left window (the right window is 60 px in)
# (frames, px per frame): fast, stopped, slow
SEGMENTS = [(40, 14.0), (25, 0.0), (100, 4.0)]
EMA_LAG_FRAMES = 12           # the smoothed speed needs about this long to catch up after a change
CAR_TOLERANCE = 0.1           # a car in a steady part of the panorama is CAR_W wide, within this
EXIT_SPEED = 14.0             # px per frame while the train drives out of the frame
EMPTY_FRAMES = 40             # empty frames after the train has gone
TRAIN_CARS = range(-14, 14)   # the cars of the train (k = car number, see draw)


def draw(offset):
    frame = np.full((H, W, 3), 30, np.uint8)
    pitch = CAR_W + GAP
    for k in TRAIN_CARS:
        x = int(round(k * pitch + offset))
        if x > W or x + CAR_W < 0:
            continue
        cv2.rectangle(frame, (x, CAR_Y0), (x + CAR_W, CAR_Y1), (230, 230, 230), -1)
        for wx in (x + 10, x + 60):  # two dark windows: more rectangles to track (not symmetric: a mirror image shows it)
            cv2.rectangle(frame, (wx, CAR_Y0 + 20), (wx + 25, CAR_Y0 + 60), (40, 40, 40), -1)
    return frame


def bright_runs(row):
    """(start, end) of each bright run in a row."""
    bright = np.concatenate([[False], row > 128, [False]]).astype(np.int8)
    change = np.diff(bright)
    return list(zip(np.where(change == 1)[0], np.where(change == -1)[0]))


def check_direction(sign):
    """Runs the builder on a train moving left (sign -1) or right (+1) and checks the panorama."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        os.chdir(tmp)
        (tmp / "TEMP").mkdir()
        video = tmp / "train.mp4"
        out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        offset, speeds = 0.0, []
        for frames, speed in SEGMENTS:
            for _ in range(frames):
                out.write(draw(offset))
                speeds.append(speed)
                offset += sign * speed
        slow_end = len(speeds)
        # The train drives out: until a frame shows none of it, then EMPTY_FRAMES empty frames.
        while True:
            frame = draw(offset)
            if not (frame > 128).any():
                break
            out.write(frame)
            speeds.append(EXIT_SPEED)
            offset += sign * EXIT_SPEED
        exit_end = len(speeds)
        for _ in range(EMPTY_FRAMES):
            out.write(draw(offset))
            speeds.append(0.0)  # nothing in the frame moves
        out.release()
        total_frames = len(speeds)
        assert exit_end - slow_end > 10, "the train did not drive out over several frames"
        true_distance = sum(speeds[1:exit_end])  # the first frame has no earlier frame to move from

        RTP.VIDEO_PATH = str(video)
        RTP.OUTPUT_PANORAMA = str(tmp / "TEMP" / "pano.png")
        RTP.OUTPUT_META = str(tmp / "TEMP" / "panorama_meta.csv")
        RTP.main()

        with open(RTP.OUTPUT_META, newline="") as f:
            meta = list(csv.DictReader(f))
        assert len(meta) == total_frames, (len(meta), total_frames)
        strip_w = [int(r["strip_w"]) for r in meta]
        ema = [float(r["ema_dx"]) for r in meta]
        pano = cv2.imread(RTP.OUTPUT_PANORAMA)
        assert pano is not None
        width = pano.shape[1]

        # 1. The panorama is as wide as the strips, and as the distance the train moved (|ema_dx|, within a pixel).
        assert width == sum(strip_w), (width, sum(strip_w))
        measured = sum(abs(e) for e in ema if abs(e) >= MIN_STEP_PX)
        assert abs(width - measured) < 1, (width, measured)
        assert abs(width - true_distance) < 0.15 * true_distance, (width, true_distance)

        # 2. Wide strips when fast, thin when slow, none once the smoothed speed has dropped under the minimum.
        fast_end, stop_end = SEGMENTS[0][0], SEGMENTS[0][0] + SEGMENTS[1][0]
        fast = strip_w[EMA_LAG_FRAMES:fast_end]
        slow = strip_w[stop_end + EMA_LAG_FRAMES:slow_end]
        stopped = strip_w[fast_end + 2 * EMA_LAG_FRAMES:stop_end]
        assert abs(np.mean(fast) - SEGMENTS[0][1]) < 2, np.mean(fast)
        assert abs(np.mean(slow) - SEGMENTS[2][1]) < 1, np.mean(slow)
        assert len(stopped) > 0 and all(w == 0 for w in stopped), stopped
        # The empty frames at the end add nothing, after the few that still keep the last speed.
        empty = strip_w[exit_end + RTP.NO_MATCH_HOLD_FRAMES:]
        assert len(empty) > 30 and all(w == 0 for w in empty), (sign, strip_w[exit_end:])

        # 3. The panorama is the frames in their own orientation: a train moving right is flipped by reading_order,
        # so its frame order runs right to left. A car is as wide as CAR_W whether the train was fast or slow (steady
        # parts), and its left window is dark at WINDOW_AT in the panorama too (a mirror image would not be).
        x_of_frame = np.concatenate([[0], np.cumsum(strip_w)])  # frame-order column where each frame's strip starts
        steady = [(x_of_frame[EMA_LAG_FRAMES], x_of_frame[fast_end]),
                  (x_of_frame[stop_end + EMA_LAG_FRAMES], x_of_frame[slow_end])]
        for lo, hi in steady:
            if sign > 0:
                lo, hi = width - hi, width - lo  # the same frames, as columns of the flipped panorama
            cars = [(a, b) for a, b in bright_runs(pano[ROW, :, 0]) if lo < a and b < hi]  # a run touching an end of the range may be cut off
            assert len(cars) >= 2, (sign, lo, hi, cars)
            assert all(abs((b - a) - CAR_W) <= CAR_TOLERANCE * CAR_W for a, b in cars), (sign, lo, hi, cars)
            for a, b in cars:
                assert pano[WINDOW_ROW, a + WINDOW_AT, 0] < 128, (sign, a, b)


def main():
    cwd = os.getcwd()
    try:
        for sign in (-1, 1):
            check_direction(sign)
    finally:
        os.chdir(cwd)
    print("OK")


if __name__ == "__main__":
    main()
