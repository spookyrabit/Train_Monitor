"""Align_Video on tiny synthetic videos (needs OpenCV; skipped without it).

Level video with a rail: the angle is under MIN_ROTATE_ANGLE and the video file is left untouched.
Tilted video with a rail: right size and sign, the video is rotated so a second look finds it level.
Tilted video with no rail (body only): the body angle has the right sign and size.
The same video gives the same angle every time.
The rotated file keeps every frame. When the writer does not open, or writes only part of the frames,
main() exits non-zero, train.mp4 is byte-for-byte unchanged and no train.aligned.mp4 is left;
an error in the middle of the write leaves the same.
"""
import filecmp
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Prep"))

try:
    import cv2
except ImportError:
    print("SKIPPED: OpenCV (cv2) is not installed for this Python")
    sys.exit(0)

import numpy as np  # noqa: E402
from align_angle import MIN_ROTATE_ANGLE, RAIL_MAX_ANGLE  # noqa: E402

W, H, FRAMES = 320, 240, 12
TILT = 8.0   # degrees, clockwise (right side lower); inside RAIL_MAX_ANGLE
BODY_TOLERANCE = 2.0   # the body outline is rough (a few pixels at the corners), the rail line is exact


def make_frame(deg, rail):
    """A bright rectangle (a car body) in the upper part of a dark frame, tilted by deg; optionally a tilted rail line below."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    pts = [[130 + dx * c - dy * s, 80 + dx * s + dy * c] for dx, dy in ((-100, -30), (100, -30), (100, 30), (-100, 30))]
    frame = np.full((H, W, 3), 30, np.uint8)
    cv2.fillPoly(frame, [np.round(np.array(pts)).astype(np.int32)], (230, 230, 230))
    if rail:
        y0 = 190 - W / 2 * s / c
        cv2.line(frame, (0, round(y0)), (W - 1, round(y0 + (W - 1) * s / c)), (230, 230, 230), 3)
    return frame


def write_video(path, deg, rail):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (W, H))
    frame = make_frame(deg, rail)
    for _ in range(FRAMES):
        out.write(frame)
    out.release()
    assert path.stat().st_size > 0


def frame_count(path):
    """Frames that actually read from the file (not the count in its header)."""
    cap, n = cv2.VideoCapture(str(path)), 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


class ClosedWriter:
    """A VideoWriter that failed to open (for example an unknown codec on this machine)."""
    def isOpened(self):
        return False

    def write(self, frame):
        pass

    def release(self):
        pass


class HalfWriter:
    """A real VideoWriter that drops every frame after the first half: a write cut short (disk full, crash)."""
    def __init__(self, real):
        self.real, self.seen = real, 0

    def isOpened(self):
        return self.real.isOpened()

    def write(self, frame):
        self.seen += 1
        if self.seen <= FRAMES // 2:
            self.real.write(frame)

    def release(self):
        self.real.release()


def main():
    assert BODY_TOLERANCE < TILT < RAIL_MAX_ANGLE and TILT > MIN_ROTATE_ANGLE
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        os.chdir(tmp)           # Align_Video makes TEMP/ in the current folder when imported
        import Align_Video as AV

        # 1. Level with a rail: same angle every time, under the limit, and main() leaves the file alone.
        write_video(tmp / "level.mp4", 0.0, rail=True)
        a1, a2 = AV.estimate_angle(tmp / "level.mp4"), AV.estimate_angle(tmp / "level.mp4")
        assert a1 == a2 and abs(a1) < MIN_ROTATE_ANGLE, (a1, a2)
        shutil.copy(tmp / "level.mp4", tmp / "train.mp4")
        AV.VIDEO_PATH = "train.mp4"
        AV.main()
        assert filecmp.cmp(tmp / "train.mp4", tmp / "level.mp4", shallow=False), "a level video was rewritten"
        assert not (tmp / "train.aligned.mp4").exists()

        # 2. Tilted with a rail: right size and sign, repeatable; main() rotates the file and it then reads level.
        write_video(tmp / "tilted.mp4", TILT, rail=True)
        b1, b2 = AV.estimate_angle(tmp / "tilted.mp4"), AV.estimate_angle(tmp / "tilted.mp4")
        assert b1 == b2, "the angle changes between runs of the same video"
        assert abs(b1 - TILT) < 1.0, f"rail tilt {TILT} estimated as {b1}"
        shutil.copy(tmp / "tilted.mp4", tmp / "train.mp4")
        AV.main()
        assert not filecmp.cmp(tmp / "train.mp4", tmp / "tilted.mp4", shallow=False), "the tilted video was not rewritten"
        after = AV.estimate_angle(tmp / "train.mp4")
        assert abs(after) < 1.0, f"still tilted by {after} after aligning"
        assert not (tmp / "train.aligned.mp4").exists()
        assert frame_count(tmp / "train.mp4") == FRAMES, f"{frame_count(tmp / 'train.mp4')} frames after aligning"

        # 2b. The writer does not open, or opens and keeps only half the frames: train.mp4 stays as it was.
        real_writer = AV.cv2.VideoWriter
        for name, writer in (("no writer", lambda *a: ClosedWriter()),
                             ("half the frames", lambda *a: HalfWriter(real_writer(*a)))):
            shutil.copy(tmp / "tilted.mp4", tmp / "train.mp4")
            AV.cv2.VideoWriter = writer
            try:
                code = AV.main()
            finally:
                AV.cv2.VideoWriter = real_writer
            assert code, f"{name}: main() returned {code!r}, not an error"
            assert filecmp.cmp(tmp / "train.mp4", tmp / "tilted.mp4", shallow=False), f"{name}: train.mp4 was replaced"
            assert not (tmp / "train.aligned.mp4").exists(), f"{name}: train.aligned.mp4 left behind"

        # 2c. An error in the middle of the write (here from warpAffine): train.mp4 unchanged, no .aligned.mp4 left.
        shutil.copy(tmp / "tilted.mp4", tmp / "train.mp4")
        real_warp, calls = AV.cv2.warpAffine, []

        def failing_warp(*a, **k):
            calls.append(1)
            if len(calls) == FRAMES // 2:
                raise AV.cv2.error("simulated failure")
            return real_warp(*a, **k)
        AV.cv2.warpAffine = failing_warp
        try:
            AV.main()
        except AV.cv2.error:
            pass
        else:
            raise AssertionError("the simulated write error did not reach main()")
        finally:
            AV.cv2.warpAffine = real_warp
        assert filecmp.cmp(tmp / "train.mp4", tmp / "tilted.mp4", shallow=False), "error mid-write: train.mp4 was replaced"
        assert not (tmp / "train.aligned.mp4").exists(), "error mid-write: train.aligned.mp4 left behind"

        # 3. Tilted, no rail: the body angle alone is used (weight 1), with the right sign, and is repeatable.
        write_video(tmp / "body_only.mp4", TILT, rail=False)
        c1, c2 = AV.estimate_angle(tmp / "body_only.mp4"), AV.estimate_angle(tmp / "body_only.mp4")
        assert c1 == c2 and abs(c1 - TILT) < BODY_TOLERANCE, f"body tilt {TILT} estimated as {c1}"
        os.chdir(REPO)
    print("OK")


if __name__ == "__main__":
    main()
