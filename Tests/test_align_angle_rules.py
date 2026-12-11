"""Align_Video's angle rules (Prep/align_angle.py): normalise, clamp, frame sampling, choosing, skip.

No OpenCV needed.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Prep"))
import align_angle as A  # noqa: E402


def main():
    # 1. normalize_angle: always in (-45, 45] and the same tilt modulo 90, for every angle OpenCV might give.
    a = -720.0
    while a <= 720.0:
        n = A.normalize_angle(a)
        assert -45.0 < n <= 45.0, (a, n)
        k = (a - n) / 90.0
        assert abs(k - round(k)) < 1e-9, (a, n)
        a += 0.25
    # A level rectangle is 0, 90 or 180 (or -90) depending on the OpenCV version: all mean no tilt.
    for level in (0, 90, 180, -90, -180):
        assert A.normalize_angle(level) == 0, level
    assert abs(A.normalize_angle(87.12) + 2.88) < 1e-9 and abs(A.normalize_angle(-87.12) - 2.88) < 1e-9
    assert A.normalize_angle(-45) == 45 and A.normalize_angle(45) == 45
    assert abs(A.normalize_angle(10.5) - 10.5) < 1e-9 and abs(A.normalize_angle(-10.5) + 10.5) < 1e-9

    # 2. clamp_angle: limited to RAIL_MAX_ANGLE, both ways; small angles unchanged.
    m = A.RAIL_MAX_ANGLE
    assert A.clamp_angle(m + 20) == m and A.clamp_angle(-m - 20) == -m and A.clamp_angle(m / 2) == m / 2

    # 3. sample_frame_indexes: the same every time, sorted, distinct, inside the video, evenly spread, incl. first and last.
    n = A.ANGLE_SAMPLE_FRAMES
    for total in (n + 1, 100, 5380, 12345):
        idx = A.sample_frame_indexes(total, n)
        assert idx == A.sample_frame_indexes(total, n), "frame choice changes between calls"
        assert len(idx) == n and idx == sorted(set(idx)), idx
        assert idx[0] == 0 and idx[-1] == total - 1, idx
        gaps = [b - a for a, b in zip(idx, idx[1:])]
        assert max(gaps) - min(gaps) <= 1, gaps
    assert A.sample_frame_indexes(3, n) == [0, 1, 2]       # fewer frames than samples: all of them
    assert A.sample_frame_indexes(0, n) == [] and A.sample_frame_indexes(-5, n) == []

    # 4. choose_angle: rail wins; with no rail the body angle counts fully (weight 1), clamped; nothing -> 0.
    assert A.choose_angle([2.0, 4.0, 3.0], [10.0]) == (3.0, "rail")
    assert A.choose_angle([], [4.0, 6.0, 5.0]) == (5.0, "body")
    assert A.choose_angle([], [m + 20]) == (m, "body")
    assert A.choose_angle([], [-m - 20]) == (-m, "body")
    assert A.choose_angle([], []) == (0.0, "none")

    # 5. needs_rotation: a tilt under MIN_ROTATE_ANGLE leaves the video alone.
    t = A.MIN_ROTATE_ANGLE
    assert not A.needs_rotation(0.0) and not A.needs_rotation(t / 2) and not A.needs_rotation(-t / 2)
    assert A.needs_rotation(t) and A.needs_rotation(-t) and A.needs_rotation(5.0)
    print("OK")


if __name__ == "__main__":
    main()
