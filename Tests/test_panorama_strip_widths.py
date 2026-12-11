"""StripWidths (Video_to_Panorama/panorama_io.py): the strip of each frame is as wide as the train moved.

Covers: the strips together equal the distance travelled (the fraction is carried), either direction,
frames below MIN_STEP_PX add nothing (stopped train, empty frames before and after), a slow train is
not given the width of a fast one, and the cap on one strip loses no distance.
"""
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Video_to_Panorama"))
from panorama_io import StripWidths, MIN_STEP_PX  # noqa: E402


def run(dxs, **kw):
    sw = StripWidths(**kw)
    return sw, [sw.next(dx) for dx in dxs]


def main():
    # 1. Whole-pixel speeds: each strip is exactly the step.
    sw, widths = run([12, 12, 7, 3, 3, 20])
    assert widths == [12, 12, 7, 3, 3, 20], widths

    # 2. Fractions are carried: 1.25 px per frame (exact in binary) gives 1,1,1,2 and the total is 5 px.
    sw, widths = run([1.25] * 4)
    assert widths == [1, 1, 1, 2], widths
    assert sw.width == 5 and sw.carry == 0.0

    # 3. Over a made-up train (speeds change), the strips plus the carry equal the distance travelled.
    dxs = [0.3, 2.5, 6.75, 9.5, 14.25, 14.25, 11.0, 8.5, 5.25, 3.75, 2.5, 1.75, 0.5]
    used = sum(d for d in dxs if d >= MIN_STEP_PX)
    sw, widths = run(dxs)
    assert sw.travelled == used, (sw.travelled, used)
    assert sw.width == sum(widths)
    assert sw.width + sw.carry == used, (sw.width, sw.carry, used)
    assert 0 <= sw.carry < 1
    assert sw.width <= used < sw.width + 1  # panorama width = the distance, to the pixel

    # 4. The direction does not matter: |dx| is used.
    _, left = run([-d for d in dxs])
    assert left == widths, (left, widths)

    # 5. A slow train gets thin strips, a fast one wide strips (the old fixed width gave both the same).
    _, slow = run([3.0] * 10)
    _, fast = run([30.0] * 10)
    assert set(slow) == {3} and set(fast) == {30}

    # 6. Frames below MIN_STEP_PX add nothing and carry nothing: stopped train, empty frames at both ends.
    below = MIN_STEP_PX / 2
    sw, widths = run([0.0, below, -below, 5, 5, 0.0, below, below, 5, 0.0, -below])
    assert widths == [0, 0, 0, 5, 5, 0, 0, 0, 5, 0, 0], widths
    assert sw.width == 15 and sw.carry == 0.0
    sw, widths = run([float("nan"), 5])
    assert widths == [0, 5]

    # 7. A frame at exactly MIN_STEP_PX counts.
    _, widths = run([MIN_STEP_PX])
    assert widths == [int(MIN_STEP_PX)], widths

    # 8. The cap on one strip: no strip is wider, and the distance it cut off is carried on, not lost.
    cap = 20
    sw, widths = run([50, 0.0, 0.0], max_width=cap)
    assert widths[0] == cap, widths
    sw, widths = run([30] + [10] * 3, max_width=cap)
    assert max(widths) == cap and sw.width + sw.carry == sw.travelled == 60
    assert math.isclose(sw.carry, 60 - sw.width)
    print("OK")


if __name__ == "__main__":
    main()
