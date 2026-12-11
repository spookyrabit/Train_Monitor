"""PanoramaBuffer (Video_to_Panorama/panorama_io.py) puts the strips side by side in order, without a list + hstack.

Covers: the strips land at their place, growth when the video has more frames than it reported,
no reported frame count, and a strip of the wrong size.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Video_to_Panorama"))
from panorama_io import PanoramaBuffer, MIN_CAPACITY_FRAMES  # noqa: E402

HEIGHT, STRIP_W = 6, 4


def strips(n):
    """n strips, each filled with its own number (so a wrong place or order shows)."""
    return [np.full((HEIGHT, STRIP_W, 3), i % 251, dtype=np.uint8) for i in range(n)]


def check_matches_hstack(buf, expected):
    got = buf.image()
    want = np.hstack(expected)
    assert got.shape == want.shape, (got.shape, want.shape)
    assert np.array_equal(got, want), "strips are not in the order they were added"


def main():
    # 1. Reported count matches: no growth, image is exactly the strips side by side.
    n = 10
    buf = PanoramaBuffer(HEIGHT, STRIP_W, n)
    data = strips(n)
    start = buf.data
    for s in data:
        buf.add(s)
    assert buf.data is start, "must not reallocate when the reported count is right"
    assert buf.count == n and buf.image().shape == (HEIGHT, n * STRIP_W, 3)
    check_matches_hstack(buf, data)

    # 2. The video has more frames than it reported: the buffer grows and keeps the earlier strips.
    n = MIN_CAPACITY_FRAMES * 3 + 7
    buf = PanoramaBuffer(HEIGHT, STRIP_W, 5)
    data = strips(n)
    for s in data:
        buf.add(s)
    assert buf.capacity >= n
    check_matches_hstack(buf, data)

    # 3. No frame count reported (0): works the same.
    buf = PanoramaBuffer(HEIGHT, STRIP_W, 0)
    data = strips(MIN_CAPACITY_FRAMES + 3)
    for s in data:
        buf.add(s)
    check_matches_hstack(buf, data)

    # 4. Fewer frames than reported: the image holds only the strips added.
    buf = PanoramaBuffer(HEIGHT, STRIP_W, 1000)
    data = strips(3)
    for s in data:
        buf.add(s)
    check_matches_hstack(buf, data)

    # 5. A strip of the wrong size is refused, not squeezed in.
    buf = PanoramaBuffer(HEIGHT, STRIP_W, 10)
    for bad in (np.zeros((HEIGHT, STRIP_W - 1, 3), np.uint8), np.zeros((HEIGHT + 1, STRIP_W, 3), np.uint8)):
        try:
            buf.add(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"strip {bad.shape} was accepted")
    assert buf.count == 0
    print("OK")


if __name__ == "__main__":
    main()
