"""PanoramaBuffer(any_width=True) (Video_to_Panorama/panorama_io.py) takes strips of different widths side by side.

Covers: strips of changing width land in order, growth past the expected size keeps the earlier strips,
a strip of the wrong height or no width is refused, and the default (fixed width) still refuses other widths.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Video_to_Panorama"))
from panorama_io import PanoramaBuffer, MIN_CAPACITY_FRAMES  # noqa: E402

HEIGHT, TYPICAL_W = 5, 4


def strip(i, width):
    """A strip filled with its own number (a wrong place or order shows)."""
    return np.full((HEIGHT, width, 3), i % 251, dtype=np.uint8)


def main():
    # 1. Strips of changing width are side by side in order; the image is as wide as the widths added.
    widths = [1, 9, 4, 30, 2, 4, 17]
    data = [strip(i, w) for i, w in enumerate(widths)]
    buf = PanoramaBuffer(HEIGHT, TYPICAL_W, len(widths), any_width=True)
    for s in data:
        buf.add(s)
    assert buf.count == len(widths) and buf.width == sum(widths)
    assert np.array_equal(buf.image(), np.hstack(data))

    # 2. Far more columns than expected (a fast train): the buffer grows and keeps the earlier strips.
    widths = [(i * 7) % 40 + 1 for i in range(MIN_CAPACITY_FRAMES * 4)]
    data = [strip(i, w) for i, w in enumerate(widths)]
    buf = PanoramaBuffer(HEIGHT, TYPICAL_W, 3, any_width=True)
    for s in data:
        buf.add(s)
    assert buf.image().shape == (HEIGHT, sum(widths), 3)
    assert np.array_equal(buf.image(), np.hstack(data))

    # 3. One strip wider than the whole array: still fits after growing.
    buf = PanoramaBuffer(HEIGHT, TYPICAL_W, 0, any_width=True)
    wide = strip(1, buf.data.shape[1] * 3)
    buf.add(wide)
    assert np.array_equal(buf.image(), wide)

    # 4. Wrong height or channels, or no width: refused.
    buf = PanoramaBuffer(HEIGHT, TYPICAL_W, 10, any_width=True)
    for bad in (np.zeros((HEIGHT + 1, 3, 3), np.uint8), np.zeros((HEIGHT, 3, 1), np.uint8),
                np.zeros((HEIGHT, 0, 3), np.uint8)):
        try:
            buf.add(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"strip {bad.shape} was accepted")
    assert buf.count == 0 and buf.width == 0

    # 5. Default buffer: another width than strip_width is still refused.
    fixed = PanoramaBuffer(HEIGHT, TYPICAL_W, 10)
    try:
        fixed.add(strip(0, TYPICAL_W + 1))
    except ValueError:
        pass
    else:
        raise AssertionError("fixed-width buffer took another width")
    print("OK")


if __name__ == "__main__":
    main()
