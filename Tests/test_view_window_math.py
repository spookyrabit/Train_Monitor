"""Tools/view_window.py: the viewer draws only the strip on screen, caps zoom, and always has a text_y."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Tools"))
from view_window import (MAX_SCALE, MIN_SCALE, MAX_SCALED_WIDTH, MARGIN, ROW_SPACING, TEXT_GAP, TEXT_BLOCK,  # noqa: E402
                         scale_limits, clamp_scale, draw_range, needs_redraw, clip_to_range,
                         visible_splits, layout)


def main():
    # Zoom limits: a long panorama is capped so its scaled width stays within MAX_SCALED_WIDTH.
    lo, hi = scale_limits(60000, 1920 / 60000)
    assert hi * 60000 <= MAX_SCALED_WIDTH + 1e-6 and hi <= MAX_SCALE, (lo, hi)
    assert lo == 1920 / 60000 < MIN_SCALE, "the fit scale of a long panorama must be allowed"
    lo2, hi2 = scale_limits(2 * MAX_SCALED_WIDTH, 0.5)
    assert hi2 * 2 * MAX_SCALED_WIDTH <= MAX_SCALED_WIDTH + 1e-6 and hi2 >= lo2, "very long panorama stays capped"
    assert scale_limits(1000, 1.0) == (MIN_SCALE, MAX_SCALE), "a short panorama uses the plain limits"
    assert clamp_scale(99, lo, hi) == hi and clamp_scale(0, lo, hi) == lo

    # The drawn strip: the window plus a margin, inside the panorama, never the whole picture.
    total = 300_000
    a, b = draw_range(150_000, 151_920, total)
    margin = int(1920 * MARGIN)
    assert (a, b) == (150_000 - margin, 151_920 + margin), (a, b)
    assert b - a < total / 50, "strip is a small part of the panorama"
    assert draw_range(-5, 1900, total)[0] == 0 and draw_range(total - 100, total + 1800, total)[1] == total

    # Redraw only when the window leaves the strip.
    assert needs_redraw(None, 0, 100, total)
    assert not needs_redraw((a, b), 150_000, 151_920, total)
    assert not needs_redraw((a, b), a + 10, b - 10, total)
    assert needs_redraw((a, b), a - 1, b - 10, total) and needs_redraw((a, b), a + 10, b + 1, total)
    assert not needs_redraw((0, 2400), -50, 1900, total), "left of the start is not missing pixels"
    assert not needs_redraw((total - 2400, total), total - 1900, total + 50, total), "right of the end too"

    # Items clip to the strip.
    assert clip_to_range(0, 1000, 200, 500) == (200, 500)
    assert clip_to_range(300, 1000, 0, 500) == (300, 500)
    assert clip_to_range(600, 100, 0, 500) is None and clip_to_range(0, 100, 100, 500) is None

    # Cars: only those touching the strip (x in source px, scaled by the zoom).
    splits = [{"x1": i * 1000, "width_px": 900} for i in range(60)]
    seen = visible_splits(splits, 9_500 * 5, 10_000 * 5 + 2000, 5.0)
    assert [s["x1"] for s in seen] == [9000, 10000], seen
    assert visible_splits([], 0, 1000, 1.0) == []

    # Layout: rows follow the panorama; with no cars (or no pictures) text_y is still set.
    rows, text_y, total_h = layout(540, [300, 0, 100], 0.5)
    assert rows == [540 + ROW_SPACING, 540 + ROW_SPACING + 150 + ROW_SPACING,
                    540 + ROW_SPACING + 150 + ROW_SPACING + ROW_SPACING], rows
    assert text_y == rows[-1] + 50 + ROW_SPACING + TEXT_GAP and total_h == text_y + TEXT_BLOCK
    rows, text_y, total_h = layout(540, [], 0.5)
    assert rows == [] and text_y == 540 + ROW_SPACING + TEXT_GAP and total_h > text_y
    print("view window math ok")


if __name__ == "__main__":
    main()
