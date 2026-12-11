"""Viewer window math without Tk or Pillow: which part of the panorama to draw at a zoom scale.

Show_Pictures.py draws only the strip of the panorama that is on screen (plus a margin), never the
whole picture at the zoom scale. All x values below are canvas pixels at the current scale.
"""

MAX_SCALE = 5.0            # largest zoom
MIN_SCALE = 0.1            # smallest zoom (a long panorama starts below this: see scale_limits)
MAX_SCALED_WIDTH = 300_000  # canvas width the whole panorama may reach at the largest zoom
MARGIN = 0.25              # extra strip drawn on each side of the window, as a share of its width
ROW_SPACING = 10           # px between the panorama and the car picture rows
TEXT_GAP = 5               # px between the last row and the car texts
TEXT_BLOCK = 40            # room below text_y for two lines of text


def scale_limits(pano_w, fit_scale):
    """(min_scale, max_scale): the largest zoom stops where the whole panorama would pass
    MAX_SCALED_WIDTH, and the smallest zoom allows the fit-to-screen scale of a long panorama."""
    lo = min(MIN_SCALE, fit_scale)
    hi = max(lo, min(MAX_SCALE, MAX_SCALED_WIDTH / max(1, pano_w)))
    return lo, hi


def clamp_scale(scale, lo, hi):
    return max(lo, min(hi, scale))


def draw_range(view_x0, view_x1, total_w):
    """(a, b): the strip to draw, the window plus MARGIN of its width on each side, inside [0, total_w]."""
    margin = int((view_x1 - view_x0) * MARGIN)
    a = max(0, int(view_x0) - margin)
    b = min(total_w, int(view_x1) + margin)
    return a, max(a, b)


def needs_redraw(drawn, view_x0, view_x1, total_w):
    """True when the window shows pixels outside the strip that was drawn last (drawn = (a, b) or None)."""
    if drawn is None:
        return True
    a, b = drawn
    return max(0, view_x0) < a or min(total_w, view_x1) > b


def clip_to_range(item_x, item_w, a, b):
    """The part of an item (left edge item_x, width item_w) inside the strip [a, b]: (x0, x1), or None."""
    x0 = max(item_x, a)
    x1 = min(item_x + item_w, b)
    return (x0, x1) if x1 > x0 else None


def visible_splits(splits, a, b, scale):
    """The cars (rows with 'x1' and 'width_px' in source px) that touch the strip [a, b]."""
    return [s for s in splits
            if s["x1"] * scale < b and (s["x1"] + s["width_px"]) * scale > a]


def layout(scaled_pano_h, layer_heights, scale):
    """Vertical layout: (y of each car picture row, y of the car texts, total canvas height).
    layer_heights = source height of the tallest picture in each row (0 = the row is empty).
    text_y exists even when there are no cars."""
    y = scaled_pano_h + ROW_SPACING
    row_ys = []
    for h in layer_heights:
        row_ys.append(y)
        y += int(h * scale) + ROW_SPACING
    text_y = y + TEXT_GAP
    return row_ys, text_y, text_y + TEXT_BLOCK
