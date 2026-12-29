"""Panorama building blocks shared by the panorama scripts (numpy only; cv2 is imported when saving).

PanoramaBuffer fills one preallocated array strip by strip, so memory stays near one panorama
(a list of strips plus np.hstack needs about twice that).
StripWidths turns the train's speed (px per frame) into whole strip widths, so the panorama grows
by the distance the train moved and cars keep their real proportions at any speed.
save_image writes a file and raises a clear error when the write fails.
"""
import numpy as np

MIN_CAPACITY_FRAMES = 256  # used when the video does not report its frame count
MIN_STEP_PX = 1.0          # a frame whose train moved less than this adds no strip


class PanoramaBuffer:
    """Strips side by side in one array. Grows (by half) only if the video has more frames than reported.

    Every strip must be strip_width wide, unless any_width=True: then each strip may have its own width
    and strip_width is only the typical width that sizes the array (expected_frames * strip_width columns).
    """

    def __init__(self, height, strip_width, expected_frames=0, channels=3, any_width=False):
        self.strip_width = strip_width
        self.any_width = any_width
        self.count = 0   # strips added
        self.width = 0   # columns filled
        columns = max(int(expected_frames), MIN_CAPACITY_FRAMES) * strip_width
        self.data = np.empty((height, columns, channels), dtype=np.uint8)

    @property
    def capacity(self):
        """How many strips of strip_width fit before the array grows."""
        return self.data.shape[1] // self.strip_width

    def add(self, strip):
        """Copies one strip (height x width x channels) in. A strip of another size raises ValueError."""
        height, width, channels = strip.shape
        fits = height == self.data.shape[0] and channels == self.data.shape[2]
        fits = fits and (width >= 1 if self.any_width else width == self.strip_width)
        if not fits:
            wanted = "any" if self.any_width else self.strip_width
            raise ValueError(f"Strip {strip.shape} does not fit the panorama "
                             f"({self.data.shape[0]} x {wanted} x {self.data.shape[2]})")
        while self.width + width > self.data.shape[1]:
            columns = self.data.shape[1]
            columns += max(columns // 2, MIN_CAPACITY_FRAMES * self.strip_width)
            bigger = np.empty((self.data.shape[0], columns, self.data.shape[2]), dtype=np.uint8)
            bigger[:, :self.width] = self.data[:, :self.width]
            self.data = bigger
        self.data[:, self.width:self.width + width] = strip
        self.width += width
        self.count += 1

    def image(self):
        """The panorama of the strips added so far (a view; no copy)."""
        return self.data[:, :self.width]


class StripWidths:
    """Whole-pixel strip width for each frame from the train's speed (dx, px per frame; the sign is ignored).

    The part of a pixel that does not fit is carried to the next frame, so the strips together are
    as wide as the distance the train moved. A frame below min_step adds nothing (train stopped, or no
    train yet / any more) and carries nothing. max_width caps one strip; what the cap cuts off is
    carried on, not lost.
    """

    def __init__(self, min_step=MIN_STEP_PX, max_width=None):
        self.min_step = min_step
        self.max_width = max_width
        self.carry = 0.0     # distance moved that no strip holds yet (kept for the next frame)
        self.travelled = 0.0  # sum of the |dx| that counted
        self.width = 0       # sum of the widths given

    def next(self, dx):
        """The strip width (0 = take no strip) for a frame in which the train moved dx px."""
        step = abs(float(dx))
        if not step >= self.min_step:  # also true for nan
            return 0
        self.travelled += step
        total = self.carry + step
        width = int(total)
        if self.max_width is not None:
            width = min(width, int(self.max_width))
        self.carry = total - width
        self.width += width
        return width


def reading_order(image, net_dx):
    """A train that moved right (net_dx > 0) leaves a mirror image in the panorama (the strips come in
    reverse order and each is mirrored to match), so flip it back: otherwise no ID on it can be read."""
    return image[:, ::-1] if net_dx > 0 else image


def save_image(path, image, writer=None):
    """Writes image to path; raises RuntimeError (with the size and path) if the write fails.

    writer(path, image) -> bool is cv2.imwrite unless given (tests give their own).
    """
    path = str(path)
    if writer is None:
        import cv2
        writer = cv2.imwrite
    try:
        ok = writer(path, image)
    except Exception as e:  # OpenCV raises for sizes the format cannot hold
        raise RuntimeError(f"Cannot save {image.shape[1]} x {image.shape[0]} px image to {path}: {e}") from e
    if not ok:
        raise RuntimeError(f"Cannot save {image.shape[1]} x {image.shape[0]} px image to {path} "
                           f"(imwrite returned False; check the folder exists and the extension is a supported format)")
