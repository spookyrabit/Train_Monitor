"""Panorama building blocks shared by the panorama scripts (numpy only; cv2 is imported when saving).

PanoramaBuffer fills one preallocated array strip by strip, so memory stays near one panorama
(a list of strips plus np.hstack needs about twice that).
save_image writes a file and raises a clear error when the write fails.
"""
import numpy as np

MIN_CAPACITY_FRAMES = 256  # used when the video does not report its frame count


class PanoramaBuffer:
    """Strips side by side in one array. Grows (by half) only if the video has more frames than reported."""

    def __init__(self, height, strip_width, expected_frames=0, channels=3):
        self.strip_width = strip_width
        self.count = 0
        self.capacity = max(int(expected_frames), MIN_CAPACITY_FRAMES)
        self.data = np.empty((height, self.capacity * strip_width, channels), dtype=np.uint8)

    def add(self, strip):
        """Copies one strip (height x strip_width x channels) in. A strip of another size raises ValueError."""
        if strip.shape != (self.data.shape[0], self.strip_width, self.data.shape[2]):
            raise ValueError(f"Strip {strip.shape} does not fit the panorama "
                             f"({self.data.shape[0]} x {self.strip_width} x {self.data.shape[2]})")
        if self.count == self.capacity:
            self.capacity += max(self.capacity // 2, MIN_CAPACITY_FRAMES)
            bigger = np.empty((self.data.shape[0], self.capacity * self.strip_width, self.data.shape[2]),
                              dtype=np.uint8)
            bigger[:, :self.data.shape[1]] = self.data
            self.data = bigger
        x = self.count * self.strip_width
        self.data[:, x:x + self.strip_width] = strip
        self.count += 1

    def image(self):
        """The panorama of the strips added so far (a view; no copy)."""
        return self.data[:, :self.count * self.strip_width]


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
