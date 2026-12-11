"""A panorama wider than JPEG allows (65,500 px) is saved as PNG and read back (needs OpenCV; skipped without it).

Small height keeps it light: the width is what the JPEG limit is about.
"""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Video_to_Panorama"))

try:
    import cv2
except ImportError:
    print("SKIPPED: OpenCV (cv2) is not installed for this Python")
    sys.exit(0)

import numpy as np  # noqa: E402
import paths  # noqa: E402
from panorama_io import PanoramaBuffer, save_image  # noqa: E402

JPEG_MAX = 65500  # the JPEG format's limit per side (not a number from the code)
HEIGHT, STRIP_W = 4, 35


def main():
    frames = JPEG_MAX // STRIP_W + 5  # a bit more than JPEG holds
    buf = PanoramaBuffer(HEIGHT, STRIP_W, frames)
    for i in range(frames):
        buf.add(np.full((HEIGHT, STRIP_W, 3), i % 251, np.uint8))
    image = buf.image()
    assert image.shape[1] > JPEG_MAX, image.shape

    with tempfile.TemporaryDirectory() as tmp:
        # JPEG cannot hold it: save_image says so instead of passing quietly.
        try:
            save_image(Path(tmp) / "pano.jpg", image)
        except RuntimeError as e:
            assert "pano.jpg" in str(e), e
        else:
            raise AssertionError("a JPEG wider than 65,500 px was reported as saved")

        # The panorama file name (PNG) holds it and reads back identical.
        path = Path(tmp) / paths.PANORAMA_FILE.name
        save_image(path, image)
        back = cv2.imread(str(path))
        assert back is not None and np.array_equal(back, image), "PNG did not read back the same"
    print("OK")


if __name__ == "__main__":
    main()
