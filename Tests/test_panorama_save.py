"""save_image (Video_to_Panorama/panorama_io.py) raises a clear error when the image is not written.

The old code ignored cv2.imwrite's result, so a failed save looked like success and later steps ran on nothing.
Also: the panorama path (paths.PANORAMA_FILE) is a PNG and every script that reads it uses that constant.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "Video_to_Panorama"))
import paths  # noqa: E402
from panorama_io import save_image  # noqa: E402


def expect_error(writer, image):
    try:
        save_image("TEMP/x.png", image, writer=writer)
    except RuntimeError as e:
        return str(e)
    raise AssertionError("no RuntimeError")


def main():
    image = np.zeros((7, 11, 3), np.uint8)

    # 1. imwrite returns False: error names the path and the size.
    msg = expect_error(lambda path, img: False, image)
    assert "TEMP/x.png" in msg and "11 x 7" in msg, msg

    # 2. imwrite raises (OpenCV does for a size the format cannot hold): wrapped with the same details.
    def too_wide(path, img):
        raise Exception("Maximum supported image dimension is 65500 pixels")
    msg = expect_error(too_wide, image)
    assert "TEMP/x.png" in msg and "65500" in msg, msg

    # 3. imwrite returns True: no error, and it got the path as a string and the image.
    seen = []
    save_image(Path("TEMP") / "x.png", image, writer=lambda path, img: seen.append((path, img)) or True)
    assert seen and seen[0][0] == str(Path("TEMP") / "x.png") and seen[0][1] is image

    # 4. The panorama is a PNG (JPEG stops at 65,500 px), and its readers use the shared constant.
    assert paths.PANORAMA_FILE.suffix == ".png" and paths.PANORAMA_FILE.parent == paths.TEMP_DIR
    for rel in ("Image_Prep/Split_Panorama.py", "Tools/Show_Pictures.py",
                "Video_to_Panorama/Rectangle_Tracking_Panorama.py"):
        text = (REPO / rel).read_text()
        assert "PANORAMA_FILE" in text, f"{rel} does not use paths.PANORAMA_FILE"
        assert "train_panorama" not in text, f"{rel} still has its own panorama file name"
    print("OK")


if __name__ == "__main__":
    main()
