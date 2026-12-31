"""Split_Panorama on panoramas too short for its smoothing window (needs OpenCV and scipy; skipped without them).

60 and 120 px wide (narrower than SAVGOL_WINDOW = 101 and than a car): the script stops with a clear message and
a non-zero exit, no traceback, and writes no split_metadata.csv. edge_profile on such a panorama still gives one
value per column (the window shrinks to fit). A 200 px wide panorama is smoothed with the full window, as before.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Image_Prep"))

try:
    import cv2
    import matplotlib  # noqa: F401
    import scipy  # noqa: F401
except ImportError as err:
    print(f"SKIPPED: {err}")
    sys.exit(0)

import numpy as np  # noqa: E402
import Split_Panorama as sp  # noqa: E402


def panorama(width, h=120):
    """Bright car body with a dark gap in the middle (so there are edges to find)."""
    img = np.full((h, width, 3), 180, np.uint8)
    img[:, width // 2 - 5:width // 2 + 5] = 20
    return img


def main():
    assert sp.savgol_window(1000) == sp.SAVGOL_WINDOW
    assert sp.savgol_window(60) == 59 and sp.savgol_window(59) == 59 and sp.savgol_window(4) is None
    for width in (3, 60, 120):
        assert len(sp.edge_profile(panorama(width))) == width, width

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        (root / "Image_Prep").mkdir(parents=True)
        (root / "TEMP").mkdir()
        shutil.copy(REPO / "paths.py", root / "paths.py")
        shutil.copy(REPO / "Image_Prep" / "Split_Panorama.py", root / "Image_Prep" / "Split_Panorama.py")
        pano_file = root / "TEMP" / sp.PANORAMA_FILE.name
        for width in (60, 120):
            cv2.imwrite(str(pano_file), panorama(width))
            p = subprocess.run([sys.executable, str(root / "Image_Prep" / "Split_Panorama.py")], cwd=tmp,
                               capture_output=True, text=True, timeout=60)
            out = p.stdout + p.stderr
            assert p.returncode != 0, f"{width} px: exit 0\n{out}"
            assert "Traceback" not in out, f"{width} px: traceback\n{out}"
            assert "too narrow" in out and f"{width} px" in out, f"{width} px: unclear message\n{out}"
            assert not (root / "TEMP" / "split_metadata.csv").exists(), f"{width} px: wrote split_metadata.csv"
    print("OK")


if __name__ == "__main__":
    main()
