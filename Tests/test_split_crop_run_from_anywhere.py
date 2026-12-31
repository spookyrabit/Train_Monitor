"""Split_Panorama and Crop_To_Car_Height read and write TEMP/ next to paths.py, wherever they are started from
(needs OpenCV, scipy, tqdm, matplotlib; skipped without them).

A temp copy of the repo (paths.py, Main_Script.py, Image_Prep/) gets a synthetic panorama. The two steps run
(1) through Main_Script.run_script, the way the pipeline starts them, and (2) as plain scripts from another folder.
Both times split_metadata.csv and the cropped pictures land in the copy's TEMP/, and nothing is written to the cwd.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

try:
    import cv2
    import matplotlib  # noqa: F401
    import scipy  # noqa: F401
    import tqdm  # noqa: F401
except ImportError as err:
    print(f"SKIPPED: {err}")
    sys.exit(0)

import numpy as np  # noqa: E402

STEPS = ("Image_Prep/Split_Panorama.py", "Image_Prep/Crop_To_Car_Height.py")


def make_layout(tmp):
    root, elsewhere = Path(tmp) / "repo", Path(tmp) / "elsewhere"
    (root / "Image_Prep").mkdir(parents=True)
    (root / "TEMP").mkdir()
    elsewhere.mkdir()
    for rel in ("paths.py", "Main_Script.py", *STEPS):
        shutil.copy(REPO / rel, root / rel)
    # Three cars of 400 px with dark gaps, each with a roof and a rail line.
    img = np.full((220, 3 * 400 + 2 * 24, 3), 25, np.uint8)
    for i in range(3):
        x = i * 424
        img[60:180, x:x + 400] = (160 + 20 * i, 140, 120)
    img[195:200, :] = 255
    sys.path.insert(0, str(root))
    import paths
    cv2.imwrite(str(root / "TEMP" / paths.PANORAMA_FILE.name), img)
    sys.path.remove(str(root))
    del sys.modules["paths"]
    return root, elsewhere


def check_outputs(root, elsewhere, how):
    temp = root / "TEMP"
    lines = (temp / "split_metadata.csv").read_text().splitlines()
    assert lines[0] == "car_id,x1,x2,width_px,filename" and len(lines) == 4, f"{how}: {lines}"
    cropped = sorted(p.name for p in (temp / "train_cars_cropped").glob("car_*.jpg"))
    assert cropped == ["car_01.jpg", "car_02.jpg", "car_03.jpg"], f"{how}: {cropped}"
    assert not any(elsewhere.iterdir()), f"{how}: wrote into the cwd: {list(elsewhere.iterdir())}"


def main():
    env = dict(os.environ, MPLBACKEND="Agg")
    with tempfile.TemporaryDirectory() as tmp:
        root, elsewhere = make_layout(tmp)
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import Main_Script as m; "
                "sys.exit(max(m.run_script(s) for s in sys.argv[2:]))")
        p = subprocess.run([sys.executable, "-c", code, str(root), *STEPS], cwd=elsewhere, env=env,
                           capture_output=True, text=True, timeout=120)
        assert p.returncode == 0, f"through Main_Script: exit {p.returncode}\n{p.stdout[-2000:]}{p.stderr[-2000:]}"
        check_outputs(root, elsewhere, "through Main_Script")

        for d in ("train_cars", "train_cars_cropped"):
            shutil.rmtree(root / "TEMP" / d)
        (root / "TEMP" / "split_metadata.csv").unlink()
        for step in STEPS:
            p = subprocess.run([sys.executable, str(root / step)], cwd=elsewhere, env=env,
                               capture_output=True, text=True, timeout=120)
            assert p.returncode == 0, f"{step} from another cwd: exit {p.returncode}\n{p.stderr[-2000:]}"
        check_outputs(root, elsewhere, "from another cwd")
    print("OK")


if __name__ == "__main__":
    main()
