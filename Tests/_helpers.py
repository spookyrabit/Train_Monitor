"""Shared helpers for the Prep tests. Not a test (the runner only runs test_*.py).

make_layout() copies paths.py and Prep/ into a temp repo folder, with an empty Videos/ folder.
The steps then run from another cwd, so a path that depends on the cwd shows up.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def make_layout(tmp):
    """Returns (repo folder, other cwd) inside the temp folder tmp."""
    root = Path(tmp) / "repo"
    other_cwd = Path(tmp) / "elsewhere"
    (root / "Prep").mkdir(parents=True)
    (root / "Videos").mkdir()
    other_cwd.mkdir()
    shutil.copy(REPO / "paths.py", root / "paths.py")
    for f in (REPO / "Prep").glob("*.py"):
        shutil.copy(f, root / "Prep" / f.name)
    return root, other_cwd


def add_clip(root, name):
    """A fake clip in Videos/ (not a real video; the steps only copy and rename it)."""
    (root / "Videos" / f"{name}.mp4").write_bytes(b"not a real video")


LABELS_HEADER = "filename,label,confidence,height,height_category\n"
IDS_HEADER = "filename,Car_Type,ID\n"


def write_results(root):
    """Both result CSVs in TEMP/ as Label.py and Read_IDs.py write them for a train with no cars (header only)."""
    (root / "TEMP" / "train_car_labels.csv").write_text(LABELS_HEADER)
    (root / "TEMP" / "Train_car_IDs.csv").write_text(IDS_HEADER)


def run_prep(script, cwd, root):
    """Runs Prep/<script> from cwd and asserts it exits 0. TRAIN_VIDEOS_DIR is removed from the env."""
    env = {k: v for k, v in os.environ.items() if k != "TRAIN_VIDEOS_DIR"}
    p = subprocess.run([sys.executable, str(root / "Prep" / script)], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, f"{script} exit {p.returncode}: {p.stdout}{p.stderr}"


# ---- Show_Pictures tests (Tk viewer) ----

def viewer_skip_reason(need_display=True):
    """Why a Show_Pictures test cannot run here (Tk, Pillow's ImageTk, a display), or None when it can."""
    try:
        import tkinter
        from PIL import ImageTk  # noqa: F401  (a separate package on some systems)
    except ImportError as err:
        return f"{err}"
    if need_display:
        try:
            tkinter.Tk().destroy()
        except Exception:
            return "no display for Tk"
    return None


def make_viewer_files(tmp, pano_w, pano_h, car_count):
    """Writes a synthetic train into tmp/TEMP the way the pipeline leaves it: panorama PNG,
    split_metadata.csv and the three rows of car pictures (car_count = 0 gives a header-only csv).
    Returns the TEMP folder."""
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(REPO))
    from paths import PANORAMA_FILE
    temp = Path(tmp) / "TEMP"
    for d in ("train_cars", "train_cars_cropped", "train_cars_filtered"):
        (temp / d).mkdir(parents=True)
    pano = Image.new("RGB", (pano_w, pano_h), (40, 40, 40))
    draw = ImageDraw.Draw(pano)
    car_w = pano_w // max(1, car_count + 1)
    rows = ["car_id,x1,x2,width_px,filename"]
    for i in range(car_count):
        x1 = (i + 1) * car_w // 2 + i * car_w // 2
        draw.rectangle((x1, pano_h // 8, x1 + car_w - 20, pano_h - 20), fill=(60 + 20 * i % 190, 90, 160))
        picture = pano.crop((x1, 0, x1 + car_w, pano_h))
        name = f"car_{i + 1:02d}"
        picture.save(temp / "train_cars" / f"{name}.jpg")
        picture.crop((0, pano_h // 8, car_w, pano_h - 20)).save(temp / "train_cars_cropped" / f"{name}.jpg")
        picture.crop((0, 0, car_w // 3, pano_h // 4)).save(temp / "train_cars_filtered" / f"{name}_region1.jpg")
        rows.append(f"{i + 1},{x1},{x1 + car_w},{car_w},{name}.jpg")
    pano.save(temp / PANORAMA_FILE.name)
    (temp / "split_metadata.csv").write_text("\n".join(rows) + "\n")
    (temp / "Train_car_IDs.csv").write_text("filename,Car_Type,ID\n" + "".join(
        f"car_{i + 1:02d}.jpg,Boxcar,ABC {1000 + i}\n" for i in range(car_count)))
    return temp


def load_viewer(temp):
    """Imports Tools/Show_Pictures.py with its file paths pointing into temp (a TEMP folder)."""
    sys.path.insert(0, str(REPO / "Tools"))
    sys.path.insert(0, str(REPO))
    import Show_Pictures as sp
    from paths import PANORAMA_FILE
    temp = Path(temp)
    sp.PANORAMA_PATH = str(temp / PANORAMA_FILE.name)
    sp.METADATA_PATH = str(temp / "split_metadata.csv")
    sp.CARINFO_PATH = str(temp / "Train_car_IDs.csv")
    sp.LAYERS = [(str(temp / "train_cars"), ""), (str(temp / "train_cars_cropped"), ""),
                 (str(temp / "train_cars_filtered"), "_region1")]
    return sp
