# run_range_once.py
import argparse
import subprocess
import sys
import time
from datetime import datetime

from paths import ROOT

# Exit code of Prep/Choose_Video.py when no video needs processing: a normal stop, not a failure.
NOTHING_TO_DO_EXIT = 3
CHOOSE_VIDEO = "Prep/Choose_Video.py"
# The picture viewer is opt-in (`python Main_Script.py --view`): an open window would stop every unattended run.
VIEW_SCRIPT = "Tools/Show_Pictures.py"
SAVE_SCRIPT = "Prep/Save_Train_Info.py"

RANGE_SCRIPTS = [
    r"Prep/Choose_Video.py",
    r"Prep/Clear_Folder.py",
    r"Prep/Align_Video.py",
    r"Video_to_Panorama/Rectangle_Tracking_Panorama.py",
    r"Image_Prep/Split_Panorama.py",
    r"Image_Prep/Crop_To_Car_Height.py",
    r"Car_Proccessing/Label.py",
    r"Car_Proccessing/Read_IDs.py",
    r"Prep/Save_Train_Info.py"
]

def run_script(path):
    """Run one step. Returns its exit code."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Running: {path}")
    start = time.monotonic()
    result = subprocess.run([sys.executable, path], cwd=ROOT)
    took = time.monotonic() - start
    if result.returncode == 0:
        print(f"[{ts}] Completed: {path} ({took:.1f} s)")
    else:
        print(f"[{ts}] Exit {result.returncode}: {path} (after {took:.1f} s)")
    return result.returncode

def steps(view=False):
    """The scripts to run, in order. view=True adds the picture viewer just before the results are saved."""
    scripts = list(RANGE_SCRIPTS)
    if view:
        scripts.insert(scripts.index(SAVE_SCRIPT) if SAVE_SCRIPT in scripts else len(scripts), VIEW_SCRIPT)
    return scripts

def main(argv=()):
    parser = argparse.ArgumentParser(description="Run the train pipeline for one video.")
    parser.add_argument("--view", action="store_true", help="open the picture viewer before the results are saved")
    args = parser.parse_args(argv)
    for script in steps(args.view):
        code = run_script(script)
        if code == 0:
            continue
        if script == CHOOSE_VIDEO and code == NOTHING_TO_DO_EXIT:
            print("No video needs processing. Stopping.")
            return 0
        # A failed step: the later steps would work on missing or stale files, so stop here.
        print(f"Stopped at {script}; the remaining steps did not run.")
        return code or 1
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
