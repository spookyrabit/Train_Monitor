import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import ROOT, VIDEOS_DIR, DATABASE_DIR


NOTHING_TO_DO_EXIT = 3  # same value as Main_Script.NOTHING_TO_DO_EXIT


def find_and_copy_missing_video():
    """Copy one unprocessed video into the repo folder. Returns True if it copied one."""
    if not VIDEOS_DIR.is_dir():
        raise SystemExit(f"Videos folder not found: {VIDEOS_DIR} (set TRAIN_VIDEOS_DIR)")

    # Iterate through video files in Videos directory
    for filename in sorted(os.listdir(VIDEOS_DIR)):
        if filename.endswith(".mp4"):
            video_name = os.path.splitext(filename)[0]
            video_path = VIDEOS_DIR / filename
            corresponding_folder = DATABASE_DIR / video_name

            # Check if the corresponding folder exists
            if not corresponding_folder.is_dir():
                # Folder missing → copy video to the repo folder
                destination = ROOT / filename
                shutil.copy2(video_path, destination)
                print(f"Copied '{filename}' to '{destination}' (no folder found).")
                return True  # Stop after handling one video

    print("All videos have corresponding folders.")
    return False

if __name__ == "__main__":
    sys.exit(0 if find_and_copy_missing_video() else NOTHING_TO_DO_EXIT)
