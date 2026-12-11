import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import ROOT, VIDEOS_DIR, DATABASE_DIR


def find_and_copy_missing_video():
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
                return  # Stop after handling one video

    print("All videos have corresponding folders.")

if __name__ == "__main__":
    find_and_copy_missing_video()
