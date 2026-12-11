import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import ROOT as BASE_PATH, TEMP_DIR as TEMP_FOLDER, VIDEO_FILE

# 0. Delete train.mp4 left by an earlier run, so it is never taken as the new video
if VIDEO_FILE.exists():
    VIDEO_FILE.unlink()
    print(f"Deleted old video: {VIDEO_FILE}")

# 1. Delete TEMP if it exists
if TEMP_FOLDER.exists() and TEMP_FOLDER.is_dir():
    shutil.rmtree(TEMP_FOLDER)
    print(f"Deleted existing folder: {TEMP_FOLDER}")

# 2. Recreate TEMP folder
TEMP_FOLDER.mkdir(parents=True, exist_ok=True)
print(f"Created new folder: {TEMP_FOLDER}")

# 3. Find the video that was copied (should only be one .mp4 file)
videos = [p for p in BASE_PATH.glob("*.mp4") if p != VIDEO_FILE]
if not videos:
    print(f"No video found in {BASE_PATH}.")
    sys.exit(1)

if len(videos) > 1:
    names = ", ".join(v.name for v in videos)
    print(f"Error: several videos in {BASE_PATH}: {names}. Remove the extra ones and run again.")
    sys.exit(1)

video_path = videos[0]
video_name = video_path.stem  # e.g. "10-22-2025 13:22:00"
print(f"Processing video: {video_path.name}")

# 4. The Database folder is made by Save_Train_Info when the run is saved, not here:
#    a folder there means the video is done.

# 5. Rename the video to 'train.mp4'
new_video_path = VIDEO_FILE
video_path.rename(new_video_path)
print(f"Renamed video to: {new_video_path.name}")

# 6. Create TEMP/Video_Name.txt and write the video name into it
video_name_file = TEMP_FOLDER / "Video_Name.txt"
with open(video_name_file, "w") as f:
    f.write(video_name)

print(f"Created file: {video_name_file} (contains '{video_name}')")

print("Setup complete. TEMP folder, Database structure, and video name file ready.")
