import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import DATABASE_DIR, TEMP_DIR, VIDEO_FILE

# Path to the text file that tells us the folder name
txt_file_path = TEMP_DIR / "Video_Name.txt"

# List of files we want to move
files_to_move = [TEMP_DIR / "train_car_labels.csv",
                 TEMP_DIR / "Train_car_IDs.csv"
                 ]  # Add more file paths here if needed

# Read the folder name from the text file
with open(txt_file_path, "r") as f:
    folder_name = f.read()  # "10-25-2025 14:10:00" (exact, as Clear_Folder and Choose_Video use it)

# Create the target folder if it doesn't exist
target_folder = DATABASE_DIR / folder_name
os.makedirs(target_folder, exist_ok=True)

# Move each file to the target folder
for file_path in files_to_move:
    if file_path.exists():
        shutil.move(file_path, target_folder)
        print(f"Moved '{file_path}' to '{target_folder}'")
    else:
        print(f"File '{file_path}' does not exist. Skipping.")

# The run is saved: delete train.mp4 so the next run starts from a clean folder
if VIDEO_FILE.exists():
    VIDEO_FILE.unlink()
    print(f"Deleted {VIDEO_FILE}")
