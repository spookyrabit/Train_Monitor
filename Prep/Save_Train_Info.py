import csv
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import DATABASE_DIR, TEMP_DIR, VIDEO_FILE

# Path to the text file that tells us the folder name
txt_file_path = TEMP_DIR / "Video_Name.txt"

# The result files of a run. Database/<video>/ is the done marker, so it is made only when all of them
# are valid CSVs (a header row; no car rows is a valid empty result).
files_to_move = [TEMP_DIR / "train_car_labels.csv",
                 TEMP_DIR / "Train_car_IDs.csv"
                 ]


def result_problem(path):
    """Why path is not a usable result CSV, or None when it is."""
    if not path.is_file():
        return "missing"
    try:
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        return f"unreadable ({e})"
    if not header or not any(cell.strip() for cell in header):
        return "has no header row"
    return None


problems = [f"{p} {why}" for p in files_to_move if (why := result_problem(p))]
if problems:
    print("[ERROR] Not saving: the video stays not done and is tried again next run.")
    for line in problems:
        print(f"  {line}")
    sys.exit(1)

# Read the folder name from the text file
with open(txt_file_path, "r") as f:
    folder_name = f.read()  # "10-25-2025 14:10:00" (exact, as Clear_Folder and Choose_Video use it)

# Create the target folder if it doesn't exist
target_folder = DATABASE_DIR / folder_name
os.makedirs(target_folder, exist_ok=True)

# Move each file to the target folder
for file_path in files_to_move:
    shutil.move(file_path, target_folder)
    print(f"Moved '{file_path}' to '{target_folder}'")

# The run is saved: delete train.mp4 so the next run starts from a clean folder
if VIDEO_FILE.exists():
    VIDEO_FILE.unlink()
    print(f"Deleted {VIDEO_FILE}")
