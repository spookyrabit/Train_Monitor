"""A video whose file name ends in a space is marked done by its Database folder, so it is not copied again.

One fake clip named with a trailing space; a full run (Choose, Clear, Save) from another cwd, then Choose again.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers import make_layout, add_clip, run_prep  # noqa: E402

CLIP = "10-22-2025 13:22:00 "  # trailing space, as in the file name "10-22-2025 13:22:00 .mp4"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root, cwd = make_layout(tmp)
        add_clip(root, CLIP)

        run_prep("Choose_Video.py", cwd, root)
        run_prep("Clear_Folder.py", cwd, root)
        (root / "TEMP" / "train_car_labels.csv").write_text("a,b\n")  # stands in for the pipeline output
        run_prep("Save_Train_Info.py", cwd, root)
        assert (root / "Database" / CLIP / "train_car_labels.csv").is_file(), \
            "Save_Train_Info did not create the Database folder under the video's exact name"

        # Choose_Video must now see the video as done: exit 3 (nothing to do), no copy into the repo folder.
        env = {k: v for k, v in os.environ.items() if k != "TRAIN_VIDEOS_DIR"}
        p = subprocess.run([sys.executable, str(root / "Prep" / "Choose_Video.py")], cwd=cwd, env=env,
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 3, f"Choose_Video exit {p.returncode}, expected 3 (nothing to do): {p.stdout}{p.stderr}"
        assert list(root.glob("*.mp4")) == [], "the done video was copied again into the repo folder"
    print("name with spaces ok")


if __name__ == "__main__":
    main()
