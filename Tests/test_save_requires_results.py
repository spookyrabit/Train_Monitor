"""Save_Train_Info makes Database/<video>/ (the done marker) only when both result CSVs are there and valid.

A missing or empty (0-byte) result file: exit non-zero, no Database folder, train.mp4 kept, and the next
Choose_Video picks the same clip. Both CSVs with only a header (a train with no cars) still count as done.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers import IDS_HEADER, make_layout, add_clip, run_prep, write_results  # noqa: E402

CLIP = "10-22-2025 13:22:00"


def save(cwd, root):
    env = {k: v for k, v in os.environ.items() if k != "TRAIN_VIDEOS_DIR"}
    return subprocess.run([sys.executable, str(root / "Prep" / "Save_Train_Info.py")], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=60)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root, cwd = make_layout(tmp)
        add_clip(root, CLIP)
        run_prep("Choose_Video.py", cwd, root)
        run_prep("Clear_Folder.py", cwd, root)
        temp = root / "TEMP"

        # No result CSVs at all, then only the IDs CSV, then a 0-byte labels CSV.
        for prepare in (lambda: None,
                        lambda: (temp / "Train_car_IDs.csv").write_text(IDS_HEADER),
                        lambda: (temp / "train_car_labels.csv").write_text("")):
            prepare()
            p = save(cwd, root)
            assert p.returncode != 0, f"saved without valid results: {p.stdout}"
            assert not (root / "Database" / CLIP).exists(), "Database folder made without the results"
            assert (root / "train.mp4").exists(), "train.mp4 deleted by a failed save"

        # The video is not done, so the next run picks the same clip again.
        run_prep("Choose_Video.py", cwd, root)
        run_prep("Clear_Folder.py", cwd, root)
        assert (temp / "Video_Name.txt").read_text() == CLIP

        # Both CSVs valid (header only = no cars found): saved as done.
        write_results(root)
        run_prep("Save_Train_Info.py", cwd, root)
        saved = root / "Database" / CLIP
        assert (saved / "train_car_labels.csv").is_file() and (saved / "Train_car_IDs.csv").is_file()
        assert not (root / "train.mp4").exists()
    print("save requires results ok")


if __name__ == "__main__":
    main()
