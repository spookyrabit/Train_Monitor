"""Each video is processed once: a finished run marks its clip done and removes train.mp4.

Two fake clips; two full Prep runs (Choose, Clear, Save) from another cwd.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers import make_layout, add_clip, run_prep  # noqa: E402

FIRST = "10-22-2025 13:22:00"
SECOND = "10-25-2025 14:10:00"


def one_run(root, cwd):
    run_prep("Choose_Video.py", cwd, root)
    run_prep("Clear_Folder.py", cwd, root)
    (root / "TEMP" / "train_car_labels.csv").write_text("a,b\n")  # stands in for the pipeline output
    run_prep("Save_Train_Info.py", cwd, root)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root, cwd = make_layout(tmp)
        add_clip(root, FIRST)
        add_clip(root, SECOND)

        one_run(root, cwd)
        assert (root / "Database" / FIRST / "train_car_labels.csv").is_file()
        assert not (root / "Database" / SECOND).exists()
        assert not (root / "train.mp4").exists(), "train.mp4 was not removed after the save"

        one_run(root, cwd)
        assert (root / "Database" / SECOND / "train_car_labels.csv").is_file(), \
            "second run did not pick the second clip"
        assert not (root / "train.mp4").exists()
        assert list(root.glob("*.mp4")) == [], "a video file was left in the repo folder"
    print("one video per run ok")


if __name__ == "__main__":
    main()
