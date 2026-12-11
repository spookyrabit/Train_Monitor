"""The Prep scripts find their folders from the repo layout, not from the current directory.

Runs the Prep steps in a temp copy of the repo layout (fake clip, no real video) from another cwd.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import paths  # noqa: E402

CLIP = "10-22-2025 13:22:00"


def run(script, cwd, root):
    env = {k: v for k, v in os.environ.items() if k != "TRAIN_VIDEOS_DIR"}
    p = subprocess.run([sys.executable, str(root / "Prep" / script)], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr


def main():
    # 1. The path constants are built from the repo folder, whatever the cwd is.
    assert paths.ROOT == REPO, paths.ROOT
    assert paths.VIDEOS_DIR == REPO / "Videos"
    assert paths.DATABASE_DIR == REPO / "Database" and paths.TEMP_DIR == REPO / "TEMP"
    assert paths.VIDEO_FILE == REPO / "train.mp4"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        other_cwd = Path(tmp) / "elsewhere"
        (root / "Prep").mkdir(parents=True)
        other_cwd.mkdir()
        shutil.copy(REPO / "paths.py", root / "paths.py")
        for f in (REPO / "Prep").glob("*.py"):
            shutil.copy(f, root / "Prep" / f.name)
        (root / "Videos").mkdir()
        (root / "Videos" / f"{CLIP}.mp4").write_bytes(b"not a real video")

        # 2. Choose_Video copies the clip that has no Database folder, from another cwd.
        run("Choose_Video.py", other_cwd, root)
        assert (root / f"{CLIP}.mp4").is_file(), "Choose_Video did not copy the clip to the repo folder"

        # 3. Clear_Folder writes TEMP/Video_Name.txt and renames the copy to train.mp4 under the repo.
        run("Clear_Folder.py", other_cwd, root)
        assert (root / "TEMP" / "Video_Name.txt").read_text() == CLIP
        assert (root / "train.mp4").is_file()

        # 4. Save_Train_Info moves TEMP results into Database/<clip>.
        (root / "TEMP" / "train_car_labels.csv").write_text("a,b\n")
        run("Save_Train_Info.py", other_cwd, root)
        assert (root / "Database" / CLIP / "train_car_labels.csv").is_file()
        assert not (other_cwd / "Database").exists(), "a file was written under the cwd"

    print("paths ok")


if __name__ == "__main__":
    main()
