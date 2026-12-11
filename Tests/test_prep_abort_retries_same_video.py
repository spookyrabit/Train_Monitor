"""A run stopped after Clear_Folder leaves no Database folder, so the next run picks the same clip again.

Two fake clips; the first run is stopped before Save_Train_Info.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _helpers import make_layout, add_clip, run_prep  # noqa: E402

FIRST = "10-22-2025 13:22:00"
SECOND = "10-25-2025 14:10:00"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root, cwd = make_layout(tmp)
        add_clip(root, FIRST)
        add_clip(root, SECOND)

        run_prep("Choose_Video.py", cwd, root)
        run_prep("Clear_Folder.py", cwd, root)
        # the run is aborted here, before Save_Train_Info
        assert not (root / "Database" / FIRST).exists(), "Clear_Folder created the Database folder"

        run_prep("Choose_Video.py", cwd, root)
        run_prep("Clear_Folder.py", cwd, root)
        chosen = (root / "TEMP" / "Video_Name.txt").read_text()
        assert chosen == FIRST, f"after the aborted run the next run chose {chosen!r}, not {FIRST!r}"
    print("abort retries same video ok")


if __name__ == "__main__":
    main()
