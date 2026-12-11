"""When Choose_Video has no video to process (exit 3), Main_Script stops quietly: exit 0, later steps do not run.

Runs the real Prep/Choose_Video.py against an empty temp Videos folder (no real video is touched).
"""
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TMP = tempfile.TemporaryDirectory()
os.environ["TRAIN_VIDEOS_DIR"] = TMP.name  # read by paths.py when it is imported below
sys.path.insert(0, str(REPO))
import Main_Script  # noqa: E402


def main():
    try:
        marker = Path(TMP.name) / "later.marker"
        later = Path(TMP.name) / "later.py"
        later.write_text(f"open({str(marker)!r}, 'w').close()\n")
        Main_Script.RANGE_SCRIPTS = [Main_Script.CHOOSE_VIDEO, str(later)]

        code = Main_Script.main()

        assert code == 0, f"exit code {code}, expected 0 for nothing to do"
        assert not marker.exists(), "a step after Choose_Video ran although there was nothing to do"
        print("stops when nothing to do ok")
    finally:
        TMP.cleanup()


if __name__ == "__main__":
    main()
