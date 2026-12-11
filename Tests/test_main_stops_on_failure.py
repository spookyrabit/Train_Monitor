"""Main_Script stops at the first failed step: later steps do not run and the exit code is non-zero.

Uses three tiny fake steps in a temp folder: ok, fail, and one that writes a marker file.
"""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import Main_Script  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ok = tmp / "ok.py"
        ok.write_text(f"open({str(tmp / 'ok.marker')!r}, 'w').close()\n")
        fail = tmp / "fail.py"
        fail.write_text("import sys\nsys.exit(2)\n")
        later = tmp / "later.py"
        later.write_text(f"open({str(tmp / 'later.marker')!r}, 'w').close()\n")
        Main_Script.RANGE_SCRIPTS = [str(ok), str(fail), str(later)]

        code = Main_Script.main()

        assert (tmp / "ok.marker").exists(), "the step before the failure did not run"
        assert not (tmp / "later.marker").exists(), "a step after the failure ran"
        assert code != 0, f"exit code {code} is not non-zero"
    print("stops on failure ok")


if __name__ == "__main__":
    main()
