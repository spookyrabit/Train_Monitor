"""The picture viewer is a step only with `--view`: a normal run (cron, no display) never opens a window.

Main_Script.run_script is replaced by a recorder, so no real step runs.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import Main_Script  # noqa: E402


def run(argv):
    ran = []
    Main_Script.run_script = lambda path: ran.append(path) or 0
    code = Main_Script.main(argv)
    assert code == 0, f"exit code {code}"
    return ran


def main():
    default = run([])
    assert Main_Script.VIEW_SCRIPT not in default, "the viewer ran without --view"
    assert default == Main_Script.RANGE_SCRIPTS and default[-1] == Main_Script.SAVE_SCRIPT, default

    with_view = run(["--view"])
    assert with_view.count(Main_Script.VIEW_SCRIPT) == 1, with_view
    assert with_view[-2:] == [Main_Script.VIEW_SCRIPT, Main_Script.SAVE_SCRIPT], "viewer goes right before the save"
    assert [s for s in with_view if s != Main_Script.VIEW_SCRIPT] == default, "other steps unchanged"

    # With a different step list (as the other Main_Script tests use) --view appends the viewer.
    Main_Script.RANGE_SCRIPTS = ["a.py", "b.py"]
    assert run(["--view"]) == ["a.py", "b.py", Main_Script.VIEW_SCRIPT]
    print("view option ok")


if __name__ == "__main__":
    main()
