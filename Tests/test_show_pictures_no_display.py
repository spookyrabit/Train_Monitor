"""Tools/Show_Pictures.py without a display (server, cron, ssh) prints a message and exits 0 instead of a TclError.

Runs the real script with DISPLAY and WAYLAND_DISPLAY removed.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from _helpers import viewer_skip_reason

REPO = Path(__file__).resolve().parent.parent


def main():
    reason = viewer_skip_reason(need_display=False)
    if reason:
        print(f"SKIPPED: {reason}")
        return
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run([sys.executable, str(REPO / "Tools" / "Show_Pictures.py")], cwd=tmp, env=env,
                           capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, f"exit {p.returncode}: {p.stdout}{p.stderr}"
    assert "Viewer not shown" in p.stdout, p.stdout
    assert "Traceback" not in p.stderr, p.stderr
    print("no display ok")


if __name__ == "__main__":
    main()
