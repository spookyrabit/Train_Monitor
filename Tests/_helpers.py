"""Shared helpers for the Prep tests. Not a test (the runner only runs test_*.py).

make_layout() copies paths.py and Prep/ into a temp repo folder, with an empty Videos/ folder.
The steps then run from another cwd, so a path that depends on the cwd shows up.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def make_layout(tmp):
    """Returns (repo folder, other cwd) inside the temp folder tmp."""
    root = Path(tmp) / "repo"
    other_cwd = Path(tmp) / "elsewhere"
    (root / "Prep").mkdir(parents=True)
    (root / "Videos").mkdir()
    other_cwd.mkdir()
    shutil.copy(REPO / "paths.py", root / "paths.py")
    for f in (REPO / "Prep").glob("*.py"):
        shutil.copy(f, root / "Prep" / f.name)
    return root, other_cwd


def add_clip(root, name):
    """A fake clip in Videos/ (not a real video; the steps only copy and rename it)."""
    (root / "Videos" / f"{name}.mp4").write_bytes(b"not a real video")


def run_prep(script, cwd, root):
    """Runs Prep/<script> from cwd and asserts it exits 0. TRAIN_VIDEOS_DIR is removed from the env."""
    env = {k: v for k, v in os.environ.items() if k != "TRAIN_VIDEOS_DIR"}
    p = subprocess.run([sys.executable, str(root / "Prep" / script)], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, f"{script} exit {p.returncode}: {p.stdout}{p.stderr}"
