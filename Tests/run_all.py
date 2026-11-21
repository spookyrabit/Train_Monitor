"""One test runner. Each test is its own file: Tests/test_*.py (exit code 0 = pass).

  python3 Tests/run_all.py            -> "X Tests Pass X Fail" + names of failed tests
  python3 Tests/run_all.py NAME       -> full output of that one test (NAME = file name or part of it)
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TIMEOUT = 120


def run(path):
    try:
        p = subprocess.run([sys.executable, str(path)], capture_output=True, text=True,
                           timeout=TIMEOUT, cwd=ROOT.parent)
        return p.returncode == 0, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return False, f"timed out after {TIMEOUT} s"


def main():
    tests = sorted(ROOT.rglob("test_*.py"))
    if len(sys.argv) > 1:
        hits = [t for t in tests if sys.argv[1] in t.name]
        if not hits:
            print(f"No test matches {sys.argv[1]}"); return 1
        ok, out = run(hits[0])
        print(out); print("PASS" if ok else "FAIL"); return 0 if ok else 1
    if not tests:
        print("0 Tests Pass 0 Fail (no tests found)"); return 0
    failed = [t for t in tests if not run(t)[0]]
    print(f"{len(tests) - len(failed)} Tests Pass {len(failed)} Fail")
    for t in failed:
        print(f"FAIL {t.relative_to(ROOT.parent)}  (details: python3 Tests/run_all.py {t.name})")
    return 1 if failed else 0


sys.exit(main())
