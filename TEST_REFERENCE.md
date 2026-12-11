# Test reference (Train_Monitor)

Run: `python3 Tests/run_all.py` → "X Tests Pass X Fail" + failed names. One test: `python3 Tests/run_all.py <name>`. Exit code 0 = pass.

Runner: `Tests/run_all.py` (runs each `Tests/test_*.py`, one test per file). Shared helpers: none yet.

| Test | What it checks |
|---|---|
| test_prep_paths.py | `paths.py` constants and Choose_Video, Clear_Folder, Save_Train_Info run from another cwd on a temp layout |
