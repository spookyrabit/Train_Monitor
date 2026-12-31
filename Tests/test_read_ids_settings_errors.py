"""Read_IDs.load_settings on a temp copy of Settings/: a missing or broken file raises SettingsError naming
the file, and the file is left as it was (no default written). Needs OpenCV (Read_IDs imports it); skipped without it.
"""
import shutil
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "Car_Proccessing"))

try:
    import cv2  # noqa: F401
except ImportError:
    print("SKIPPED: OpenCV (cv2) is not installed for this Python")
    sys.exit(0)


def expect_error(settings_dir, file_name):
    import Read_IDs as RI
    try:
        RI.load_settings(settings_dir)
    except RI.SettingsError as e:
        assert file_name in str(e), str(e)
        return
    raise AssertionError(f"no error for {file_name}")


def main():
    sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["easyocr"] = types.SimpleNamespace(Reader=lambda *a, **k: None)
    import Read_IDs as RI
    with tempfile.TemporaryDirectory() as tmp:
        settings = Path(tmp) / "Settings"
        shutil.copytree(REPO / "Settings", settings)
        main_regions, second, rules = RI.load_settings(settings)
        assert "Boxcar" in main_regions and "Diesel Engine" in second and "Diesel Engine" in rules

        regions = settings / "car_ID_regions.json"
        broken = regions.read_text()[:-5]        # the real file cut short = invalid JSON
        regions.write_text(broken)
        expect_error(settings, "car_ID_regions.json")
        assert regions.read_text() == broken, "broken settings file was changed"

        regions.write_text("[1, 2]")             # valid JSON but not an object
        expect_error(settings, "car_ID_regions.json")

        regions.unlink()
        expect_error(settings, "car_ID_regions.json")
        assert not regions.exists(), "a default settings file was written"
    print("OK")


if __name__ == "__main__":
    main()
