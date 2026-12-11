"""Show_Pictures with a split_metadata.csv that has no cars opens and draws (it used to raise UnboundLocalError).

Needs a display (skipped without one; run it under xvfb-run). Synthetic panorama in a temp folder.
"""
import sys
import tempfile
from types import SimpleNamespace

from _helpers import viewer_skip_reason, make_viewer_files, load_viewer


def main():
    reason = viewer_skip_reason()
    if reason:
        print(f"SKIPPED: {reason}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        temp = make_viewer_files(tmp, 3000, 100, car_count=0)
        sp = load_viewer(temp)
        app = sp.PanoramaViewer()
        try:
            app.update()
            assert app.splits == [] and len(app.images) == 1, "only the panorama strip should be drawn"
            app.on_zoom(SimpleNamespace(delta=120, num=0))
            app.update()
            assert app.text_y > app.scaled_h, "text_y must exist and sit below the panorama"
        finally:
            app.destroy()
    print("no cars ok")


if __name__ == "__main__":
    main()
