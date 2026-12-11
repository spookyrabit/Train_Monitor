"""Show_Pictures at maximum zoom draws only the strip on screen and stays small in RAM.

A synthetic 30,000 x 1,080 px panorama with cars. The old viewer resized the whole panorama at every zoom
step: at MAX_SCALE that is 150,000 x 5,400 px (2.4 GB as RGB). Needs a display (skipped without one;
run under xvfb-run). The viewer runs in a child process (its own peak RSS) with a 3 GB address-space limit,
so a regression fails with MemoryError instead of eating the PC's RAM.
"""
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from _helpers import viewer_skip_reason, make_viewer_files, load_viewer

PANO_W, PANO_H, CARS = 30000, 1080, 25
PEAK_LIMIT_MB = 1024      # the card: well below 1 GB
ADDRESS_LIMIT = 3 * 1024 ** 3


def child(temp):
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_LIMIT, ADDRESS_LIMIT))
    sp = load_viewer(temp)
    from view_window import MARGIN
    app = sp.PanoramaViewer()
    try:
        app.update()
        for _ in range(3):                                  # real zoom path
            app.on_zoom(SimpleNamespace(delta=120, num=0))
            app.update()
        app.set_scale(app.max_scale)                        # then the largest zoom
        for fraction in (0.0, 0.5, 0.9, 1.0):               # scroll across the train
            app.canvas.xview_moveto(fraction)
            app.update()
            view_w = app.canvas.winfo_width()
            widest = max(img.width() for img in app.images)
            assert widest <= view_w * (1 + 2 * MARGIN) + 1, f"drew {widest} px for a {view_w} px window"
            assert app.total_w > 10 * widest, "the whole panorama must not be one picture"
    finally:
        app.destroy()
    print(f"scale {app.scale:.2f} total_w {app.total_w} peak_mb {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    reason = viewer_skip_reason()
    if reason:
        print(f"SKIPPED: {reason}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        temp = make_viewer_files(tmp, PANO_W, PANO_H, CARS)
        p = subprocess.run([sys.executable, __file__, "--child", str(temp)], capture_output=True, text=True,
                           timeout=300)
        assert p.returncode == 0, f"viewer failed: {p.stdout}{p.stderr[-1500:]}"
        peak = int(p.stdout.split("peak_mb")[1].split()[0])
        print(p.stdout.strip())
        assert peak < PEAK_LIMIT_MB, f"peak RSS {peak} MB"
    print("memory ok")


if __name__ == "__main__":
    main()
