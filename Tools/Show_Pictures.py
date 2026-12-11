"""Tk viewer: the panorama, the car pictures under it (three rows) and each car's type and ID.

Opt-in step: `python Main_Script.py --view` runs it before the results are saved. Without a display it
prints a message and exits 0. Only the strip of the panorama on screen (plus a margin) is resized, so
memory stays small at any zoom; the strip is redrawn when you scroll or zoom (see view_window.py).
"""
import tkinter as tk
from PIL import Image, ImageTk
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import PANORAMA_FILE, TEMP_DIR  # noqa: E402
from view_window import (scale_limits, clamp_scale, draw_range, needs_redraw, clip_to_range,  # noqa: E402
                         visible_splits, layout)

PANORAMA_PATH = str(PANORAMA_FILE)
Image.MAX_IMAGE_PIXELS = None  # our own output: a long train is wider than the default size limit
METADATA_PATH = str(TEMP_DIR / "split_metadata.csv")
CARINFO_PATH = str(TEMP_DIR / "Train_car_IDs.csv")

LAYERS = [
    (str(TEMP_DIR / "train_cars"), ""),
    (str(TEMP_DIR / "train_cars_cropped"), ""),
    (str(TEMP_DIR / "train_cars_filtered"), "_region1")
]

class PanoramaViewer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Panorama Multi-Layer + Car Info Viewer")

        # Load all data (the panorama is decoded once; the viewer only ever resizes a strip of it)
        self.panorama = Image.open(PANORAMA_PATH)
        self.panorama.load()
        self.pano_w, self.pano_h = self.panorama.size
        self.splits = self.load_metadata()
        self.carinfo = self.load_carinfo()
        self.layer_heights = [self.tallest_picture(layer) for layer in LAYERS]

        # Auto-fit scale
        screen_w = self.winfo_screenwidth()
        self.geometry(f"{screen_w}x{int(self.winfo_screenheight() * 0.8)}+0+0")
        self.scale = screen_w / self.pano_w
        self.min_scale, self.max_scale = scale_limits(self.pano_w, self.scale)
        self.scale = clamp_scale(self.scale, self.min_scale, self.max_scale)

        # Canvas and Scrollbar
        self.canvas = tk.Canvas(self, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.h_scroll = tk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=self.on_xscroll)
        self.h_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        # Bind zoom events
        self.bind("<MouseWheel>", self.on_zoom)
        self.bind("<Button-4>", self.on_zoom)
        self.bind("<Button-5>", self.on_zoom)
        self.canvas.bind("<Configure>", lambda e: self.schedule())

        # Internal refs
        self.images = []
        self.drawn = None          # (a, b): the canvas strip that is drawn now
        self.total_w = 0
        self.redraw_job = None
        self.set_scale(self.scale)

    def load_metadata(self):
        splits = []
        with open(METADATA_PATH, newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                row = {k: (int(v) if k in ['x1','x2','width_px','car_id'] else v) for k, v in row.items()}
                splits.append(row)
        return splits

    def load_carinfo(self):
        info = {}
        if not os.path.exists(CARINFO_PATH):
            return info
        with open(CARINFO_PATH, newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                filename = row['filename'].strip()
                info[filename] = {
                    "Car_Type": row.get("Car_Type", "").strip(),
                    "ID": row.get("ID", "").strip()
                }
        return info

    @staticmethod
    def car_path(split, layer):
        layer_dir, suffix = layer
        filename = os.path.splitext(split['filename'])[0] + suffix + ".jpg"
        return os.path.join(layer_dir, os.path.basename(filename))

    def tallest_picture(self, layer):
        """Source height of the tallest picture in a row; only the file headers are read."""
        tallest = 0
        for split in self.splits:
            try:
                with Image.open(self.car_path(split, layer)) as img:
                    tallest = max(tallest, img.height)
            except Exception:
                continue
        return tallest

    def set_scale(self, scale):
        """New zoom: size the canvas for the whole panorama (nothing big is drawn yet) and keep the centre."""
        view_w = max(1, self.canvas.winfo_width())
        centre = (self.canvas.canvasx(view_w / 2) / self.scale) if self.total_w else 0
        self.scale = scale
        self.total_w = max(1, int(self.pano_w * scale))
        self.scaled_h = max(1, int(self.pano_h * scale))
        self.row_ys, self.text_y, total_height = layout(self.scaled_h, self.layer_heights, scale)
        self.canvas.config(scrollregion=(0, 0, self.total_w, total_height))
        if centre:
            self.canvas.xview_moveto(max(0.0, (centre * scale - view_w / 2) / self.total_w))
        self.drawn = None
        self.schedule()

    def on_xscroll(self, first, last):
        self.h_scroll.set(first, last)
        self.schedule()

    def schedule(self):
        """Redraw once when idle (scroll and resize events come in bursts)."""
        if self.redraw_job is None:
            self.redraw_job = self.after_idle(self.redraw)

    def redraw(self):
        """Draws the strip around the window, only if the window left the strip drawn last."""
        self.redraw_job = None
        view_x0 = int(self.canvas.canvasx(0))
        view_x1 = view_x0 + self.canvas.winfo_width()
        if not needs_redraw(self.drawn, view_x0, view_x1, self.total_w):
            return
        a, b = draw_range(view_x0, view_x1, self.total_w)
        self.drawn = (a, b)
        self.canvas.delete("all")
        self.images.clear()

        # --- Draw Panorama (only the strip a..b is resized) ---
        self.draw_strip(self.panorama, 0, 0, self.total_w, self.scaled_h, a, b)

        # --- Draw Split Layers (only the cars in the strip) ---
        cars = visible_splits(self.splits, a, b, self.scale)
        for layer, row_y in zip(LAYERS, self.row_ys):
            for split in cars:
                file_path = self.car_path(split, layer)
                if not os.path.exists(file_path):
                    continue
                try:
                    with Image.open(file_path) as img:
                        self.draw_strip(img, int(split['x1'] * self.scale), row_y,
                                        int(img.width * self.scale), int(img.height * self.scale), a, b)
                except Exception:
                    continue

        # --- Draw Car Info Text Layer ---
        font_color = "white"
        for split in cars:
            x1 = int(split['x1'] * self.scale)
            width = int(split['width_px'] * self.scale)
            center_x = x1 + width // 2
            fname = os.path.basename(split['filename'])
            info = self.carinfo.get(fname, {})
            car_type = info.get("Car_Type", "")
            car_id = info.get("ID", "")
            if not car_type and not car_id:
                continue

            text_lines = []
            if car_type:
                text_lines.append(car_type)
            if car_id:
                text_lines.append(car_id)
            for i, line in enumerate(text_lines):
                self.canvas.create_text(
                    center_x, self.text_y + i * 18,
                    text=line,
                    fill=font_color,
                    font=("Arial", 12),
                    anchor="n"
                )

    def draw_strip(self, img, item_x, y, item_w, item_h, a, b):
        """Resizes only the part of img (drawn at item_x, item_w x item_h) that lies in a..b, and draws it."""
        clip = clip_to_range(item_x, item_w, a, b)
        if clip is None or item_w < 1 or item_h < 1:
            return
        x0, x1 = clip
        box = ((x0 - item_x) / self.scale, 0, min(img.width, (x1 - item_x) / self.scale), img.height)
        part = img.resize((x1 - x0, item_h), Image.LANCZOS, box=box)
        part_tk = ImageTk.PhotoImage(part)
        self.images.append(part_tk)
        self.canvas.create_image(x0, y, anchor="nw", image=part_tk)

    def on_zoom(self, event):
        if event.delta > 0 or event.num == 4:
            new_scale = self.scale * 1.1
        else:
            new_scale = self.scale / 1.1
        new_scale = clamp_scale(new_scale, self.min_scale, self.max_scale)
        if abs(new_scale - self.scale) > 1e-3:
            self.set_scale(new_scale)


def main():
    try:
        app = PanoramaViewer()
    except tk.TclError as err:  # no display (a server, ssh, cron): the viewer is only for looking
        print(f"Viewer not shown: {err}")
        return 0
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
