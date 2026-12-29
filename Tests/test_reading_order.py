"""A right-moving train's panorama comes out mirrored; reading_order must flip it, and only then."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Video_to_Panorama"))
from panorama_io import reading_order  # noqa: E402

image = np.arange(6).reshape(1, 6, 1)
assert reading_order(image, 100.0)[0, :, 0].tolist() == [5, 4, 3, 2, 1, 0]
assert reading_order(image, -100.0)[0, :, 0].tolist() == [0, 1, 2, 3, 4, 5]
