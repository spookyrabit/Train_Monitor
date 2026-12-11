"""Folder locations for the pipeline. Built from this file's folder, never from the current directory.

The Videos folder is git-ignored and may live elsewhere: set TRAIN_VIDEOS_DIR to override it.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = Path(os.environ.get("TRAIN_VIDEOS_DIR", ROOT / "Videos"))
DATABASE_DIR = ROOT / "Database"
TEMP_DIR = ROOT / "TEMP"
VIDEO_FILE = ROOT / "train.mp4"
