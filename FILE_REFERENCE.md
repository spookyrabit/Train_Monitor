# File reference (Train_Monitor)

Python pipeline: train video → panorama → cars → car type labels → car IDs. Entry point `Main_Script.py` runs the scripts below in order (`python <path>` via subprocess), from the repo root. Work files go in `TEMP/` (git-ignored). No network ports. Tests → TEST_REFERENCE.md.

## Find by feature
- Pipeline order / entry point → Main_Script.py
- Pick and copy the input video → Prep/Choose_Video.py
- Clear and set up `TEMP/` → Prep/Clear_Folder.py
- Video alignment (rail/body angle) → Prep/Align_Video.py, Prep/align_angle.py
- Video → panorama (used by pipeline) → Video_to_Panorama/Rectangle_Tracking_Panorama.py, Video_to_Panorama/panorama_io.py, paths.py (`PANORAMA_FILE`)
- Other panorama methods (not in pipeline) → Video_to_Panorama/Dot_Tracking_Panorama.py, Static_Strip_Panorama.py, Old_Rectangle_Tracking.py
- Split panorama into cars → Image_Prep/Split_Panorama.py
- Crop cars to height → Image_Prep/Crop_To_Car_Height.py
- Car type / engine labels (CLIP) → Car_Proccessing/Label.py
- Car ID reading (EasyOCR) → Car_Proccessing/Read_IDs.py, Car_Proccessing/id_rules.py, Settings/car_ID_regions*.json, Settings/car_ID_rules.json
- Add a car type's ID region → Tools/ID_Region_Maker.py, Tools/README.md
- View pictures / results (Tk; opt-in `Main_Script.py --view`) → Tools/Show_Pictures.py, Tools/view_window.py
- Save results of a finished video → Prep/Save_Train_Info.py

## Root
| File | What it does |
|---|---|
| Main_Script.py | Entry point; runs `RANGE_SCRIPTS` (list at top) in order; stops at the first failed step (exit 3 from Choose_Video = nothing to do, stops quietly); `--view` adds Tools/Show_Pictures.py before the save (`steps`) |
| paths.py | Folder paths (`ROOT`, `VIDEOS_DIR`, `DATABASE_DIR`, `TEMP_DIR`, `VIDEO_FILE`) and `PANORAMA_FILE` (PNG), from the file's own folder; `TRAIN_VIDEOS_DIR` overrides Videos |
| requirements.txt | Python packages (torch, easyocr, CLIP from git, opencv pinned); tkinter for the viewer is a system package, see Tools/README.md |

## Prep/
| File | What it does |
|---|---|
| Choose_Video.py | `find_and_copy_missing_video()`: copies in a not-yet-processed video; exit 3 if there is none |
| Clear_Folder.py | Deletes a stale `train.mp4`, empties/recreates `TEMP/`, renames the new video to `train.mp4`, writes `TEMP/Video_Name.txt` |
| Align_Video.py | `estimate_angle`, `main()`: rail angle (else body angle) to align the video; skips the rewrite for a tiny tilt; `rotate_video` replaces train.mp4 only when the writer opened, every frame was written and the new file reads back (`check_aligned`), else exit 1 with train.mp4 untouched |
| align_angle.py | Angle rules without OpenCV: `normalize_angle`, `clamp_angle`, `sample_frame_indexes`, `choose_angle`, `needs_rotation` |
| Save_Train_Info.py | Reads `TEMP/Video_Name.txt`, moves results to `Database/<video>/` (the done marker), deletes `train.mp4`; a missing or header-less result CSV (`result_problem`) = exit 1, no folder, train.mp4 kept |

## Video_to_Panorama/
| File | What it does |
|---|---|
| Rectangle_Tracking_Panorama.py | Active panorama builder: `slit_speed` (train speed = median optical flow of the moving pixels in a band around the slit; None = no train at the slit), `find_rectangles`, `match_rects` (preview only), `main`; each frame's strip is `abs(ema_dx)` px wide (none below `MIN_STEP_PX`), mirrored if the train moves right (`reading_order` flips the whole panorama back); `NO_MATCH_HOLD_FRAMES` frames with no motion at the slit set the speed to 0 (no tail after the train leaves); saves `PANORAMA_FILE`, writes `TEMP/panorama_meta.csv` (`strip_w`, `ema_dx`) |
| panorama_io.py | `PanoramaBuffer` (strips into one array; `any_width` = strips of any width), `StripWidths` (speed → whole-pixel strip widths, carries the fraction; `MIN_STEP_PX`), `reading_order` (flips the panorama of a train that moved right), `save_image` (raises if the write fails); used by the builders |
| Dot_Tracking_Panorama.py | Alternative: feature-point tracking (`main`) |
| Static_Strip_Panorama.py | Alternative: static strip stitching |
| Old_Rectangle_Tracking.py | Older rectangle tracking, kept for reference |

## Image_Prep/
| File | What it does |
|---|---|
| Split_Panorama.py | Finds gaps between cars (scipy peaks), splits the panorama, writes `split_metadata.csv`; steps `edge_profile`, `edge_threshold`, `find_train_range`, `find_split_peaks`, `find_boundaries`, `save_cars`; `main(input_path, temp_dir)` (defaults from paths.py); a panorama under `MIN_PANORAMA_WIDTH` stops with a message (exit 1); `savgol_window` shrinks the smoothing window to fit |
| Crop_To_Car_Height.py | `detect_top_bottom` (top = first row whose colour differs from the sky; rail = strongest edge from the padded top plus `MIN_CAR_SHARE` of the height down; no rail = fallback), `crop_box` (fallback = full picture): crops each car picture to its height; `crop_all(in_dir, out_dir)` detects once per picture and writes `debug_visual/`; `main()` uses `TEMP_DIR` |

## Car_Proccessing/ (spelled this way in the repo)
| File | What it does |
|---|---|
| Label.py | CLIP labels: `classify_image_with_height`, engines from label_rules.py; `main()` reads `TEMP_DIR/train_cars_cropped`, writes `TEMP/train_car_labels.csv`; exit 1 when the folder can't be listed, every picture failed or the CSV can't be written (no pictures = header-only CSV, exit 0) |
| Read_IDs.py | EasyOCR IDs in the `Settings/` regions (`init_easyocr`, `process_car`, `main`); paths from paths.py (`ROOT/Settings`, `TEMP_DIR`); `load_settings` raises `SettingsError` on a missing or broken Settings file (the script stops, nothing is written); `main()` writes `TEMP/Train_car_IDs.csv`; exit 1 on no labels CSV, no pictures folder, every car failed or a failed write (no pictures = header-only CSV, exit 0) |
| id_rules.py | ID rules without OCR: `read_regions` (reads only the regions a rule needs), `apply_car_rules`, strategies all / first / first_valid |
| label_rules.py | Label rules without torch/CLIP: `infer_engines_bidirectional` (short cars at both ends -> Diesel Engine; failed rows, height 0, are skipped in the median and the walk), `is_failed` |

## Settings/
| File | What it does |
|---|---|
| car_ID_regions.json | ID text regions per car type (main camera) |
| car_ID_regions_second_location.json | Same, for the second camera location |
| car_ID_rules.json | Per car type: `regions_to_use`, `join_mode`, `combine_strategy` (all / first / first_valid); Diesel = 2 regions, first_valid |

## Tools/
| File | What it does |
|---|---|
| ID_Region_Maker.py | OpenCV tool to draw ID regions (paths from paths.py, any cwd); writes `Settings/New_car_region.json`; `--label TYPE` shows one type, `--merge` writes the averaged boxes into `Settings/car_ID_regions.json` (backup first); `normalize_box`, `filter_rows`, `average_boxes`, `merge_regions` (no cv2 needed to import) |
| Show_Pictures.py | Tk `PanoramaViewer`: resizes only the strip on screen, redraws on scroll/zoom; opt-in step (`--view`); no display = message, exit 0 |
| view_window.py | Viewer math without Tk: `scale_limits`, `draw_range`, `needs_redraw`, `clip_to_range`, `visible_splits`, `layout` |
| README.md | Setup (python3-tk, CPU torch) and the steps to add a car type with ID_Region_Maker |

Ignored (not listed): `TEMP/`, `Database`, `*.mp4`, `*.csv`, `*.xlsx`.
