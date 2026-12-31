# Test reference (Train_Monitor)

Run: `python3 Tests/run_all.py` → "X Tests Pass X Fail" + failed names. One test: `python3 Tests/run_all.py <name>`. Exit code 0 = pass.

Runner: `Tests/run_all.py` (runs each `Tests/test_*.py`, one test per file). Shared helpers: `Tests/_helpers.py` (`make_layout`, `add_clip`, `run_prep`, `write_results` (header-only result CSVs) for the Prep tests; `viewer_skip_reason`, `make_viewer_files`, `load_viewer` for the Show_Pictures tests: synthetic train in a temp TEMP folder; the Tk ones need a display and Pillow's ImageTk, so run them as `xvfb-run -a <venv python> Tests/<test>`; else they print SKIPPED).

| Test | What it checks |
|---|---|
| test_prep_one_video_per_run.py | Two runs of Choose/Clear/Save pick two clips in turn; train.mp4 removed after save |
| test_prep_abort_retries_same_video.py | A run stopped after Clear_Folder picks the same clip again (no Database folder yet) |
| test_prep_name_with_spaces.py | A clip whose name ends in a space gets a Database folder with that exact name; Choose_Video then exits 3 (no copy again) |
| test_main_stops_on_failure.py | Main_Script stops at a failed step: later steps don't run, exit non-zero |
| test_main_stops_when_nothing_to_do.py | Choose_Video exit 3 (nothing to do): Main_Script exits 0, later steps don't run |
| test_prep_paths.py | `paths.py` constants and Choose_Video, Clear_Folder, Save_Train_Info run from another cwd on a temp layout |
| test_save_requires_results.py | Save_Train_Info with a missing or 0-byte result CSV: exit non-zero, no Database folder, train.mp4 kept, next Choose_Video picks the same clip; header-only CSVs still save |
| test_steps_fail_non_zero.py | Label.main and Read_IDs.main (fake torch/CLIP/OCR): 1 for no pictures folder, every picture failed, no labels CSV; 0 and a header-only CSV for no pictures (skipped without cv2/Pillow/tqdm) |
| test_panorama_buffer.py | `PanoramaBuffer` (Video_to_Panorama/panorama_io.py): strips in order, growth past the reported frame count, wrong-size strip refused |
| test_panorama_strip_widths.py | `StripWidths` (Video_to_Panorama/panorama_io.py): strips add up to the distance travelled (fraction carried), either direction, none below `MIN_STEP_PX`, cap loses no distance |
| test_panorama_buffer_any_width.py | `PanoramaBuffer(any_width=True)`: strips of changing width in order, growth, wrong height refused, fixed-width default unchanged |
| test_panorama_strip_follows_speed.py | `Rectangle_Tracking_Panorama.main` on a synthetic train (fast, stopped, slow; left and right): width = distance, strips follow the speed, cars keep their width, a window sits on each car's left side (the panorama is not mirrored); after the train drives out, 40 empty frames add no strip (skipped without cv2/tqdm) |
| test_panorama_save.py | `save_image` raises when the write fails or raises; `PANORAMA_FILE` is a PNG used by Split_Panorama, Show_Pictures, Rectangle_Tracking_Panorama |
| test_panorama_wider_than_jpeg.py | A panorama over 65,500 px wide saves as PNG and reads back; JPEG is refused (skipped without cv2) |
| test_reading_order.py | `reading_order` (panorama_io.py): flips the panorama only for a train that moved right |
| test_align_angle_rules.py | Prep/align_angle.py: normalise to (-45, 45], clamp, even frame sampling, rail vs body choice, skip for tiny tilt |
| test_align_body_angle_opencv.py | `cv2.minAreaRect` on drawn rectangles + `normalize_angle` gives the true tilt (skipped without cv2) |
| test_align_video_synthetic.py | Prep/Align_Video.py on tiny synthetic videos: level = file untouched, tilted = right sign, rotated with every frame kept, repeatable; a writer that does not open or keeps half the frames = exit non-zero, train.mp4 unchanged, no .aligned.mp4 left; an error mid-write leaves no .aligned.mp4 either (skipped without cv2) |
| test_id_rules.py | Car_Proccessing/id_rules.py: first_valid, regions read lazily and capped, older strategies unchanged, real Diesel / Boxcar rules |
| test_id_rules_settings.py | Settings/car_ID_rules.json vs the region files: no rule asks for more regions than exist, second-location types use them |
| test_label_engine_rules.py | Car_Proccessing/label_rules.py (no torch): a failed image (Unknown, height 0) is never made Diesel Engine and is left out of the median; a short real car at an end still becomes Diesel; all-failed rows unchanged |
| test_read_ids_second_region.py | Read_IDs.process_car with real Settings + fake OCR: Diesel falls back to the second region, stops after the first good read (skipped without cv2) |
| test_read_ids_any_cwd.py | Read_IDs.main run from another folder with fake OCR: uses the repo Settings, writes nothing into the current folder; a missing labels CSV stops it with no placeholder written (skipped without cv2) |
| test_read_ids_settings_errors.py | Read_IDs.load_settings on a temp Settings copy: broken JSON, a non-object or a missing file raises SettingsError naming the file; the file is not rewritten (skipped without cv2) |
| test_main_view_option.py | `Main_Script.main(["--view"])` runs Tools/Show_Pictures.py right before the save; a normal run never does |
| test_id_region_box_normalize.py | Tools/ID_Region_Maker.normalize_box: reversed drags give the same box, corners clamped to 0..1; average_boxes |
| test_id_region_label_filter.py | ID_Region_Maker.filter_rows (exact label, all rows without one); `main(--label)` with no match exits 1 |
| test_id_region_merge.py | ID_Region_Maker.merge_regions on a temp copy of Settings/car_ID_regions.json: new box in, other types kept, backup of the old file |
| test_view_window_math.py | Tools/view_window.py: zoom caps, strip around the window, redraw only when it leaves the strip, clipping, text_y without cars |
| test_show_pictures_no_display.py | Tools/Show_Pictures.py with no DISPLAY prints a message and exits 0 (skipped without ImageTk) |
| test_show_pictures_no_cars.py | Viewer with a header-only split_metadata.csv draws and zooms (was UnboundLocalError); needs a display |
| test_show_pictures_memory.py | Viewer on a synthetic 30,000 px panorama at max zoom: drawn strip no wider than the window plus margin, peak RSS under 1 GB (child process, 3 GB address limit); needs a display |
| test_split_panorama_cars.py | Split_Panorama on a synthetic panorama of 6 cars with dark gaps: 6 segments, splits within a few px of the gaps, one car picture each, outputs in a temp TEMP (skipped without cv2/scipy) |
| test_crop_car_height.py | Crop_To_Car_Height: `detect_top_bottom` finds a drawn roof and rail, also a white car under blue sky whose roof edge is stronger than the rail; `crop_all` detects once per picture, a picture with no room for a car below the top keeps its full height as a fallback, debug pictures written (skipped without cv2/tqdm) |
| test_split_crop_run_from_anywhere.py | Split and crop on a temp repo copy, through `Main_Script.run_script` and as scripts from another cwd: outputs in the copy's TEMP, nothing in the cwd (skipped without cv2/scipy/tqdm/matplotlib) |
| test_split_short_panorama.py | Split_Panorama on 60 and 120 px wide panoramas (narrower than the smoothing window): clear message, non-zero exit, no traceback, no csv; `edge_profile` shrinks the window to fit (skipped without cv2/scipy) |
