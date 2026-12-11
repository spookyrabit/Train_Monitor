# Test reference (Train_Monitor)

Run: `python3 Tests/run_all.py` → "X Tests Pass X Fail" + failed names. One test: `python3 Tests/run_all.py <name>`. Exit code 0 = pass.

Runner: `Tests/run_all.py` (runs each `Tests/test_*.py`, one test per file). Shared helpers: `Tests/_helpers.py` (`make_layout`, `add_clip`, `run_prep` for the Prep tests).

| Test | What it checks |
|---|---|
| test_prep_one_video_per_run.py | Two runs of Choose/Clear/Save pick two clips in turn; train.mp4 removed after save |
| test_prep_abort_retries_same_video.py | A run stopped after Clear_Folder picks the same clip again (no Database folder yet) |
| test_main_stops_on_failure.py | Main_Script stops at a failed step: later steps don't run, exit non-zero |
| test_main_stops_when_nothing_to_do.py | Choose_Video exit 3 (nothing to do): Main_Script exits 0, later steps don't run |
| test_prep_paths.py | `paths.py` constants and Choose_Video, Clear_Folder, Save_Train_Info run from another cwd on a temp layout |
| test_panorama_buffer.py | `PanoramaBuffer` (Video_to_Panorama/panorama_io.py): strips in order, growth past the reported frame count, wrong-size strip refused |
| test_panorama_save.py | `save_image` raises when the write fails or raises; `PANORAMA_FILE` is a PNG used by Split_Panorama, Show_Pictures, Rectangle_Tracking_Panorama |
| test_panorama_wider_than_jpeg.py | A panorama over 65,500 px wide saves as PNG and reads back; JPEG is refused (skipped without cv2) |
| test_align_angle_rules.py | Prep/align_angle.py: normalise to (-45, 45], clamp, even frame sampling, rail vs body choice, skip for tiny tilt |
| test_align_body_angle_opencv.py | `cv2.minAreaRect` on drawn rectangles + `normalize_angle` gives the true tilt (skipped without cv2) |
| test_align_video_synthetic.py | Prep/Align_Video.py on tiny synthetic videos: level = file untouched, tilted = right sign, rotated, repeatable (skipped without cv2) |
| test_id_rules.py | Car_Proccessing/id_rules.py: first_valid, regions read lazily and capped, older strategies unchanged, real Diesel / Boxcar rules |
| test_id_rules_settings.py | Settings/car_ID_rules.json vs the region files: no rule asks for more regions than exist, second-location types use them |
| test_read_ids_second_region.py | Read_IDs.process_car with real Settings + fake OCR: Diesel falls back to the second region, stops after the first good read (skipped without cv2) |
