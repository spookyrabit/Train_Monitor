# File reference (Train_Monitor)

Python pipeline that turns a train video into a panorama, splits it into cars, labels each car and reads its ID. Runs from the repo root (paths are relative to it). Work files go in `TEMP/` (git-ignored).

## Find by feature
- Pipeline order / entry point -> Main_Script.py (runs the scripts below in sequence via subprocess)
- Pick and prepare the input video -> Prep/Choose_Video.py, Prep/Clear_Folder.py
- Video alignment (rail/body angle) -> Prep/Align_Video.py
- Video to panorama (the one Main_Script uses) -> Video_to_Panorama/Rectangle_Tracking_Panorama.py
- Alternative panorama methods (not in the pipeline) -> Video_to_Panorama/Dot_Tracking_Panorama.py, Static_Strip_Panorama.py, Old_Rectangle_Tracking.py
- Split panorama into cars -> Image_Prep/Split_Panorama.py
- Crop cars to height -> Image_Prep/Crop_To_Car_Height.py
- Car type / engine labelling (CLIP) -> Car_Proccessing/Label.py
- Car ID reading (EasyOCR) -> Car_Proccessing/Read_IDs.py, Settings/car_ID_regions*.json, Settings/car_ID_rules.json
- Add a new car type's ID region -> Tools/ID_Region_Maker.py, Tools/README.md
- Review pictures in a viewer -> Tools/Show_Pictures.py
- Save results for a finished video -> Prep/Save_Train_Info.py

## Root
| File | What it does |
|---|---|
| Main_Script.py | Entry point; runs each pipeline script in order with subprocess (list at top of file) |
| requirements.txt | Python dependencies |

## Prep/
| File | What it does |
|---|---|
| Choose_Video.py | `find_and_copy_missing_video()`: picks a not-yet-processed video and copies it in |
| Clear_Folder.py | Empties/recreates `TEMP/` and writes `TEMP/Video_Name.txt` |
| Align_Video.py | Detects rectangles and rail angle to align the video (CUDA or CPU edges) |
| Save_Train_Info.py | Reads `TEMP/Video_Name.txt` and saves the run's output at the end |

## Video_to_Panorama/
| File | What it does |
|---|---|
| Rectangle_Tracking_Panorama.py | Active panorama builder: tracks rectangles between frames (`find_rectangles`, `match_rects`, `main`) |
| Dot_Tracking_Panorama.py | Alternative: feature-point tracking panorama |
| Static_Strip_Panorama.py | Alternative: static strip stitching |
| Old_Rectangle_Tracking.py | Older version of rectangle tracking, kept for reference |

## Image_Prep/
| File | What it does |
|---|---|
| Split_Panorama.py | Finds gaps between cars (scipy peaks) and splits the panorama; writes a CSV |
| Crop_To_Car_Height.py | `detect_top_bottom`: crops each car image to the car's height |

## Car_Proccessing/ (folder name is spelled this way)
| File | What it does |
|---|---|
| Label.py | CLIP classification of each car (`classify_image_with_height`, `infer_engines_bidirectional`); writes `TEMP/train_car_labels.csv` |
| Read_IDs.py | EasyOCR reads car IDs in the regions from `Settings/` (`init_easyocr`); writes `TEMP/Train_car_IDs.csv` |

## Settings/
| File | What it does |
|---|---|
| car_ID_regions.json | ID text regions per car type (main camera location) |
| car_ID_regions_second_location.json | Same, for the second camera location |
| car_ID_rules.json | Rules for validating/formatting read IDs |

## Tools/
| File | What it does |
|---|---|
| ID_Region_Maker.py | OpenCV tool to draw ID regions; writes `Settings/New_car_region.json` |
| Show_Pictures.py | Tk `PanoramaViewer` to browse pictures/CSV results |
| README.md | Steps for adding a new car type with ID_Region_Maker |

## Tests/
| File | What it does |
|---|---|
| run_all.py | Runs every `test_*.py` (one test per file); prints "X Tests Pass X Fail" + failed names; `run_all.py NAME` shows one test's output. No tests yet |

Ignored/not listed: `TEMP/`, `Database`, `*.mp4`, `*.csv`, `*.xlsx`.
