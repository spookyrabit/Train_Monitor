Setup (once):
- In a venv: `pip install -r requirements.txt` (run it from the repo root).
- The viewer (Tools/Show_Pictures.py) uses tkinter, which is a system package: `sudo apt install python3-tk`, then check with `python3 -c "import tkinter"`.
- Without CUDA libraries (CPU only, e.g. for tests): install torch and torchvision from the CPU index first, `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, then `pip install -r requirements.txt`; pip keeps the installed ones (a torchvision from the default index does not match a CPU torch).

To use "Tools/ID_Region_Maker.py"

Step 1: Run the Main Script
Step 2: Run "Tools/ID_Region_Maker.py --label <Car type>" to show only that type (no need to delete rows from "TEMP/train_car_labels.csv")
Step 3: run "Tools/ID_Region_Maker.py --label <Car type>"
Step 4: while the Script is running Select the Area in the Image where the Cars ID is then press enter
Step 5: If you are looking at another Image rept "Step 4"
Step 6: Add "--merge" to the command ("Tools/ID_Region_Maker.py --label <Car type> --merge"): the box is written into "Settings/car_ID_regions.json" and the old file is backed up next to it (*.bak)
Step 7: (only without --merge) copy the data from "Settings/New_car_region.json" into "Settings/car_ID_regions.json" by hand
Step 8: (only without --merge) Delete "Settings/New_car_region.json"
Step 9: Run the Main Script
Step 10: Open "TEMP/Train_car_IDs.csv" and Verify the Correct IDs are appering