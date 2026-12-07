# Test report (starter testbed, before release to the group)

- Date: 1 December 2026
- Machine: Linux x86_64, 2 CPU cores, 7 GB RAM, no GPU (cloud workspace)
- Python 3.13.18. numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, PyYAML 6.0.4, matplotlib 3.11.2, torch 2.15.0, pytest 9.2.0
- Clean run: repository zipped, unzipped into an empty folder, fresh virtual environment, `pip install -r requirements.txt` (34 s with a warm package cache), then `bash run_demo.sh`
- Demo runtime: 4 min 03 s wall clock. 35 tests passed
- Two full demo runs gave identical tables (fixed seeds)

## Steps NOT TESTED HERE, and why

| Step | Reason |
|---|---|
| `01_get_data.py --code --lexicon --wlasl` | GitHub and Zenodo downloads are blocked from the test machine. The md5 for the lexicon comes from the Zenodo page |
| `04b_rebuild_wlasl.py` (real mode), `04c_select_on_validation.py` | Need the cloned SPOTER code and the WLASL100 poses. Class and function names marked CHECK |
| `model.py` backend `spoter_official` | Needs the cloned spoter-pose code |
| ASL Citizen download and MediaPipe extraction | Licence must be accepted by the group; large download |
| `08_device/device_app/capture.py` and the systemd service | Need the Raspberry Pi 5, Camera Module 3, picamera2 and mediapipe |
| Colab notebook Parts A to C | Colab not reachable from the test machine. Part A runs the same commands as `run_demo.sh`, which passed. The notebook file passes nbformat validation |

## What the group sets before the first real run

The CHECK lines in `03_configs/config.yaml` (commits, WLASL file names, K, signers, adapt steps, margin anchor,
trust threshold, cedi prices), the copyright holders in LICENSE, and the site and dates in the datasheet.
