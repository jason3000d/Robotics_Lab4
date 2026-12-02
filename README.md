# Lab 4 – Learning-Based Terrain Classification (KNN)
# AI usage disclosure: We use AI tools to get implementation recommandation

Classes: **L**evel, **U**phill, **D**ownhill, **S**lip (on a block), **B**locked.

## Files
| File | Runs on | Purpose |
|---|---|---|
| `robot.py` | hub | Shared hardware, constants, sampling, feature extraction, button UI |
| `calibrate.py` | hub | Live raw IMU + motor readout (CENTER toggles motors) |
| `collect.py` | hub | Record labeled training/test windows → `DATA,...` lines |
| `classify.py` | hub | KNN on the robot. `MODE="live"` = demo, `MODE="test"` = scored new trials |
| `model.py` | hub | **Generated** by `offline/train.py` (normalization + training vectors + K) |
| `offline/train.py` | Mac | Leave-one-trial-out CV, K sweep, feature ablation, writes `model.py` |
| `offline/evaluate.py` | Mac | Accuracy + confusion matrix on new test trials |
| `offline/knn_lib.py` | Mac | Shared helpers (same KNN as the hub) |

Hub buttons: **LEFT/RIGHT** choose label, **CENTER** start/stop, **BLUETOOTH** stops the program.

## Workflow
```bash
pip install numpy matplotlib pybricksdev     # once, on the Mac

# 1. Check sensors (all 5 conditions); fix FWD_AXIS in robot.py if needed
pybricksdev run ble calibrate.py

# 2. Training data: ~10 trials per label (more is fine, multiple sessions OK)
pybricksdev run ble collect.py | tee data/train_session1.txt

# 3. Train -> writes model.py
python3 offline/train.py
python3 offline/train.py --drop gyro_std      # optional: try feature subsets

# 4. New test trials (different day/setup), scored live on the hub
#    set MODE = "test" in classify.py
pybricksdev run ble classify.py | tee data/test_session1.txt
python3 offline/evaluate.py

# 5. Demo: set MODE = "live" in classify.py
pybricksdev run ble classify.py
```
Pybricks Code (web) works too: open all .py files in the app, run `collect.py`,
and copy the console output into `data/train_*.txt`.

## Rules that keep accuracy honest
- Keep `CMD_SPEED`, `WINDOW`, `SETTLE_MS` identical for training, testing and the demo.
  If you change any of them, re-collect the data.
- Re-run `train.py` and re-upload `model.py` after every new batch of training data.
- Never put `test_*` files in the training set. `train.py` reads only `data/train_*`.
- Collect at a few battery levels and starting positions.

## Report outputs
- `train.py`: per-class feature means, K sweep table, CV confusion, ablation → feature selection & K choice
- `evaluate.py`: test accuracy, per-class recall, confusion matrix PNG, most-confused pairs
