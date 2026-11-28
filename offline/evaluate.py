#!/usr/bin/env python3
"""Score the classifier on NEW test trials (never used for training).

Usage (from the Robotics_Lab4 folder):
    python3 offline/evaluate.py                 # all data/test_*
    python3 offline/evaluate.py data/test_day2.txt

Reads two kinds of lines from the test logs:
  TEST,trial,TRUE,PRED  -> predictions the HUB made live (classify.py test mode)
  DATA,trial,TRUE,f...  -> features; re-classified here with the current model.py
                           (also works on logs recorded with collect.py)
Prints accuracy, per-class recall, confusion matrix, most-confused pairs,
and per-trial majority-vote accuracy. Saves confusion PNGs in offline/.
"""
import glob
import os
import sys

import numpy as np

from knn_lib import (LABELS, ROOT, HERE, read_lines, load_features, load_model,
                     knn_predict, print_report, save_confusion_png)


def trial_majority(y, p, g):
    yt, pt = [], []
    for grp in np.unique(g):
        sel = g == grp
        yt.append(np.bincount(y[sel]).argmax())
        pt.append(np.bincount(p[sel], minlength=len(LABELS)).argmax())
    return np.array(yt), np.array(pt)


def main():
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT, "data", "test_*")))
    if not paths:
        raise SystemExit("No test files (expected data/test_*)")
    print("Test files:", ", ".join(os.path.basename(p) for p in paths))

    # 1) live hub predictions
    yt, yp = [], []
    for _, parts in read_lines(paths, "TEST"):
        try:
            yt.append(LABELS.index(parts[2]))
            yp.append(LABELS.index(parts[3]))
        except (ValueError, IndexError):
            pass
    if yt:
        cm, acc = print_report(yt, yp, "Hub predictions (TEST lines)")
        save_confusion_png(cm, "Hub test confusion ({:.1f}%)".format(acc),
                           os.path.join(HERE, "test_confusion_hub.png"))

    # 2) offline re-classification of the test features with current model.py
    X, y, g = load_features(paths)
    if len(X):
        mdl = load_model(os.path.join(ROOT, "model.py"))
        if not mdl["X"]:
            raise SystemExit("model.py is empty -- run offline/train.py first")
        Xs = X[:, mdl["FEAT_IDX"]]
        Z = (Xs - np.array(mdl["MEAN"])) / np.array(mdl["STD"])
        p = knn_predict(np.array(mdl["X"]), np.array(mdl["Y"]), Z, mdl["K"])
        cm, acc = print_report(y, p, "model.py on test features, per window (K={})".format(mdl["K"]))
        save_confusion_png(cm, "Test confusion per window ({:.1f}%)".format(acc),
                           os.path.join(HERE, "test_confusion.png"))
        ty, tp = trial_majority(y, p, g)
        print_report(ty, tp, "Per-trial majority vote ({} trials)".format(len(ty)))

    if not yt and not len(X):
        print("No TEST or DATA lines found.")


if __name__ == "__main__":
    main()
