"""Shared helpers for train.py / evaluate.py (runs on your Mac, needs numpy).

The KNN here mirrors classify.py on the hub exactly:
z-score normalization, squared Euclidean distance, majority vote,
ties broken by the label of the closest neighbor.
"""
import os
import runpy

import numpy as np

LABELS = ["LEVEL", "UPHILL", "DOWNHILL", "SLIP", "BLOCKED"]
FEATURE_NAMES = ["pitch_mean", "ax_mean", "amag_std", "gyro_std",
                 "speed_ratio", "load_mean", "load_std"]

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def read_lines(paths, prefix):
    """Yield (filename, comma-split fields) for every line starting with prefix."""
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                i = line.find(prefix + ",")       # tolerate junk before the tag
                if i < 0:
                    continue
                yield os.path.basename(p), line[i:].split(",")


def load_features(paths):
    """Parse DATA lines -> X (n x 7), y (n,), groups (n,) where group = file#trial."""
    X, y, g = [], [], []
    for fname, parts in read_lines(paths, "DATA"):
        try:
            feats = [float(v) for v in parts[3:3 + len(FEATURE_NAMES)]]
            label = LABELS.index(parts[2])
        except (ValueError, IndexError):
            continue
        if len(feats) != len(FEATURE_NAMES):
            continue
        X.append(feats)
        y.append(label)
        g.append("{}#{}".format(fname, parts[1]))
    return np.array(X, dtype=float), np.array(y, dtype=int), np.array(g)


def zfit(X):
    m = X.mean(axis=0)
    s = X.std(axis=0)
    s[s < 1e-9] = 1.0
    return m, s


def knn_predict(Xtr, ytr, Xte, k):
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=-1)
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    preds = np.empty(len(Xte), dtype=int)
    for i, row in enumerate(order):
        labs = ytr[row]
        counts = np.bincount(labs, minlength=len(LABELS))
        best = counts.max()
        for lab in labs:                # nearest-first tie break
            if counts[lab] == best:
                preds[i] = lab
                break
    return preds


def confusion(y_true, y_pred):
    n = len(LABELS)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def print_report(y_true, y_pred, title):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion(y_true, y_pred)
    acc = (y_true == y_pred).mean() * 100 if len(y_true) else 0.0
    print("\n=== {} ===".format(title))
    print("Overall accuracy: {}/{} = {:.1f}%".format((y_true == y_pred).sum(), len(y_true), acc))
    w = 9
    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(" " * w + "".join("{:>{w}}".format(l[:8], w=w) for l in LABELS) + "   recall")
    for i, l in enumerate(LABELS):
        row_total = cm[i].sum()
        rec = "{:6.1f}%".format(100 * cm[i, i] / row_total) if row_total else "   n/a"
        print("{:<{w}}".format(l, w=w) + "".join("{:>{w}}".format(v, w=w) for v in cm[i]) + "  " + rec)
    # most confused pairs
    pairs = [(cm[i, j], LABELS[i], LABELS[j]) for i in range(len(LABELS))
             for j in range(len(LABELS)) if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    if pairs:
        print("\nMost confused (true -> predicted):")
        for c, a, b in pairs[:3]:
            print("  {} -> {}: {}".format(a, b, c))
    return cm, acc


def save_confusion_png(cm, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed -- skipping {})".format(path))
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=35, ha="right")
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved", path)


def load_model(path):
    m = runpy.run_path(path)
    return {k: m[k] for k in ("FEAT_IDX", "K", "MEAN", "STD", "X", "Y")}
