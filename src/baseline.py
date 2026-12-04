"""
Step 4 (baseline): classical feature engineering + random forest.

This is the "no deep learning" reference the CNNs must beat.

Task A features (per beat)
  2 RR ratios (pre/local, post/local) + 6 morphology stats. Chosen on the
  VALIDATION set over two richer variants (adding absolute RR intervals and the
  decimated raw beat): those overfit the training patients' heart rates and beat
  shapes, and val macro-F1 fell from 0.50 to 0.43. Patient-relative features
  generalize better across patients.
Task B features (per 10 s window)
  R-peaks from NeuroKit2 (after automatic polarity correction), then heart-rate
  variability / irregularity features (AF), prematurity features (ectopy), and
  beat-to-template correlation (abnormal morphology -> PVC).

Evaluation grid (results saved to results/baseline.json)
  Task A: MIT-BIH train -> MIT-BIH val / test (DS2)
  Task B: {MIT-BIH, PTB-XL} train -> {MIT-BIH, PTB-XL} val / test

Run:  python -m src.baseline
"""
from __future__ import annotations

import json
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier

from .labels import TASK_A_CLASSES, TASK_B_CLASSES
from .metrics import evaluate, fmt
from .preprocess import BEAT_PRE, FS, OUT, ROOT, WIN

RESULTS = ROOT / "results"
SEED = 0


# --------------------------------------------------------------------------
# Data access shared with the deep models (keep the split logic in one place)
# --------------------------------------------------------------------------
def load_splits():
    return json.loads((OUT / "splits.json").read_text())


def task_a_split(beats, splits, part):
    return np.isin(beats["record"], splits["mitbih"][part])


def task_b_split(dataset, d, splits, part, eval_only_nonoverlap=True):
    if dataset == "mitbih":
        m = np.isin(d["record"], splits["mitbih"][part])
        if part != "train" and eval_only_nonoverlap:
            m &= d["start"] % WIN == 0
        return m
    return np.isin(d["fold"], splits["ptbxl"][part])


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def beat_features(X, rr):
    seg = X[:, BEAT_PRE - int(0.2 * FS):BEAT_PRE + int(0.4 * FS)]  # QRS-centred
    qrs = X[:, BEAT_PRE - int(0.06 * FS):BEAT_PRE + int(0.06 * FS)]
    morph = np.stack([qrs.max(1), qrs.min(1), qrs.max(1) - qrs.min(1),
                      np.abs(np.diff(qrs, axis=1)).sum(1),           # QRS "length"
                      skew(seg, axis=1), kurtosis(seg, axis=1)], 1)
    ratios = rr[:, 3:5]                                              # pre/local, post/local
    return np.concatenate([ratios, morph], 1).astype(np.float32)


WINDOW_FEATURES = ("n_beats", "rr_mean", "rr_std", "rr_cv", "rmssd_norm", "pnn50",
                   "rr_min_ratio", "rr_max_ratio", "max_succ_diff_norm", "n_premature",
                   "irregularity", "corr_mean", "corr_min", "n_low_corr", "amp_ratio_max",
                   "inverted")


def window_features(x):
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            x2, inv = nk.ecg_invert(x, sampling_rate=FS)
            _, info = nk.ecg_peaks(x2, sampling_rate=FS)
            r = np.asarray(info["ECG_R_Peaks"], int)
        except Exception:
            x2, inv, r = x, False, np.array([], int)
    if len(r) < 4:
        return np.full(len(WINDOW_FEATURES), np.nan, np.float32)
    rr = np.diff(r) / FS
    d = np.diff(rr)
    med = np.median(rr)
    # beat templates around each R-peak
    pre, post = int(0.2 * FS), int(0.4 * FS)
    beats = np.stack([x2[i - pre:i + post] for i in r if i - pre >= 0 and i + post <= len(x2)]) \
        if any(i - pre >= 0 and i + post <= len(x2) for i in r) else None
    if beats is not None and len(beats) >= 2:
        tmpl = np.median(beats, 0)
        corr = np.array([np.corrcoef(b, tmpl)[0, 1] for b in beats])
        amp = np.ptp(beats, 1) / (np.ptp(tmpl) + 1e-6)
    else:
        corr, amp = np.array([1.0]), np.array([1.0])
    return np.array([
        len(r), rr.mean(), rr.std(), rr.std() / rr.mean(),
        np.sqrt(np.mean(d ** 2)) / rr.mean(), np.mean(np.abs(d) > 0.05),
        rr.min() / med, rr.max() / med, np.abs(d).max() / rr.mean(),
        np.sum(rr < 0.85 * med), np.mean(np.abs(d)) / rr.mean(),
        np.nanmean(corr), np.nanmin(corr), np.sum(corr < 0.8), amp.max(), float(inv),
    ], np.float32)


def window_feature_matrix(X, workers=8):
    with Pool(workers) as p:
        F = np.stack(p.map(window_features, list(X), chunksize=128))
    return np.nan_to_num(F, nan=0.0)


def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)


# --------------------------------------------------------------------------
def main():
    RESULTS.mkdir(exist_ok=True)
    splits = load_splits()
    results = {"task_a": {}, "task_b": {}}

    # ---- Task A -----------------------------------------------------------
    b = dict(np.load(OUT / "mitbih_beats.npz"))
    F = beat_features(b["X"], b["rr"])
    tr = task_a_split(b, splits, "train")
    clf = rf().fit(F[tr], b["y"][tr])
    print("Task A (MIT-BIH beats, AAMI N/S/V/F)")
    for part in ("val", "test"):
        m = task_a_split(b, splits, part)
        res = evaluate(b["y"][m], clf.predict(F[m]), TASK_A_CLASSES, clf.predict_proba(F[m]))
        results["task_a"][f"mitbih->{part}"] = res
        print(f"  mitbih -> mitbih {part:4s}: {fmt(res, TASK_A_CLASSES)}")

    # ---- Task B -----------------------------------------------------------
    data = {name: dict(np.load(OUT / f"{name}_windows.npz")) for name in ("mitbih", "ptbxl")}
    feats = {name: window_feature_matrix(d["X"]) for name, d in data.items()}
    print("\nTask B (10 s windows, SINUS/AF/VE/SVE)")
    for src in data:
        tr = task_b_split(src, data[src], splits, "train")
        clf = rf().fit(feats[src][tr], data[src]["y"][tr])
        for dst in data:
            for part in ("val", "test"):
                m = task_b_split(dst, data[dst], splits, part)
                res = evaluate(data[dst]["y"][m], clf.predict(feats[dst][m]), TASK_B_CLASSES,
                               clf.predict_proba(feats[dst][m]))
                results["task_b"][f"{src}->{dst}/{part}"] = res
                print(f"  {src:6s} -> {dst:6s} {part:4s}: {fmt(res, TASK_B_CLASSES)}")

    (RESULTS / "baseline.json").write_text(json.dumps(results, indent=2))
    print("\nsaved", RESULTS / "baseline.json")


if __name__ == "__main__":
    main()
