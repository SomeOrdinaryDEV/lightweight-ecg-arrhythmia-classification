"""
Steps 1-2: turn raw MIT-BIH and PTB-XL records into model-ready arrays.

Pipeline (identical for both datasets):
  1. take one lead by name (MIT-BIH "MLII", PTB-XL "II")
  2. band-pass 0.5-40 Hz (zero-phase Butterworth) at the native rate
  3. resample to 250 Hz
  4. segment + normalize

Outputs in data/processed/:
  mitbih_beats.npz    Task A  X (n, 256) beat windows, rr (n, 5), y, record, sample
  mitbih_windows.npz  Task B  X (n, 2500) 10 s windows, y, record, start
  ptbxl_windows.npz   Task B  X (n, 2500) 10 s records, y, ecg_id, patient_id, fold

Notes
  * Beat positions come from the reference annotations, as in most MIT-BIH
    papers. A deployed system needs a QRS detector instead; say so in the report.
  * MIT-BIH windows are cut with a 5 s stride (50 % overlap). Evaluation must use
    only non-overlapping windows (start % 2500 == 0); see dataset code.
  * Normalization uses only the signal itself, never labels or other patients:
    Task A scales each record by its median/MAD, Task B z-scores each window.

Run:  python -m src.preprocess
"""
from __future__ import annotations

import ast
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt

from .labels import (AAMI_MAP, MITBIH_DS1, MITBIH_DS2, MITBIH_LEAD, PTBXL_LEAD,
                     TASK_A_CLASSES, TASK_B_CLASSES, WINDOW_SECONDS,
                     mitbih_window_label, normalize_mit_rhythm,
                     ptbxl_record_label, task_a_label)

ROOT = Path(__file__).resolve().parents[1]
MITDB = ROOT / "data/raw/mitdb"
PTBXL = ROOT / "data/raw/ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
OUT = ROOT / "data/processed"

FS = 250
BAND_HZ = (0.5, 40.0)
BEAT_PRE, BEAT_POST = 96, 160          # 0.384 s before R, 0.640 s after -> 256 samples
WIN = WINDOW_SECONDS * FS               # 2500
MIT_WIN_STRIDE = WIN // 2               # 5 s
RR_LOCAL_BEATS = 10
RR_FEATURES = ("pre_rr", "post_rr", "local_rr", "pre_ratio", "post_ratio")


# --------------------------------------------------------------------------
# Signal helpers
# --------------------------------------------------------------------------
def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(2, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def resample(x: np.ndarray, fs: float) -> np.ndarray:
    f = Fraction(FS, int(fs))
    return resample_poly(x, f.numerator, f.denominator)


def clean(x: np.ndarray, fs: float) -> np.ndarray:
    return resample(bandpass(x, fs), fs).astype(np.float32)


def zscore(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return ((x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + eps)).astype(np.float32)


def robust_scale(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med)) + 1e-6
    return ((x - med) / mad).astype(np.float32)


# --------------------------------------------------------------------------
# MIT-BIH
# --------------------------------------------------------------------------
def load_mitbih(rec: int):
    path = MITDB / str(rec)
    r = wfdb.read_record(path, channel_names=[MITBIH_LEAD])
    a = wfdb.read_annotations(path, annotator="atr")
    x = clean(r.p_signal[:, 0], r.fs)
    samples = np.round(np.asarray(a.sample) * FS / r.fs).astype(np.int64)
    return x, samples, np.asarray(a.symbol), list(a.aux_note)


def mitbih_beats(rec: int, x, samples, symbols):
    """Task A: one 256-sample window + 5 RR features per labelled beat."""
    x = robust_scale(x)
    is_beat = np.isin(symbols, list(AAMI_MAP))
    bs, bsym = samples[is_beat], symbols[is_beat]
    rr = np.diff(bs) / FS                                    # rr[i] = beat i -> i+1

    X, RR, Y, S = [], [], [], []
    for i in range(1, len(bs) - 1):                          # need pre and post RR
        y = task_a_label(bsym[i])
        lo, hi = bs[i] - BEAT_PRE, bs[i] + BEAT_POST
        if y is None or lo < 0 or hi > len(x):
            continue
        pre, post = rr[i - 1], rr[i]
        local = rr[max(0, i - RR_LOCAL_BEATS):i].mean()     # causal: past beats only
        X.append(x[lo:hi])
        RR.append((pre, post, local, pre / local, post / local))
        Y.append(y)
        S.append(bs[i])
    n = len(Y)
    return dict(X=np.stack(X), rr=np.asarray(RR, np.float32), y=np.asarray(Y, np.int8),
                record=np.full(n, rec, np.int16), sample=np.asarray(S, np.int64))


def mitbih_windows(rec: int, x, samples, symbols, aux):
    """Task B: 10 s windows labelled from rhythm + beat annotations."""
    rh_idx = [i for i, s in enumerate(symbols) if s == "+"]
    rh_s = samples[rh_idx]
    rh_l = np.asarray([normalize_mit_rhythm(aux[i]) for i in rh_idx])
    is_beat = np.isin(symbols, list(AAMI_MAP))
    bs, bsym = samples[is_beat], symbols[is_beat]

    X, Y, ST = [], [], []
    for st in range(0, len(x) - WIN + 1, MIT_WIN_STRIDE):
        k = np.searchsorted(rh_s, st, side="right") - 1      # rhythm in force at st
        if k < 0:
            continue
        k_end = np.searchsorted(rh_s, st + WIN, side="left")
        rhythms = set(rh_l[k:k_end])
        b0, b1 = np.searchsorted(bs, [st, st + WIN])
        y = mitbih_window_label(rhythms, list(bsym[b0:b1]))
        if y is None:
            continue
        X.append(x[st:st + WIN])
        Y.append(y)
        ST.append(st)
    n = len(Y)
    return dict(X=zscore(np.stack(X)), y=np.asarray(Y, np.int8),
                record=np.full(n, rec, np.int16), start=np.asarray(ST, np.int64))


def _mit_one(rec):
    x, samples, symbols, aux = load_mitbih(rec)
    return mitbih_beats(rec, x, samples, symbols), mitbih_windows(rec, x, samples, symbols, aux)


# --------------------------------------------------------------------------
# PTB-XL
# --------------------------------------------------------------------------
def _ptb_one(filename_hr: str) -> np.ndarray:
    r = wfdb.read_record(PTBXL / filename_hr, channel_names=[PTBXL_LEAD])
    x = clean(r.p_signal[:, 0], r.fs)
    assert len(x) == WIN, (filename_hr, len(x))
    return x


def build_ptbxl(workers: int):
    df = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    df["y"] = df.scp_codes.map(lambda s: ptbxl_record_label(ast.literal_eval(s)))
    df = df[df.y.notna()]
    with Pool(workers) as p:
        X = np.stack(p.map(_ptb_one, df.filename_hr, chunksize=64))
    return dict(X=zscore(X), y=df.y.to_numpy(np.int8), ecg_id=df.index.to_numpy(np.int32),
                patient_id=df.patient_id.to_numpy(np.int32), fold=df.strat_fold.to_numpy(np.int8))


# --------------------------------------------------------------------------
def _concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _summary(name, d, classes):
    counts = np.bincount(d["y"], minlength=len(classes))
    print(f"{name:20s} n={len(d['y']):>7d}  X{tuple(d['X'].shape)}  "
          + "  ".join(f"{c}={n}" for c, n in zip(classes, counts)))


def main(workers: int = 8):
    OUT.mkdir(parents=True, exist_ok=True)
    records = sorted(MITBIH_DS1 + MITBIH_DS2)
    with Pool(workers) as p:
        res = p.map(_mit_one, records)
    beats = _concat([b for b, _ in res])
    wins = _concat([w for _, w in res])
    np.savez(OUT / "mitbih_beats.npz", **beats, rr_features=np.asarray(RR_FEATURES))
    np.savez(OUT / "mitbih_windows.npz", **wins)
    _summary("mitbih_beats", beats, TASK_A_CLASSES)
    _summary("mitbih_windows", wins, TASK_B_CLASSES)

    ptb = build_ptbxl(workers)
    np.savez(OUT / "ptbxl_windows.npz", **ptb)
    _summary("ptbxl_windows", ptb, TASK_B_CLASSES)


if __name__ == "__main__":
    main()
