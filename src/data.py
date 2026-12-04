"""
Step 5 (data side): load model-ready tensors per task/split, and augment.

All arrays stay in memory (< 0.5 GB), batches are sliced from tensors directly,
which is much faster than a DataLoader for data this small.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from .preprocess import FS, OUT, WIN

# Task A RR feature subsets (columns of mitbih_beats.npz["rr"])
#   0 pre_rr  1 post_rr  2 local_rr  3 pre_ratio  4 post_ratio
RR_SETS = {"all": [0, 1, 2, 3, 4], "ratios": [3, 4], "none": []}


@dataclass
class Split:
    name: str
    X: torch.Tensor            # (N, 1, L) float32
    y: torch.Tensor            # (N,) int64
    rr: torch.Tensor | None    # (N, k) float32 or None

    def __len__(self):
        return len(self.y)

    def to(self, dev):
        return Split(self.name, self.X.to(dev), self.y.to(dev),
                     None if self.rr is None else self.rr.to(dev))


@lru_cache(None)
def _npz(name):
    return dict(np.load(OUT / f"{name}.npz"))


@lru_cache(None)
def splits():
    return json.loads((OUT / "splits.json").read_text())


def _split(name, X, y, rr=None):
    return Split(name, torch.from_numpy(np.ascontiguousarray(X[:, None, :])),
                 torch.from_numpy(y.astype(np.int64)),
                 None if rr is None else torch.from_numpy(np.ascontiguousarray(rr)))


def task_a(part: str, rr_set: str = "all") -> Split:
    d = _npz("mitbih_beats")
    m = np.isin(d["record"], splits()["mitbih"][part])
    cols = RR_SETS[rr_set]
    return _split(f"mitbih/{part}", d["X"][m], d["y"][m], d["rr"][m][:, cols] if cols else None)


def task_b(dataset: str, part: str) -> Split:
    if dataset == "mitbih":
        d = _npz("mitbih_windows")
        m = np.isin(d["record"], splits()["mitbih"][part])
        if part != "train":                       # evaluate on non-overlapping windows only
            m &= d["start"] % WIN == 0
    else:
        d = _npz("ptbxl_windows")
        m = np.isin(d["fold"], splits()["ptbxl"][part])
    return _split(f"{dataset}/{part}", d["X"][m], d["y"][m])


def concat(parts: list[Split]) -> Split:
    rr = None if parts[0].rr is None else torch.cat([p.rr for p in parts])
    return Split("+".join(p.name for p in parts), torch.cat([p.X for p in parts]),
                 torch.cat([p.y for p in parts]), rr)


# --------------------------------------------------------------------------
# Augmentation (training batches only). Vectorized, runs on the GPU.
# --------------------------------------------------------------------------
def augment(x: torch.Tensor, max_shift: int = 0) -> torch.Tensor:
    """Random, label-preserving distortions that mimic wearable recording noise.

    - amplitude scaling 0.8-1.2       (electrode contact / gain differences)
    - baseline wander 0.05-0.5 Hz     (breathing, movement)
    - Gaussian noise up to 10 % std   (muscle / electronic noise)
    - time shift up to max_shift      (R-peak localisation error; Task A only)
    Polarity flips and time-stretching are deliberately NOT used: inverted or
    stretched beats can change the diagnosis (e.g. a wide QRS means V).
    """
    B, _, L = x.shape
    dev = x.device

    def u(lo, hi):
        return torch.empty(B, 1, 1, device=dev).uniform_(lo, hi)

    std = x.std(-1, keepdim=True)
    t = torch.arange(L, device=dev).view(1, 1, L) / FS
    x = x * u(0.8, 1.2)
    x = x + u(0, 0.3) * std * torch.sin(2 * torch.pi * u(0.05, 0.5) * t + u(0, 2 * torch.pi))
    x = x + u(0, 0.1) * std * torch.randn_like(x)
    if max_shift:
        k = torch.randint(-max_shift, max_shift + 1, (B, 1, 1), device=dev)
        idx = (torch.arange(L, device=dev).view(1, 1, L) - k).clamp(0, L - 1)
        x = torch.gather(x, 2, idx)
    return x
