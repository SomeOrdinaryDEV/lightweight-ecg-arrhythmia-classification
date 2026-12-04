"""Sanity-check figures for preprocessed data: python -m src.qc_plots"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .labels import TASK_A_CLASSES, TASK_B_CLASSES
from .preprocess import FS, OUT, ROOT

FIG = ROOT / "reports/figures"


def main(seed=0):
    rng = np.random.default_rng(seed)
    FIG.mkdir(parents=True, exist_ok=True)
    b = np.load(OUT / "mitbih_beats.npz")
    t = (np.arange(b["X"].shape[1]) - 96) / FS
    fig, ax = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
    for c, name in enumerate(TASK_A_CLASSES):
        Xc = b["X"][b["y"] == c]
        for i in rng.choice(len(Xc), 30, replace=False):
            ax[c].plot(t, Xc[i], color="0.75", lw=0.5)
        ax[c].plot(t, np.median(Xc, 0), color="C3", lw=2)
        ax[c].set_title(f"{name} (n={len(Xc)})"); ax[c].set_xlabel("s from R-peak")
    fig.tight_layout(); fig.savefig(FIG / "qc_task_a_beats.png", dpi=110)

    fig, ax = plt.subplots(4, 2, figsize=(14, 8), sharex=True)
    t = np.arange(2500) / FS
    for col, (fname, title) in enumerate([("mitbih_windows.npz", "MIT-BIH (MLII)"),
                                          ("ptbxl_windows.npz", "PTB-XL (lead II)")]):
        d = np.load(OUT / fname)
        for c, name in enumerate(TASK_B_CLASSES):
            i = rng.choice(np.flatnonzero(d["y"] == c))
            ax[c, col].plot(t, d["X"][i], lw=0.7)
            ax[c, col].set_title(f"{title} - {name}", fontsize=9)
    ax[-1, 0].set_xlabel("s"); ax[-1, 1].set_xlabel("s")
    fig.tight_layout(); fig.savefig(FIG / "qc_task_b_windows.png", dpi=110)
    print("saved to", FIG)


if __name__ == "__main__":
    main()
