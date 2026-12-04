"""
Step 7: confusion matrices + cross-dataset analysis from the saved test predictions.

  python -m src.analysis

Outputs
  reports/figures/cm_task_a.png              Task A, lite vs ref
  reports/figures/cm_task_b_{lite,ref}.png   Task B, train source x test set
  reports/figures/cross_dataset_gap.png      per-class F1 within vs cross
  results/analysis.json                      every number used in the write-up

Confusion matrices sum the raw-argmax predictions of all seeds, then normalize
each row (so the diagonal is per-class sensitivity); the raw counts are printed
in each cell under the percentage.
"""
from __future__ import annotations

import json
import warnings
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from sklearn.metrics import f1_score, roc_auc_score

from .data import splits
from .experiments import final_configs
from .labels import TASK_A_CLASSES, TASK_B_CLASSES
from .preprocess import FS, OUT, ROOT
from .train import RUNS

FIG = ROOT / "reports/figures"
RES = ROOT / "results"
NAMES = {"mitbih": "MIT-BIH", "ptbxl": "PTB-XL", "both": "Both"}


def load_preds():
    """{(task, model, train_src): {test_set: [(y, logp), ...per seed]}}"""
    out = defaultdict(lambda: defaultdict(list))
    for c in final_configs():
        p = RUNS / c.name / "preds.npz"
        if not p.exists():
            continue
        d = np.load(p)
        src = "mitbih" if c.task == "A" else c.train_on
        for dst in ("mitbih", "ptbxl"):
            if f"{dst}_y" in d:
                out[(c.task, c.model, src)][dst].append((d[f"{dst}_y"], d[f"{dst}_logp"]))
    return out


def confusion(runs, k):
    cm = np.zeros((k, k), int)
    for y, lp in runs:
        cm += np.bincount(y * k + lp.argmax(1), minlength=k * k).reshape(k, k)
    return cm


def per_class(runs, k):
    """mean over seeds of per-class F1 and one-vs-rest AUROC"""
    f1s, aucs = [], []
    for y, lp in runs:
        f1s.append(f1_score(y, lp.argmax(1), labels=range(k), average=None, zero_division=0))
        aucs.append([roc_auc_score(y == c, lp[:, c]) if 0 < (y == c).sum() < len(y) else np.nan
                     for c in range(k)])
    return np.mean(f1s, 0), np.nanmean(aucs, 0)


def draw_cm(ax, cm, classes, title):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(classes)), classes, fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("predicted", fontsize=8)
    ax.set_ylabel("true", fontsize=8)
    ax.set_title(title, fontsize=9)


# --------------------------------------------------------------------------
# Dataset characteristics (to explain domain shift)
# --------------------------------------------------------------------------
def dataset_characteristics():
    from .baseline import WINDOW_FEATURES, window_feature_matrix
    sp = splits()
    out = {}
    for name in ("mitbih", "ptbxl"):
        d = dict(np.load(OUT / f"{name}_windows.npz"))
        if name == "mitbih":
            keep = d["start"] % 2500 == 0
            d = {k: v[keep] for k, v in d.items()}
            groups = d["record"]
            train = np.isin(d["record"], sp["mitbih"]["train"])
        else:
            groups = d["patient_id"]
            train = np.isin(d["fold"], sp["ptbxl"]["train"])
        F = window_feature_matrix(d["X"])
        col = {f: i for i, f in enumerate(WINDOW_FEATURES)}
        f, P = welch(d["X"], fs=FS, nperseg=512, axis=-1)
        hf = P[:, (f >= 20) & (f <= 40)].sum(1) / P[:, (f >= 0.5) & (f <= 40)].sum(1)
        rows = {}
        for c, cname in enumerate(TASK_B_CLASSES):
            m = d["y"] == c
            rr = F[m, col["rr_mean"]]
            rr = rr[rr > 0]
            rows[cname] = {
                "windows": int(m.sum()),
                "share": float(m.mean()),
                "patients_total": int(len(np.unique(groups[m]))),
                "patients_train": int(len(np.unique(groups[m & train]))),
                "heart_rate_median": float(np.median(60 / rr)) if len(rr) else None,
                "rr_cv_median": float(np.median(F[m, col["rr_cv"]])),
                "inverted_frac": float(F[m, col["inverted"]].mean()),
                "hf_noise_ratio_median": float(np.median(hf[m])),
            }
        out[name] = rows
    return out


# --------------------------------------------------------------------------
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    preds = load_preds()
    result = {"task_a": {}, "task_b": {}}

    # ---- Task A --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, model in zip(axes, ("lite", "ref")):
        runs = preds[("A", model, "mitbih")]["mitbih"]
        cm = confusion(runs, 4)
        f1, auc = per_class(runs, 4)
        draw_cm(ax, cm, TASK_A_CLASSES, f"Task A {model}: MIT-BIH DS1 → DS2 ({len(runs)} seeds)")
        result["task_a"][model] = {"confusion": cm.tolist(), "f1": f1.tolist(), "auroc": auc.tolist()}
    fig.tight_layout()
    fig.savefig(FIG / "cm_task_a.png", dpi=130)

    # ---- Task B --------------------------------------------------------------
    for model in ("lite", "ref"):
        fig, axes = plt.subplots(3, 2, figsize=(8, 11))
        for i, src in enumerate(("mitbih", "ptbxl", "both")):
            for j, dst in enumerate(("mitbih", "ptbxl")):
                runs = preds[("B", model, src)][dst]
                cm = confusion(runs, 4)
                f1, auc = per_class(runs, 4)
                kind = "within" if src == dst else ("cross" if src != "both" else "pooled")
                draw_cm(axes[i, j], cm, TASK_B_CLASSES,
                        f"{model}: train {NAMES[src]} → test {NAMES[dst]} [{kind}]")
                result["task_b"][f"{model}:{src}->{dst}"] = {
                    "confusion": cm.tolist(), "f1": f1.tolist(), "auroc": auc.tolist(),
                    "macro_f1": float(f1.mean()), "macro_auroc": float(np.nanmean(auc))}
        fig.tight_layout()
        fig.savefig(FIG / f"cm_task_b_{model}.png", dpi=130)

    # ---- within vs cross gap figure -------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
    x = np.arange(4)
    for i, model in enumerate(("lite", "ref")):
        for j, dst in enumerate(("mitbih", "ptbxl")):
            ax = axes[i, j]
            other = "ptbxl" if dst == "mitbih" else "mitbih"
            w = result["task_b"][f"{model}:{dst}->{dst}"]
            c = result["task_b"][f"{model}:{other}->{dst}"]
            ax.bar(x - 0.2, w["f1"], 0.4, label=f"within (train {NAMES[dst]})", color="#4C72B0")
            ax.bar(x + 0.2, c["f1"], 0.4, label=f"cross (train {NAMES[other]})", color="#DD8452")
            for xi, (a, b) in enumerate(zip(w["auroc"], c["auroc"])):
                ax.text(xi - 0.2, w["f1"][xi] + 0.02, f"{a:.2f}", ha="center", fontsize=6.5)
                ax.text(xi + 0.2, c["f1"][xi] + 0.02, f"{b:.2f}", ha="center", fontsize=6.5)
            ax.set_xticks(x, TASK_B_CLASSES)
            ax.set_ylim(0, 1.1)
            ax.set_title(f"{model}: test on {NAMES[dst]}  (bars = F1, labels = AUROC)", fontsize=9)
            ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "cross_dataset_gap.png", dpi=130)

    # ---- dataset characteristics ------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result["datasets"] = dataset_characteristics()

    (RES / "analysis.json").write_text(json.dumps(result, indent=1))

    # ---- console summary -------------------------------------------------------
    print("Per-class F1 / AUROC (mean over seeds, raw argmax)")
    for key, r in result["task_b"].items():
        print(f"  {key:22s} macroF1={r['macro_f1']:.3f} macroAUROC={r['macro_auroc']:.3f} | "
              + "  ".join(f"{c}: {f:.2f}/{a:.2f}" for c, f, a in zip(TASK_B_CLASSES, r["f1"], r["auroc"])))
    for m, r in result["task_a"].items():
        print(f"  A:{m:20s} " + "  ".join(f"{c}: {f:.2f}/{a:.2f}"
                                           for c, f, a in zip(TASK_A_CLASSES, r["f1"], r["auroc"])))
    print("\nDataset characteristics (non-overlapping windows)")
    for ds, rows in result["datasets"].items():
        for c, v in rows.items():
            print(f"  {ds:6s} {c:5s} " + "  ".join(f"{k}={v[k]:.3g}" if isinstance(v[k], float) else f"{k}={v[k]}"
                                                    for k in v))


if __name__ == "__main__":
    main()
