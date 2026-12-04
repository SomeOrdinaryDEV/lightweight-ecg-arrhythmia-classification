"""Shared evaluation metrics (every model is scored with the same function)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)


def evaluate(y_true, y_pred, classes, proba=None) -> dict:
    """Macro-F1 (headline metric), accuracy, per-class Se/+P/F1, confusion matrix,
    and macro one-vs-rest AUROC when probabilities are given.

    Se = sensitivity (recall), +P = positive predictive value (precision), as in
    the AAMI EC57 reporting convention.
    """
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "per_class": {c: {"Se": float(r[i]), "+P": float(p[i]), "F1": float(f[i]), "n": int(s[i])}
                      for i, c in enumerate(classes)},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if proba is not None:
        present = [i for i in labels if s[i] > 0]
        y1h = np.eye(len(classes))[np.asarray(y_true)]
        out["macro_auroc"] = float(np.mean([roc_auc_score(y1h[:, i], proba[:, i]) for i in present]))
    return out


def fmt(res: dict, classes) -> str:
    """One-line summary: macro-F1 | per-class F1."""
    per = "  ".join(f"{c}={res['per_class'][c]['F1']:.2f}" for c in classes)
    auc = f" AUROC={res['macro_auroc']:.3f}" if "macro_auroc" in res else ""
    return f"macroF1={res['macro_f1']:.3f} acc={res['accuracy']:.3f}{auc} | F1: {per}"
