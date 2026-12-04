"""
Step 3: patient-level splits, written once to data/processed/splits.json.

MIT-BIH (one patient per record, except 201/202 which are the same patient)
  test  = DS2 (de Chazal), never touched during development
  train/val = DS1, split by RECORD. The validation records are chosen by an
  exhaustive search over 5-record subsets of DS1 so that the validation set holds
  ~20 % of every minority class in both tasks (S, V, F beats; AF, VE, SVE windows).

PTB-XL
  train = strat_fold 1-8, val = 9, test = 10 (official recommendation; the folds
  are patient-disjoint, and this script asserts it).

Run:  python -m src.splits
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

from .labels import MITBIH_DS1, MITBIH_DS2, TASK_A_CLASSES, TASK_B_CLASSES
from .preprocess import OUT, WIN

N_VAL_RECORDS = 5
TARGET_VAL_SHARE = 0.2
# Known caveat: records 201 (DS1) and 202 (DS2) come from the same subject. This
# overlap is part of the standard de Chazal split and is shared by every paper that
# uses it; mention it in the report rather than deviating from the benchmark.


def class_counts_by_record(records, y, n_classes):
    df = pd.DataFrame({"r": records, "y": y})
    return df.groupby("r").y.value_counts().unstack(fill_value=0).reindex(
        columns=range(n_classes), fill_value=0)


def choose_val_records(beats, wins):
    ds1 = list(MITBIH_DS1)
    a = class_counts_by_record(beats["record"], beats["y"], 4).reindex(ds1, fill_value=0)
    b = class_counts_by_record(wins["record"], wins["y"], 4).reindex(ds1, fill_value=0)
    # minority classes: Task A S,V,F (cols 1-3); Task B AF,VE,SVE (cols 1-3)
    M = np.concatenate([a[[1, 2, 3]].to_numpy(), b[[1, 2, 3]].to_numpy()], axis=1).astype(float)
    tot = M.sum(0)
    best, best_cost = None, np.inf
    for combo in combinations(range(len(ds1)), N_VAL_RECORDS):
        share = M[list(combo)].sum(0) / tot
        # every minority class must stay mostly in train
        if share.max() > 0.5:
            continue
        cost = ((share - TARGET_VAL_SHARE) ** 2).sum()
        if cost < best_cost:
            best, best_cost = combo, cost
    return sorted(ds1[i] for i in best)


def table(name, records_or_folds, y, groups, classes):
    rows = {}
    for split, members in groups.items():
        m = np.isin(records_or_folds, members)
        rows[split] = np.bincount(y[m], minlength=len(classes))
    t = pd.DataFrame(rows, index=classes).T
    print(f"\n{name}\n{t.to_string()}")


def main():
    beats = dict(np.load(OUT / "mitbih_beats.npz"))
    wins = dict(np.load(OUT / "mitbih_windows.npz"))
    ptb = dict(np.load(OUT / "ptbxl_windows.npz"))

    val = choose_val_records(beats, wins)
    train = sorted(set(MITBIH_DS1) - set(val))
    splits = {
        "mitbih": {"train": train, "val": val, "test": sorted(MITBIH_DS2)},
        "ptbxl": {"train": list(range(1, 9)), "val": [9], "test": [10]},
        "notes": "mitbih lists are record numbers; ptbxl lists are strat_fold values. "
                 "Evaluate MIT-BIH windows on start % 2500 == 0 only.",
    }

    # leakage checks
    m = splits["mitbih"]
    assert not (set(m["train"]) & set(m["val"])) and not (set(m["train"] + m["val"]) & set(m["test"]))
    pid = {s: set(ptb["patient_id"][np.isin(ptb["fold"], f)]) for s, f in splits["ptbxl"].items()
           if s != "notes"}
    assert not (pid["train"] & pid["val"]) and not (pid["train"] & pid["test"]) \
        and not (pid["val"] & pid["test"]), "PTB-XL patient leakage"

    (OUT / "splits.json").write_text(json.dumps(splits, indent=2))
    print("MIT-BIH val records:", val)

    table("Task A - MIT-BIH beats", beats["record"], beats["y"], m, TASK_A_CLASSES)
    nonoverlap = wins["start"] % WIN == 0
    table("Task B - MIT-BIH windows (all, 5 s stride)", wins["record"], wins["y"], m, TASK_B_CLASSES)
    table("Task B - MIT-BIH windows (non-overlapping, used for evaluation)",
          wins["record"][nonoverlap], wins["y"][nonoverlap], m, TASK_B_CLASSES)
    table("Task B - PTB-XL records", ptb["fold"], ptb["y"],
          {k: v for k, v in splits["ptbxl"].items() if k != "notes"}, TASK_B_CLASSES)


if __name__ == "__main__":
    main()
