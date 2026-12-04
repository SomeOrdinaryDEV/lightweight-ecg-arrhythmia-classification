"""
Step 6 experiment driver.

  python -m src.experiments select   # choose loss (+ RR set for Task A) on VALIDATION
  python -m src.experiments final    # all models x sources x seeds with chosen settings
  python -m src.experiments summary  # mean +- std table -> results/summary.md

Runs whose results/runs/<name>/metrics.json already exists are skipped, so the
script can be interrupted and restarted.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

from .labels import TASK_A_CLASSES, TASK_B_CLASSES
from .preprocess import ROOT
from .train import RUNS, Config, run

RESULTS = ROOT / "results"
LOSSES = ("wce", "wce_sqrt", "focal")
SELECT_SEEDS = (0, 1)
SEEDS = {"lite": (0, 1, 2, 3, 4), "ref": (0, 1, 2)}

# Targets from the literature discussion (inter-patient MIT-BIH; our Task B scheme)
TARGETS = {
    ("A", "mitbih", "mitbih"): "macro-F1 0.55-0.65, S >= 0.4-0.5, V >= 0.85",
    ("B", "ptbxl", "ptbxl"): "macro-F1 0.75-0.80",
    ("B", "mitbih", "mitbih"): "macro-F1 0.65-0.75",
    ("B", "ptbxl", "mitbih"): "macro-F1 0.65-0.70",
    ("B", "mitbih", "ptbxl"): "macro-F1 0.55-0.65",
}
BASELINE = {("A", "mitbih", "mitbih"): 0.454, ("B", "mitbih", "mitbih"): 0.567,
            ("B", "mitbih", "ptbxl"): 0.520, ("B", "ptbxl", "mitbih"): 0.645,
            ("B", "ptbxl", "ptbxl"): 0.695}


def _run_all(cfgs):
    for i, c in enumerate(cfgs, 1):
        if (RUNS / c.name / "metrics.json").exists():
            continue
        print(f"[{i}/{len(cfgs)}] {c.name}", flush=True)
        run(c, verbose=False)


def _load(name):
    return json.loads((RUNS / name / "metrics.json").read_text())


# --------------------------------------------------------------------------
def select():
    cfgs = [Config(task="A", model="lite", rr=rr, loss=l, seed=s)
            for rr in ("all", "ratios") for l in LOSSES for s in SELECT_SEEDS]
    cfgs += [Config(task="B", model="lite", train_on="ptbxl", loss=l, seed=s)
             for l in LOSSES for s in SELECT_SEEDS]
    _run_all(cfgs)

    groups = defaultdict(list)
    for c in cfgs:
        key = (c.task, c.rr if c.task == "A" else "-", c.loss)
        groups[key].append(_load(c.name)["val_macro_f1"])
    print("\nVALIDATION macro-F1 (mean over seeds)")
    chosen = {}
    for task in ("A", "B"):
        rows = {k: np.mean(v) for k, v in groups.items() if k[0] == task}
        for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
            print(f"  task {task}  rr={k[1]:6s} loss={k[2]:8s}  {v:.4f}  {np.round(groups[k], 4)}")
        best = max(rows, key=rows.get)
        chosen[task] = {"loss": best[2], **({"rr": best[1]} if task == "A" else {})}
    (RESULTS / "selected.json").write_text(json.dumps(chosen, indent=2))
    print("chosen:", chosen)


def final_configs():
    chosen = json.loads((RESULTS / "selected.json").read_text())
    cfgs = []
    for model in ("lite", "ref"):
        for s in SEEDS[model]:
            cfgs.append(Config(task="A", model=model, seed=s, **chosen["A"]))
            for src in ("mitbih", "ptbxl", "both"):
                cfgs.append(Config(task="B", model=model, train_on=src, seed=s, **chosen["B"]))
    # cheap runs first so partial results are useful early
    order = {("A", "lite"): 0, ("B", "lite"): 1, ("A", "ref"): 2, ("B", "ref"): 3}
    return sorted(cfgs, key=lambda c: (order[(c.task, c.model)], c.seed))


def final():
    _run_all(final_configs())
    summary()


# --------------------------------------------------------------------------
def summary():
    cfgs = [c for c in final_configs() if (RUNS / c.name / "metrics.json").exists()]
    groups = defaultdict(list)
    for c in cfgs:
        src = "mitbih" if c.task == "A" else c.train_on
        groups[(c.task, c.model, src)].append(_load(c.name))

    lines = ["# Results (test sets, mean ± std over seeds)", "",
             "Macro-F1 headline; per-class F1 below. `raw` = argmax, `tuned` = per-class "
             "offsets fitted on the training source's validation set.", ""]
    rows_csv = []
    for task, classes in (("A", TASK_A_CLASSES), ("B", TASK_B_CLASSES)):
        lines += [f"## Task {task}", "",
                  "| Model | Train | Test | Seeds | Macro-F1 raw | Macro-F1 tuned | AUROC | "
                  + " | ".join(f"{c} F1 (tuned)" for c in classes) + " | Baseline RF | Target |",
                  "|" + "---|" * (9 + len(classes))]
        for (t, model, src), rs in sorted(groups.items()):
            if t != task:
                continue
            for dst in rs[0]["test"]:
                def ms(f):
                    v = np.array([f(r["test"][dst]) for r in rs])
                    return f"{v.mean():.3f} ± {v.std():.3f}", v.mean()
                raw, raw_m = ms(lambda d: d["raw"]["macro_f1"])
                tun, tun_m = ms(lambda d: d["tuned"]["macro_f1"])
                auc, _ = ms(lambda d: d["raw"]["macro_auroc"])
                per = [ms(lambda d, c=c: d["tuned"]["per_class"][c]["F1"])[0] for c in classes]
                base = BASELINE.get((task, src, dst), "")
                tgt = TARGETS.get((task, src, dst), "")
                lines.append(f"| {model} ({rs[0]['params']:,} p) | {src} | {dst} | {len(rs)} | "
                             f"{raw} | {tun} | {auc} | " + " | ".join(per) + f" | {base} | {tgt} |")
                rows_csv.append(dict(task=task, model=model, train=src, test=dst, seeds=len(rs),
                                     macro_f1_raw=raw_m, macro_f1_tuned=tun_m))
        lines.append("")
    text = "\n".join(lines)
    (RESULTS / "summary.md").write_text(text)
    import pandas as pd
    pd.DataFrame(rows_csv).to_csv(RESULTS / "summary.csv", index=False)
    print(text)


if __name__ == "__main__":
    {"select": select, "final": final, "summary": summary}[sys.argv[1]]()
