"""
Steps 5-6: train one model configuration with one seed, then evaluate it.

  python -m src.train --task A --model lite --seed 0
  python -m src.train --task B --model lite --train-on ptbxl --seed 0

What happens
  1. class-weighted loss (inverse frequency, its square root, or focal loss)
  2. AdamW + one-cycle LR schedule; augmentation on training batches only
  3. after every epoch: macro-F1 on the VALIDATION set of the training source(s);
     the best epoch's weights are kept (model selection never sees test data)
  4. decision-threshold tuning: per-class logit offsets chosen to maximize
     validation macro-F1 (the imbalance pushes argmax towards the majority class;
     high AUROC with low F1 is the symptom). Offsets are fitted on the SOURCE
     validation set only, so cross-dataset tests stay untouched.
  5. evaluation on every test set (raw argmax and tuned), saved to
     results/runs/<run name>/{metrics.json, best.pt, preds.npz}
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .data import RR_SETS, Split, augment, concat, task_a, task_b
from .labels import TASK_A_CLASSES, TASK_B_CLASSES
from .metrics import evaluate, fmt
from .models import build_model, n_params
from .preprocess import ROOT

RUNS = ROOT / "results/runs"
DEFAULT_EPOCHS = {("A", "lite"): 40, ("A", "ref"): 40, ("B", "lite"): 60, ("B", "ref"): 40}


@dataclass
class Config:
    task: str = "A"
    model: str = "lite"
    train_on: str = "mitbih"        # Task B: mitbih | ptbxl | both
    rr: str = "all"                 # Task A RR feature set
    loss: str = "wce"               # wce | wce_sqrt | focal
    epochs: int = 0                 # 0 -> DEFAULT_EPOCHS
    batch_size: int = 256
    lr: float = 0.0                 # 0 -> 3e-3 lite / 1e-3 ref
    weight_decay: float = 1e-2
    seed: int = 0
    tag: str = ""

    @property
    def name(self):
        src = "mitbih" if self.task == "A" else self.train_on
        extra = f"_rr-{self.rr}" if self.task == "A" else ""
        tag = f"_{self.tag}" if self.tag else ""
        return f"{self.task}_{self.model}_{src}{extra}_{self.loss}{tag}_s{self.seed}"


# --------------------------------------------------------------------------
def load_data(cfg: Config):
    if cfg.task == "A":
        tr = task_a("train", cfg.rr)
        vals = {"mitbih": task_a("val", cfg.rr)}
        tests = {"mitbih": task_a("test", cfg.rr)}
        return tr, vals, tests, TASK_A_CLASSES
    sources = ["mitbih", "ptbxl"] if cfg.train_on == "both" else [cfg.train_on]
    tr = concat([task_b(s, "train") for s in sources])
    vals = {s: task_b(s, "val") for s in sources}
    tests = {s: task_b(s, "test") for s in ("mitbih", "ptbxl")}
    return tr, vals, tests, TASK_B_CLASSES


def class_weights(y: torch.Tensor, k: int, power: float) -> torch.Tensor:
    counts = torch.bincount(y, minlength=k).float()
    w = (counts.sum() / (k * counts)) ** power
    return w / w.mean()


def loss_fn(logits, y, w, kind):
    if kind == "focal":
        logp = F.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
        return (-(w[y]) * (1 - logp.exp()) ** 2 * logp).sum() / w[y].sum()
    return F.cross_entropy(logits, y, weight=w)


@torch.no_grad()
def predict(model, s: Split, bs=1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(s), bs):
        rr = None if s.rr is None else s.rr[i:i + bs]
        out.append(F.log_softmax(model(s.X[i:i + bs], rr), 1).float().cpu())
    return torch.cat(out).numpy()


def fast_macro_f1(y, pred, k):
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0)))


def tune_offsets(val_sets, k, grid=np.linspace(-4, 4, 81), rounds=3):
    """Coordinate ascent on per-class logit offsets (class 0 fixed at 0) to
    maximize the mean validation macro-F1 over the training sources."""
    b = np.zeros(k)

    def score(b):
        return np.mean([fast_macro_f1(y, (lp + b).argmax(1), k) for lp, y in val_sets])

    best = score(b)
    for _ in range(rounds):
        for c in range(1, k):
            for v in grid:
                trial = b.copy()
                trial[c] = v
                s = score(trial)
                if s > best + 1e-9:
                    best, b = s, trial
    return b, best


# --------------------------------------------------------------------------
def run(cfg: Config, device: str | None = None, verbose: bool = True) -> dict:
    dev = device or ("mps" if torch.backends.mps.is_available() else
                     "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    epochs = cfg.epochs or DEFAULT_EPOCHS[(cfg.task, cfg.model)]
    lr = cfg.lr or (3e-3 if cfg.model == "lite" else 1e-3)

    tr, vals, tests, classes = load_data(cfg)
    k = len(classes)
    tr, vals = tr.to(dev), {n: v.to(dev) for n, v in vals.items()}
    n_rr = 0 if tr.rr is None else tr.rr.shape[1]
    model = build_model(cfg.model, cfg.task, k, n_rr=n_rr).to(dev)

    power = {"wce": 1.0, "wce_sqrt": 0.5, "focal": 0.5}[cfg.loss]
    w = class_weights(tr.y, k, power).to(dev)
    steps = (len(tr) + cfg.batch_size - 1) // cfg.batch_size
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps,
                                                pct_start=0.2)
    max_shift = 5 if cfg.task == "A" else 0
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)

    out_dir = RUNS / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    best, best_ep, history = -1.0, -1, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=g).to(dev)
        tot = 0.0
        for i in range(steps):
            idx = perm[i * cfg.batch_size:(i + 1) * cfg.batch_size]
            x = augment(tr.X[idx], max_shift)
            rr = None if tr.rr is None else tr.rr[idx]
            loss = loss_fn(model(x, rr), tr.y[idx], w, cfg.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        val_f1 = {n: fast_macro_f1(v.y.cpu().numpy(), predict(model, v).argmax(1), k)
                  for n, v in vals.items()}
        score = float(np.mean(list(val_f1.values())))
        history.append({"epoch": ep, "loss": tot / steps, "val_macro_f1": val_f1})
        if score > best:
            best, best_ep = score, ep
            torch.save(model.state_dict(), out_dir / "best.pt")
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"  ep {ep:3d} loss {tot / steps:.4f} val macroF1 "
                  + " ".join(f"{n}={f:.3f}" for n, f in val_f1.items())
                  + f"  best={best:.3f}@{best_ep}  ({time.time() - t0:.0f}s)")

    # ---- evaluate best checkpoint ----------------------------------------
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=dev))
    val_lp = {n: (predict(model, v), v.y.cpu().numpy()) for n, v in vals.items()}
    offsets, val_tuned = tune_offsets(list(val_lp.values()), k)

    res = {"config": asdict(cfg), "name": cfg.name, "epochs": epochs, "lr": lr,
           "params": n_params(model), "best_epoch": best_ep, "val_macro_f1": best,
           "val_macro_f1_tuned": val_tuned, "offsets": offsets.tolist(),
           "train_seconds": time.time() - t0, "history": history, "val": {}, "test": {}}
    preds = {}
    for n, (lp, y) in val_lp.items():
        res["val"][n] = {"raw": evaluate(y, lp.argmax(1), classes, np.exp(lp)),
                         "tuned": evaluate(y, (lp + offsets).argmax(1), classes, np.exp(lp))}
    for n, s in tests.items():
        lp, y = predict(model, s.to(dev)), s.y.numpy()
        preds[f"{n}_logp"], preds[f"{n}_y"] = lp, y
        res["test"][n] = {"raw": evaluate(y, lp.argmax(1), classes, np.exp(lp)),
                          "tuned": evaluate(y, (lp + offsets).argmax(1), classes, np.exp(lp))}
        if verbose:
            print(f"  TEST {n:6s} raw  : {fmt(res['test'][n]['raw'], classes)}")
            print(f"  TEST {n:6s} tuned: {fmt(res['test'][n]['tuned'], classes)}")
    np.savez_compressed(out_dir / "preds.npz", **preds)
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser()
    for f, v in Config().__dict__.items():
        p.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    p.add_argument("--device", default=None)
    a = vars(p.parse_args())
    dev = a.pop("device")
    cfg = Config(**a)
    assert cfg.rr in RR_SETS
    print("run", cfg.name)
    run(cfg, dev)


if __name__ == "__main__":
    main()
