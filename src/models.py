"""
Step 4: neural models. Both take x of shape (B, 1, L) and optionally RR features.

  ECGLiteNet   main model: depthwise-separable residual 1D CNN, ~0.1 M params
  ResNet1D     larger reference: plain residual 1D CNN, ~3.5 M params
  (the classical baseline lives in baseline.py)

Same network code serves both tasks:
  Task A  L=256  (one beat)   + 5 RR features   -> 4 classes N/S/V/F
  Task B  L=2500 (10 s)       no RR features    -> 4 classes SINUS/AF/VE/SVE

Design notes
  * Only Conv1d / BatchNorm1d / ReLU / pooling / Linear: everything exports to
    ONNX and quantizes to INT8 cleanly (Step 8).
  * Global average pooling makes the network length-agnostic, so the identical
    architecture handles 1 s beats and 10 s windows; only `stages` (how often we
    downsample) differs, so the receptive field suits the input length.
"""
from __future__ import annotations

import torch
from torch import nn


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k, stride=1, groups=1, act=True):
        layers = [nn.Conv1d(cin, cout, k, stride, k // 2, groups=groups, bias=False),
                  nn.BatchNorm1d(cout)]
        if act:
            layers.append(nn.ReLU())
        super().__init__(*layers)


class DSResBlock(nn.Module):
    """Two depthwise-separable convs with a residual connection.

    dw(k, stride) -> pw -> ReLU -> dw(k) -> pw  (+ shortcut) -> ReLU
    Cost per layer ~ C*k + C_in*C_out instead of k*C_in*C_out.
    """

    def __init__(self, cin, cout, k=9, stride=2):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNReLU(cin, cin, k, stride, groups=cin, act=False),
            ConvBNReLU(cin, cout, 1),
            ConvBNReLU(cout, cout, k, 1, groups=cout, act=False),
            ConvBNReLU(cout, cout, 1, act=False),
        )
        if stride == 1 and cin == cout:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.AvgPool1d(stride, stride, ceil_mode=True),
                                      ConvBNReLU(cin, cout, 1, act=False))
        self.act = nn.ReLU()

    def forward(self, x):
        y = self.body(x)
        s = self.skip(x)
        return self.act(y + s[..., :y.shape[-1]])


class BasicBlock(nn.Module):
    """Standard ResNet basic block (full convolutions)."""

    def __init__(self, cin, cout, k=7, stride=1):
        super().__init__()
        self.body = nn.Sequential(ConvBNReLU(cin, cout, k, stride),
                                  ConvBNReLU(cout, cout, k, act=False))
        self.skip = (nn.Identity() if stride == 1 and cin == cout
                     else ConvBNReLU(cin, cout, 1, stride, act=False))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class Head(nn.Module):
    """Global average pool -> [concat RR features] -> MLP -> logits."""

    def __init__(self, c, n_classes, n_rr=0, hidden=64, dropout=0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.rr_norm = nn.BatchNorm1d(n_rr) if n_rr else None
        self.mlp = nn.Sequential(nn.Linear(c + n_rr, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, feats, rr=None):
        z = self.pool(feats).flatten(1)
        if self.rr_norm is not None:
            z = torch.cat([z, self.rr_norm(rr)], dim=1)
        return self.mlp(z)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class ECGLiteNet(nn.Module):
    def __init__(self, n_classes=4, n_rr=0, widths=(16, 24, 32, 48, 64, 96), k=9, dropout=0.3):
        super().__init__()
        self.stem = ConvBNReLU(1, widths[0], 7, stride=2)
        self.blocks = nn.Sequential(*[DSResBlock(a, b, k, stride=2)
                                      for a, b in zip(widths[:-1], widths[1:])])
        self.head = Head(widths[-1], n_classes, n_rr, hidden=64, dropout=dropout)

    def forward(self, x, rr=None):
        return self.head(self.blocks(self.stem(x)), rr)


class ResNet1D(nn.Module):
    def __init__(self, n_classes=4, n_rr=0, widths=(64, 128, 192, 256), blocks_per_stage=2,
                 k=7, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(ConvBNReLU(1, widths[0], 15, stride=2),
                                  nn.MaxPool1d(3, 2, 1))
        layers, cin = [], widths[0]
        for i, w in enumerate(widths):
            for j in range(blocks_per_stage):
                layers.append(BasicBlock(cin, w, k, stride=2 if (j == 0 and i > 0) else 1))
                cin = w
        self.blocks = nn.Sequential(*layers)
        self.head = Head(widths[-1], n_classes, n_rr, hidden=128, dropout=dropout)

    def forward(self, x, rr=None):
        return self.head(self.blocks(self.stem(x)), rr)


# --------------------------------------------------------------------------
# Task presets
# --------------------------------------------------------------------------
TASKS = {
    # beats are short (256 samples): fewer downsampling stages
    "A": dict(length=256, n_rr=5, lite=dict(widths=(16, 32, 48, 64, 96)),
              ref=dict(widths=(64, 128, 192, 256))),
    # 10 s windows: one more stage so the receptive field spans several beats
    "B": dict(length=2500, n_rr=0, lite=dict(widths=(16, 24, 32, 48, 64, 96, 128)),
              ref=dict(widths=(64, 128, 192, 256))),
}


def build_model(name: str, task: str, n_classes: int = 4, n_rr: int | None = None) -> nn.Module:
    t = TASKS[task]
    n_rr = t["n_rr"] if n_rr is None else n_rr
    if name == "lite":
        return ECGLiteNet(n_classes, n_rr, **t["lite"])
    if name == "ref":
        return ResNet1D(n_classes, n_rr, **t["ref"])
    raise ValueError(name)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def receptive_field(m: nn.Module, length: int) -> int:
    """Empirical receptive field (samples) of the conv trunk at the output centre."""
    m = m.eval()
    # random (not zero) input: with zeros every ReLU sits at 0 and gradients vanish
    x = torch.randn(1, 1, length, generator=torch.Generator().manual_seed(0), requires_grad=True)
    y = m.blocks(m.stem(x))
    y[0, :, y.shape[-1] // 2].sum().backward()
    nz = torch.nonzero(x.grad[0, 0]).flatten()
    return int(nz.max() - nz.min() + 1) if len(nz) else 0


if __name__ == "__main__":
    # Sizes only. Latency is measured properly in Step 9 (single thread, warm-up,
    # ONNX Runtime): eager PyTorch overhead per layer hides the lite model's gain.
    torch.manual_seed(0)
    for task, t in TASKS.items():
        for name in ("lite", "ref"):
            m = build_model(name, task).eval()
            x = torch.randn(2, 1, t["length"])
            rr = torch.randn(2, t["n_rr"]) if t["n_rr"] else None
            with torch.no_grad():
                out = m(x, rr)
            rf = receptive_field(build_model(name, task), t["length"])
            print(f"task {task} {name:4s} params={n_params(m):>9,d}  "
                  f"fp32={n_params(m) * 4 / 1024:8.1f} KB  out={tuple(out.shape)}  "
                  f"RF={rf} samples ({rf / 250:.2f} s)")
