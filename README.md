# Lightweight Single-Lead ECG Arrhythmia Classification

A 100k-parameter 1D CNN (392 KB) that classifies single-lead ECG rhythm, trained and tested **across two datasets** (MIT-BIH Arrhythmia and PTB-XL) with patient-level splits. It is compared against a random-forest baseline and a 3.3M-parameter ResNet.

**Headline:** trained on PTB-XL, the lightweight CNN reaches macro-F1 **0.761** on PTB-XL and keeps **0.715** on MIT-BIH without retraining. It runs in **0.35 ms** per 10 s window in ONNX Runtime on one CPU thread. The ResNet scores 0.792 / 0.773 but is 33× larger and about 15× slower.

**Main finding:** patient diversity, not dataset identity, decides generalisation. Models trained on PTB-XL (about 15,000 patients) transfer well. Models trained on MIT-BIH (17 training patients, only 1 with AF) fail on both datasets and lose to the random forest.

> Research prototype for a course project. Not a medical device and not for clinical use.

## Tasks

| Task | Data | Unit | Classes |
|---|---|---|---|
| **A** | MIT-BIH only | One beat (1 s) + RR-interval ratios | AAMI N, S, V, F |
| **B** | MIT-BIH and PTB-XL | 10 s window | SINUS, AF (incl. flutter), VE (≥1 PVC), SVE (≥1 PAC, no PVC) |

PTB-XL labels whole records, not beats, so only Task B can be tested across datasets. Cases that can't be labelled the same way in both datasets (paced, SVT, VT, ectopy of unknown origin, and so on) are excluded rather than merged into an "Other" class. All label rules are in [`src/labels.py`](src/labels.py).

## Results (test sets, mean over seeds)

Macro-F1 is the headline metric. Accuracy is shown next to the share of the majority class, because a model that always predicts "normal" already reaches 60–89%.

| Train → Test | Majority class | Baseline RF (macro-F1 / acc) | Lightweight CNN | ResNet |
|---|---|---|---|---|
| PTB-XL → PTB-XL | 86.4% | 0.695 / 93.5% | 0.761 / 94.4% | **0.792 / 94.9%** |
| PTB-XL → MIT-BIH | 59.9% | 0.645 / 83.3% | 0.715 / 87.2% | **0.773 / 91.3%** |
| Both → PTB-XL | 86.4% | – | 0.770 / 94.5% | **0.787 / 94.9%** |
| Both → MIT-BIH | 59.9% | – | 0.721 / 88.6% | **0.775 / 91.7%** |
| MIT-BIH → MIT-BIH | 59.9% | **0.567 / 77.2%** | 0.423 / 65.9% | 0.403 / 58.5% |
| MIT-BIH → PTB-XL | 86.4% | **0.520 / 85.0%** | 0.464 / 83.4% | 0.374 / 70.1% |
| Task A beats (DS1 → DS2) | 89.0% | 0.454 / 88.1% | 0.450 / 85.5% | 0.454 / 85.4% |

Five seeds for the lightweight CNN, three for the ResNet. Full tables with standard deviations and per-class F1: [`results/summary.md`](results/summary.md). Cross-dataset analysis: [`results/cross_dataset_analysis.md`](results/cross_dataset_analysis.md). Figures: [`reports/figures/`](reports/figures/).

## Models

| Model | Params | FP32 size | ONNX Runtime latency, 1 thread |
|---|---|---|---|
| Lightweight CNN, Task A | 51,752 | 203 KB | 0.08 ms / beat |
| Lightweight CNN, Task B | 100,388 | 392 KB | 0.35 ms / window |
| ResNet1D (reference) | 3.3M | 12.9 MB | 1.0 ms / beat, 5.1 ms / window |

The lightweight CNN is a residual network of depthwise-separable 1D convolutions with global average pooling ([`src/models.py`](src/models.py)). It uses only Conv1d, BatchNorm, ReLU, pooling and Linear layers, so it exports to ONNX and quantises cleanly.

### Pretrained weights

[`models/`](models/) holds the best checkpoint for each of the 8 settings (task × model × training data), chosen by **validation** macro-F1, never test. [`models/models.json`](models/models.json) records each checkpoint's settings, validation-tuned logit offsets and test scores.

```python
import torch
from src.models import build_model

net = build_model("lite", "B")                      # Task B, lightweight CNN
net.load_state_dict(torch.load("models/taskB_lite_train-ptbxl.pt", map_location="cpu"))
net.eval()

x = torch.randn(1, 1, 2500)   # one 10 s lead-II window: 250 Hz, 0.5-40 Hz band-pass, z-scored
probs = net(x).softmax(1)     # SINUS, AF, VE, SVE
```

Task A models take a second input of RR ratios: `build_model("lite", "A", n_rr=2)` and `net(beat, rr)`, where `rr` holds (previous RR / local mean RR, next RR / local mean RR). Input preprocessing must match [`src/preprocess.py`](src/preprocess.py).

## Reproduce

Requires Python 3.11+ and about 4 GB of disk for the data.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Download data into data/raw/ (MIT-BIH ~100 MB, PTB-XL ~1.8 GB zip)
python -c "import wfdb; wfdb.dl_database('mitdb', dl_dir='data/raw/mitdb')"
mkdir -p data/raw/ptbxl && curl -L -o data/raw/ptbxl/ptbxl.zip \
  https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
unzip -q data/raw/ptbxl/ptbxl.zip -d data/raw/ptbxl

# 2. Preprocess and split (about 15 s)
python -m src.preprocess
python -m src.splits

# 3. Baseline, training, analysis
python -m src.baseline
python -m src.experiments select   # loss / feature choice on validation only
python -m src.experiments final    # 32 runs; about 3 h on an Apple-silicon GPU
python -m src.analysis             # confusion matrices + cross-dataset figures
```

Training uses Apple-silicon MPS or CUDA when available. On CPU, depthwise convolutions train very slowly in PyTorch.

## Evaluation protocol

- **Patient-level splits only.** MIT-BIH uses the de Chazal DS1/DS2 inter-patient split; validation is 5 DS1 records chosen to hold about 20% of every minority class. PTB-XL uses `strat_fold` 1–8 / 9 / 10. Scripts assert that no patient appears in two splits.
- **Test sets were never used** to choose features, losses, checkpoints or thresholds.
- **Preprocessing:** lead MLII (MIT-BIH) or II (PTB-XL), selected by name; 0.5–40 Hz zero-phase Butterworth band-pass; resampled to 250 Hz. MIT-BIH windows are evaluated without overlap.

## Repository layout

```
src/
  labels.py       label definitions for both tasks (single source of truth)
  preprocess.py   filtering, resampling, segmentation
  splits.py       patient-level splits -> data/processed/splits.json
  data.py         tensors + augmentation
  models.py       lightweight CNN and ResNet1D
  baseline.py     random-forest baseline
  train.py        training, checkpointing, threshold tuning, evaluation
  experiments.py  validation-only selection, final runs, summary table
  analysis.py     confusion matrices and cross-dataset analysis
  metrics.py      shared metrics
  qc_plots.py     data sanity plots
models/           best checkpoints + models.json
results/          summary tables, analysis, logs
reports/figures/  confusion matrices, cross-dataset and QC plots
```

## Limitations

- Under the DS1/DS2 split, MIT-BIH has only one AF patient (record 203) in training.
- Records 201 and 202 come from the same subject but sit on opposite sides of the standard split.
- Task A uses annotated R-peak positions; a deployed system would need a QRS detector.
- MIT-BIH Task A S and F scores depend heavily on single records (232 and 208).
- SVE probably covers different cases in the two datasets: frequent PACs in MIT-BIH vs PACs present in PTB-XL.

## Roadmap

- [ ] Distil the ResNet into the lightweight CNN
- [ ] Pre-train on PTB-XL, fine-tune on MIT-BIH
- [ ] Task A with 3-beat context and cross-validated model selection
- [ ] INT8 quantisation and pruning, CPU benchmark table
- [ ] Streamlit demo

## Data and citations

The data is not included in this repository. Both datasets are on PhysioNet; please cite them if you use this work.

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng Med Biol* 20(3):45–50, 2001. Data: [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), ODC Attribution License.
- Wagner P, Strodthoff N, et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 7:154, 2020. Data: [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), CC BY 4.0.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220, 2000.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng* 51(7):1196–1206, 2004.

## License

Code: [MIT](LICENSE). Model weights are derived from the datasets above; follow their licenses when redistributing.
