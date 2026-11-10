# Self-attention across temporal kernel sizes

AI7102 project starter for multi-step transformer oil-temperature forecasting.
The research question is whether **self-attention across convolution kernel
widths** improves forecasts enough to justify its extra parameters, compared
with fixed averaging and input-dependent gating.

**Status:** implementation, offline demo, validation studies, and the frozen
24-hour ETTh1 test comparison are complete. The final course report and
submission/access steps remain. Synthetic demo scores are not ETTh1 results.

The supplied `examples/` contains an executed demo, small pretrained **synthetic**
checkpoints, and evidence of an ETTh1 smoke run. The demo, scientific
checks, and checkpoint re-evaluation have been verified on Windows CPU.

## First real-data experiment

The completed [validation screening](artifacts/kernel-search/README.md)
contains nine ETTh1 runs, all checkpoints, detailed MSE/MAE, and reproduction
commands. Persistence outperformed every trained variant in this initial
single-seed pass. See the completed frozen test comparison below.

The completed [three-seed head ablation](artifacts/head-ablation/README.md)
compares direct forecasts with forecasts of changes from the last observed
temperature. It archives 18 verified checkpoints and paired validation results.
All 9/9 residual runs retained persistence; no learned gain
was retained in this study.

The completed [recent-feature diagnostic](artifacts/temporal-diagnostics/README.md)
adds a linear baseline and concatenates recent features with the historical
average. All nine new neural runs learned corrections and beat persistence on
validation MSE. Mean MSE was 5.2802 for averaging, 5.3046 for attention, and
5.3966 for gating, versus 5.8611 for persistence and 5.5012 for selected Ridge.
These are validation results, not final generalization estimates.

The shared final configuration is now fixed in `configs/final-frozen.json`:
residual prediction with the mean-plus-latest head, kernels 3/7/25, and the
original 30-epoch/patience-5 reporting budget with seeds 11/22/33. The test
benchmark runner records the protocol before any test prediction.

## Completed frozen test comparison

The [full test report](artifacts/final-test/README.md) supplies all nine
reporting-seed checkpoints, both baselines, histories, predictions, paired
comparisons, data/scaler/source provenance, and exact reproduction checks.
Persistence performed best: test MSE 2.8894, compared with
3.4169 for linear Ridge and 3.8445 +/- 0.4463
for attention. Attention had the lowest neural mean error but did not beat
the simpler persistence baseline. Validation improvements did not transfer
to this test period. The report documents prior smoke-test exposure and
post-evaluation distribution/bias analysis without further tuning.

## What the model does

The input is the previous 96 hours of six load features and observed oil
temperature (`OT`). Parallel causal 1D convolutions with widths 3, 7, and 25
produce features `[batch, time, kernel, channel]`. Three variants share the same
convolution bank design, normalization, pooling, and direct 24-hour forecast head:

1. `average`: mean over kernel features.
2. `gating`: summed branch context produces per-channel softmax weights over
   kernels. This is inspired by SKNet, not a reproduction of its image model.
3. `attention`: single-head scaled dot-product attention over the **kernel**
   dimension at each historical timestep, an output projection and residual,
   then mean over kernels. It does not attend across timesteps.

Layer normalization and mean pooling over historical timesteps feed a linear
multi-step prediction head. No future exogenous measurements are used. A
last-observed-temperature persistence baseline provides a simple reference.
The attention residual is part of this initial variant; the study compares
complete fusion modules rather than isolating the attention operator alone.

`forecast_mode: "residual"` adds the last observed standardized OT to the head's
predicted change at every lead. In original units this is the last temperature
plus a learned change. This output skip is separate from the attention module's
internal feature residual. The direct mode remains the default for old configs
and checkpoints.

`temporal_pooling: "mean_last"` concatenates the mean historical feature vector
with the latest feature vector. The default `"mean"` preserves the original
head. The recent-feature head adds `channels * horizon` weights (384 here).

## Files and folders

```text
.
├── README.md                 # Setup, protocol, evaluation, submission
├── requirements.txt          # Pinned direct software dependencies
├── requirements-lock.txt     # Exact tested CPU environment (generated after validation)
├── demo.py                   # Offline end-to-end synthetic example
├── download_data.py          # Pinned ETTh1 download and provenance record
├── train.py                  # Full paired-seed comparison
├── sweep.py                  # Validation-only settings comparison and selection
├── diagnostics.py            # Recent-feature head, verified reused controls, linear baseline
├── linear_baseline.py        # Fit or evaluate saved linear Ridge forecasts
├── final_benchmark.py        # Frozen test comparison and exact checkpoint rechecks
├── describe_results.py       # Post-evaluation split distributions and prediction bias
├── evaluate.py               # Re-evaluate a saved checkpoint without training
├── configs/                  # Main, kernel-search, and controlled head-ablation settings
├── data/README.md            # Local data location; raw data is ignored by Git
├── tka/
│   ├── data.py               # Schema checks, splits, scaling, rolling windows
│   ├── model.py              # Shared convolutions and three fusion modules
│   ├── linear.py             # Deterministic linear residual forecasts and coefficient files
│   ├── experiment.py         # Training, selection, metrics, checkpoints, plots
│   └── reproducibility.py    # Seeds, deterministic settings, environment record
├── tests/test_pipeline.py    # Leakage, dimensions, gradients, repeatability
├── docs/experiment-plan.md   # Experiments and report preparation
├── docs/submission-checklist.md
├── examples/                # Verified demo output and validation evidence
├── artifacts/               # Archived validation studies, checkpoints and reports
└── runs/                    # Generated results; excluded from Git by default
```

## Setup

Use Python **3.12** (tested on Windows CPU), Git, and a terminal opened at this
repository's root. A GPU is optional. The demo needs no network after setup.

```powershell
git clone https://github.com/7hhii/Ai7102-project.git
cd Ai7102-project
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If your local PowerShell policy blocks activation, use
`.\.venv\Scripts\python.exe` instead of `python` in subsequent commands.
For macOS/Linux, activate with `source .venv/bin/activate`.

Install CPU PyTorch first, then the other dependencies:

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For the exact tested CPU environment on Python 3.12, use
`python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu`
instead of the two install commands. The lock includes transitive packages;
platform-specific wheel availability can vary. For CUDA use an appropriate
PyTorch 2.5.1 build for your installed driver; record the resulting environment.

## Run the demo (no edits or external data needed)

```powershell
python demo.py
```

This generates 480 synthetic hourly observations, trains each of the three
variants for three epochs on CPU, selects by validation MSE, evaluates held-out
data, prints MSE/MAE and parameter counts, and saves a visible `forecast.png`.
Each invocation creates a fresh `runs/demo-*` folder, so it can be rerun without
editing or removing outputs. To choose the destination:

```powershell
python demo.py --output runs/my-demo
```

Explicit output directories must not already exist. This prevents accidental
mixing or overwriting of experiments. Demo results are pipeline checks only.
The default uses the final residual mean-plus-latest architecture on a smaller
synthetic problem. Use `python demo.py --original` to reproduce the initial
starter architecture; both sets of examples are archived under `examples/`.

## Dataset access

Use the authors' [ETDataset repository](https://github.com/zhouhaoyi/ETDataset).
ETTh1 contains 17,420 hourly rows, six load variables, `OT`, and a date column.
The downloader uses upstream revision
`1d16c8f4f943005d613b5bc962e9eeb06058cf07` and validates the schema, hourly
timestamps, finite values, and row count:

```powershell
python download_data.py
```

It writes `data/ETTh1.csv` and `data/ETTh1.source.json` with the source URL and
SHA-256 digest. Alternatively download `ETT-small/ETTh1.csv` from that exact
revision and place it at `data/ETTh1.csv`. Do not modify or reshuffle the CSV.
No login or API key is required for dataset download. Cite Informer and retain
upstream attribution and license terms if redistributing data. This starter
does not commit the dataset.

Verified ETTh1 SHA-256:
`f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`.
The downloader rejects files whose bytes do not match this digest.

## Compare settings on validation data first

After setup and dataset download, start the prespecified kernel sweep:

```powershell
python sweep.py --output runs/kernel-search
```

It compares `[3,7,25]`, `[3,7,49]`, and `[3,13,25]` for averaging, gating, and
attention: nine runs. History length stays at 96 hours, forecast horizon at
24 hours, and width at 16 channels. Each run gets seed 101, up to 15 epochs,
and early-stopping patience 4. The dataset, optimizer, and learning rate are
shared. This is **single-seed screening**, not final evidence of superiority.

The sweep evaluates validation data only. It saves all per-run checkpoints,
histories, prediction arrays, validation MSE/MAE in original units, parameter
counts, training times, a comparison figure, and source-file hashes. Use
`validation_summary.csv` to compare methods and settings. `selection.json`
chooses a shared setting by the lowest mean validation MSE across the three
methods and screening seeds. This is a prespecified rule for shared settings,
not exhaustive optimization or an independent estimate of generalization.

`selected_config.json` restores the main epoch budget and seeds from
`configs/main.json`. Review the validation evidence with the team and freeze
the final protocol before running the test comparison. An optional next search
can vary lookback or channels while keeping target, horizon, and split fixed.
Prespecify candidates and equal budgets for all methods; record every attempt.

For an individual exploratory configuration, `train.py` also defaults to
validation evaluation:

```powershell
python train.py --config configs/main.json --output runs/validation --evaluation-split val
```

## Controlled comparison: predict temperature or predict its change

The next validation experiment holds kernels `[3,7,25]` fixed and compares
`direct` with `residual` forecasts for all three fusion methods:

```powershell
python sweep.py --base-config configs/head-ablation-base.json --search configs/head-ablation-search.json --output runs/head-ablation
```

It runs 18 models: two forecast modes times three fusion rules times seeds
101, 202, and 303. Both modes use a zero-initialized final linear layer, paired
initial weights and batches, identical parameter counts per fusion, and the
same 15-epoch limit and patience 4. Both can select epoch zero using validation
MSE: direct initially predicts the training mean temperature, while residual
initially predicts the latest observed temperature exactly. A residual model
that retains epoch zero is persistence, not evidence of a learned improvement.

This controls the effect of adding the last-value skip. Its direct arm differs
from the first kernel search, which used random head initialization and did not
select epoch zero; compare the two arms within this study when attributing the
effect. Summary error bars are sample standard deviations across three seeds,
not confidence intervals or significance tests. The study uses validation only.
Older configs and checkpoint evaluation retain their original behavior.

## Recent-feature head and linear baseline diagnostic

```powershell
python diagnostics.py --output runs/temporal-diagnostics
```

This adds a deterministic linear Ridge baseline and trains the `mean_last`
head for averaging, gating, and attention with seeds 101/202/303: nine new
neural runs. It reuses the nine residual mean-head controls in
`artifacts/head-ablation/residual/` after checking matching data, shared settings,
device, and exact checkpoint metrics. Changing shared settings requires new
matching controls; the runner refuses mismatches.

The new runs keep kernels 3/7/25, history 96, horizon 24, channels 16, AdamW,
the 15-epoch limit, patience 4, residual prediction, zero-head initialization,
and validation selection including epoch zero. Its head retains the latest
causal features alongside the historical mean. This changes both temporal
information and parameter count, so any advantage is not solely evidence about
information retention at equal capacity.

The linear model uses the same 96 x 7 historical values flattened into a
672-feature vector and fits 24 future changes from the latest temperature.
Ridge alpha is chosen from `[0.1,1,10,100,1000]` using validation MSE. It has
16,152 coefficients/intercepts, trains on training windows only, and saves
numeric coefficient files plus the same scaler/data provenance. It uses
float64 Cholesky solves and one BLAS thread through `threadpoolctl`. It has
no training-seed randomness; report its deterministic score separately from
neural mean/sample-standard-deviation summaries.

Fit or evaluate this baseline separately:

```powershell
python linear_baseline.py fit --output runs/linear-baseline
python linear_baseline.py evaluate --model runs/linear-baseline --split val
```

The combined runner evaluates validation only and writes a report, comparison
plot, all alpha trials, paired neural differences, new checkpoints and their
exact evaluation checks. The reused controls remain in their original folder.
Use the saved histories to distinguish trained improvements from epoch-zero
persistence. Test evaluation remains an explicit later step.

## Final ETTh1 test comparison after settings are frozen

```powershell
python final_benchmark.py --output runs/final-test
```

The default runs three seeds (11, 22, 33) for each fusion variant: nine training
runs with the same settings and epoch budget. Training is at most 30 epochs per
run, with patience 5. Set `--device cuda` to use a compatible GPU; CPU is the
default. Completed run timings are recorded in the supplied result files;
runtime depends on hardware and early stopping.

The runner checks the architecture against the lowest mean validation MSE
across all three methods and tuning seeds. It records data/config/linear-model
hashes before testing, then evaluates all methods and the already-fitted linear
baseline. It performs no test-based tuning and writes a complete comparison
report with means, sample standard deviations, paired differences, model sizes,
and reproducible checkpoints. The initial smoke test previously exposed test
scores; report that history explicitly rather than describing the test period
as completely unseen.

For a short ETTh1 pipeline check before the full experiment:

```powershell
python train.py --config configs/smoke.json --output runs/ett-smoke --evaluation-split val --label "ETTh1 validation smoke test"
```

This uses two epochs and one seed per variant. It is not the final comparison.

The initial protocol follows Informer's 30-day-month split convention:

| Split | Target row interval (zero-based, end exclusive) |
| --- | --- |
| Training | `[0, 8640)` |
| Validation | `[8640, 11520)` |
| Test | `[11520, 14400)` |
| Unused tail | `[14400, 17420)` |

This deliberately uses 20 nominal months, not all rows. It is an explicit
initial implementation choice because the proposal specifies chronology but
does not fix ratios. `split: "ratio"` instead uses 60/20/20 over all rows;
do not combine scores from the two protocols. The demo uses the ratio split.
Historical context may precede a split boundary, but every forecast target
window stays entirely inside its own split. Test evaluation uses rolling
origins: observed past test values are available at later forecast origins.

The feature scaler is fit on training rows only. Models minimize scaled MSE
using AdamW and gradient clipping. Validation MSE selects the best epoch; the
test set is evaluated only when `--evaluation-split test` is requested. MSE and MAE are computed after
inverse scaling, averaged over all forecast origins and all 24 leads. Overlapping
targets contribute at multiple leads; this is not a single forecast of the
entire evaluation sequence. Use the same evaluation split when comparing scores.

## Outputs and reproduction

Each experiment saves configuration, dataset hash and split boundaries, scaler,
environment versions, per-run training histories, best checkpoints, prediction
arrays, per-seed metrics, a mean/sample-standard-deviation summary, persistence
metrics, and a first-window forecast plot. Checkpoint selection uses validation
data. A plot of one forecast is illustrative; use aggregate test metrics for
comparison. Parameter counts differ by fusion module and are reported explicitly.

Evaluate a checkpoint without training:

```powershell
python evaluate.py --checkpoint artifacts/final-test/neural/attention_seed11/checkpoint.pt --data data/ETTh1.csv --split test
```

For a demo checkpoint, use its generated `synthetic.csv` as `--data`. Evaluation
checks the exact data hash and uses the saved scaling and configuration.
New checkpoints default to their saved evaluation split,
and old starter demo checkpoints default to test. An explicit `--split val` or
`--split test` overrides this; the kernel sweep always uses validation.
Keep the checkpoint, configuration, dataset digest, and environment for **each run
cited in the report**, including baselines. To include report artifacts in Git,
copy them from ignored `runs/` into a tracked `artifacts/` directory and update
this README with their actual evaluation commands. For large files, use Git LFS
or a private checkpoint download location accessible to graders. The completed
frozen comparison already supplies all nine trained checkpoints under
`artifacts/final-test/neural/` and linear coefficients under
`artifacts/temporal-diagnostics/linear/`; graders can evaluate without training.

Python, NumPy, PyTorch, CUDA, and data-loader randomness are seeded. Deterministic
algorithms are required and the loader has zero worker processes. CPU threads
are fixed to one. As explained in [PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html),
exact results can still vary across platforms, devices, or library versions.
Use the recorded environment and the same device for closest reproduction.
Training times are descriptive and are not deterministic outputs.

Run the scientific checks:

```powershell
python -m unittest discover -s tests -v
```

## Attribution and existing code

This starter is a new implementation; it is not a fork of Informer or SKNet.
No existing model repository was modified. ETDataset supplies the data only.
The split convention follows the [Informer loader](https://github.com/zhouhaoyi/Informer2020/blob/main/data/data_loader.py).
The gate is a small temporal adaptation inspired by
[Selective Kernel Networks](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Selective_Kernel_Networks_CVPR_2019_paper.html).
Attention follows scaled dot-product attention from
[Attention Is All You Need](https://arxiv.org/abs/1706.03762).
The implementation choices here include causal temporal branches, kernel-axis
attention with a residual, temporal mean pooling, and a direct forecasting head.
Document any later borrowed code, its license, source revision, and exact changes.

## Course submission

Keep the repository private. Give the instructor and **all** TAs repository
access at least **24 hours before the Week 7 deadline**, confirm they can clone
it, then submit the repository URL through Moodle. The exact deadline and
grader usernames were not provided; verify them from the course.
Use `docs/submission-checklist.md` before submission. This starter does not
invite collaborators or submit Moodle on your behalf.
