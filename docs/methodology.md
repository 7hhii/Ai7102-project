# Methodology

## Architecture

Each input contains 96 hourly observations of six load variables and oil
temperature (`OT`). Parallel causal 1D convolutions with kernel widths 3, 7,
and 25 produce features shaped `[batch, time, kernel, channel]`. Left padding
preserves sequence length without using future observations.

The three fusion variants share the convolution-bank design:

- **Average:** mean over the kernel dimension.
- **Gating:** summed branch context generates per-channel softmax weights over
  kernels, followed by a weighted sum. This is a temporal adaptation inspired
  by SKNet.
- **Attention:** single-head scaled dot-product attention over kernels at each
  historical timestep, followed by an output projection, a feature residual,
  and averaging over kernels. Attention does not operate across timesteps.

Layer normalization precedes temporal pooling and a linear multi-step head.
`temporal_pooling: "mean"` averages historical features; `"mean_last"`
concatenates that average with the latest feature vector. With 16 channels and
a 24-hour horizon, the latter adds 384 head weights.

`forecast_mode: "direct"` predicts temperature directly.
`forecast_mode: "residual"` predicts changes from the last observed temperature.
The residual forecast head is separate from the attention module's feature
residual. A zero-initialized residual head exactly reproduces persistence.

The [final configuration](../configs/final-frozen.json) uses 16 channels,
mean-plus-latest pooling, residual forecasts, zero-head initialization, AdamW
with learning rate 0.001 and weight decay 0.0001, batch size 64, gradient
clipping at 1, at most 30 epochs, and early-stopping patience 5.

## Data provenance

ETTh1 contains 17,420 hourly rows, six load variables, `OT`, and a date column.
The [downloader](../tka/cli/download_data.py) fetches
`ETT-small/ETTh1.csv` from ETDataset revision
`1d16c8f4f943005d613b5bc962e9eeb06058cf07` and verifies SHA-256:

```text
f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066
```

It also checks the row count, required columns, finite values, and unique,
chronologically ordered hourly timestamps. The source URL and digest are
saved to `data/ETTh1.source.json`. Checkpoint evaluation requires the same
dataset bytes. Retain upstream attribution and applicable license terms when
redistributing the data.

## Splits and metrics

New ETTh1 runs use the `etth1_calendar` protocol. Dates are inclusive.
Row intervals are zero-based and end-exclusive. The file ends at 19:00 on June 26.

| Split | Dates | Row interval | Hours | Complete 24-hour forecasts with 96 hours of history |
| --- | --- | --- | ---: | ---: |
| Training | Jul 1, 2016 – Oct 24, 2017 | `[0, 11544)` | 11,544 | 11,425 |
| Validation | Oct 25, 2017 – Feb 21, 2018 | `[11544, 14424)` | 2,880 | 2,857 |
| Test | Feb 22, 2018 – Jun 26, 2018 | `[14424, 17420)` | 2,996 | 2,973 |

Archived checkpoints record `ett`, Informer's 30-day-month convention:
training rows [0, 8640), validation rows [8640, 11520), and test rows
[11520, 14400). The frozen benchmark and its reported scores use those intervals.

Feature scaling is fit on training rows only. Historical context may precede
a split boundary, but each complete target window remains inside its split.
Rolling-origin evaluation uses observed past values at each origin, including
past test observations at later test origins. Future load measurements and
future temperatures are excluded from inputs.

Training minimizes standardized MSE on the full model prediction. The calendar
forecast configuration applies a fixed weight of 0.5 to the predicted change
from the latest observation. Early stopping and checkpoint selection use the
validation MSE of that forecast, including epoch zero as the persistence baseline.
Reported predictions and checkpoint evaluation use the same weight.
Configurations that omit `correction_weight` use the full prediction.

MSE and MAE are computed after inverse scaling and averaged over forecast
origins and all 24 leads. The calendar test split has 2,973 overlapping target windows;
the same observation can contribute at multiple leads. This differs from a
single forecast of the entire test sequence.

The synthetic demo uses `split: "ratio"`, a chronological 60/20/20 split over
all rows.

## Model selection and baselines

The [archived studies](../artifacts/README.md) record the kernel screening,
direct/residual head comparison, recent-feature diagnostic, and final test
benchmark. Shared settings were selected by mean validation MSE across the
fusion methods and tuning seeds. Reporting seeds 11/22/33 differ from tuning
seeds 101/202/303. The benchmark saves the resolved protocol before testing.

Persistence repeats the latest observed temperature across all leads. The
Ridge baseline flattens the same 96 × 7 historical inputs and fits 24 future
changes from that temperature. It uses training windows only, float64
Cholesky solves, and one BLAS thread. Validation chooses regularization from
`[0.1, 1, 10, 100, 1000]`; the selected alpha is 1000, the grid's upper boundary.
The saved coefficients are evaluated without refitting for the final test.

The comparisons evaluate complete fusion modules. Attention includes an
internal residual, and the variants have different parameter counts.
Mean-plus-latest pooling changes both information retention and capacity.
Three training seeds describe limited training variability, not uncertainty
over independent datasets or statistical significance. One validation period
was reused, and an early smoke run exposed test scores. The
[final report](../artifacts/final-test/README.md) documents these limitations
and the post-evaluation distribution and bias analysis.

## Reproducibility

Each run saves its configuration, data digest, split boundaries, scaler,
environment, training histories, selected checkpoints, predictions, metrics,
and forecast plot. Study runners also record source-file hashes. Historical
source paths are explained in the [artifact index](../artifacts/README.md#historical-source-paths).

Python, NumPy, PyTorch, CUDA, and data-loader randomness are seeded.
Deterministic algorithms are required; the loader uses zero workers and CPU
training uses one thread. Exact results can vary across platforms, devices,
or library versions. Use each artifact's recorded environment for closest
reproduction; training times vary with hardware.

For a CPU-only PyTorch build on Windows or Linux, install PyTorch before the
remaining requirements:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The recorded Python 3.12 Windows CPU environment can be installed with:

```bash
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The lock includes transitive packages and a platform-specific CPU build; wheel
availability varies by platform. On macOS, use the main README's
`requirements.txt` installation. CUDA runs require a compatible PyTorch 2.5.1
build and driver.

For synthetic checkpoint evaluation, use the demo's saved `synthetic.csv` as
`--data`. The evaluator defaults to the checkpoint's recorded evaluation split;
checkpoints without that field default to test. `--split val` or `--split test`
explicitly selects the split.
