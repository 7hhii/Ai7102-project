# Initial ETTh1 validation screening

Completed 2026-11-10 on Windows CPU with the pinned Python environment.
This is an initial single-seed settings comparison, not the final test study.

## Protocol

- Public ETTh1 CSV: 17,420 rows; source revision and digest are recorded in each
  setting's `dataset.json` and the repository's downloader.
- Training targets: rows [0, 8640); validation targets: [8640, 11520).
  The standard ETT test interval is [11520, 14400); the tail is unused.
- Seven historical features, 96-hour context, 24-hour oil-temperature forecast.
  There are 8,521 training windows and 2,857 validation windows.
- Three prespecified kernel sets times three fusion methods, seed 101, at most
  15 epochs, patience 4, channels 16, batch size 64, AdamW learning rate 0.001.
- Scaling uses training rows only. Metrics below use original temperature units,
  equally weighting every forecast origin and lead. Lower values are better.
- Validation selects epochs and settings. No test evaluation was performed by
  this sweep. The earlier starter smoke run did print test metrics: disclose
  this prior exposure rather than claiming the test data were never seen.

## Results

| Kernels | Fusion | Validation MSE | Validation MAE | Parameters | Epochs run / selected | Training seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| k3-7-25 | average | 20.6603 | 3.5173 | 4408 | 5 / 1 | 10.7 |
| k3-7-25 | gating | 14.6474 | 3.0803 | 5496 | 6 / 2 | 21.9 |
| k3-7-25 | attention | 12.3947 | 2.8296 | 5496 | 6 / 2 | 38.9 |
| k3-7-49 | average | 18.3980 | 3.2890 | 7096 | 7 / 3 | 20.7 |
| k3-7-49 | gating | 14.7790 | 3.0441 | 8184 | 10 / 6 | 39.1 |
| k3-7-49 | attention | 17.0265 | 3.2736 | 8184 | 6 / 2 | 39.9 |
| k3-13-25 | average | 15.9557 | 3.1616 | 5080 | 5 / 1 | 14.9 |
| k3-13-25 | gating | 19.0238 | 3.4286 | 6168 | 5 / 1 | 19.5 |
| k3-13-25 | attention | 17.4903 | 3.3288 | 6168 | 5 / 1 | 33.3 |

Last-value persistence: **MSE 5.8611; MAE 1.7930**.
It uses the same validation windows and has no trained parameters.

![Validation comparison](validation_comparison.png)

## Interpretation and next step

Every trained variant had higher validation MSE than persistence. Attention's
ranking changes with the kernel set, so this pass does not support a general
claim that attention is the best fusion method. Mean validation MSE across all
three methods selects shared setting **k3-7-25** under
the prespecified rule. It is a preliminary candidate, not an established optimum.

One seed gives no estimate of run-to-run variation. The zero standard-deviation
fields in the CSV are placeholders for the single run, not evidence of certainty.
Gating and attention have equal parameter counts within each kernel set; average
fusion has fewer parameters. Timing includes validation during training and
varies with the number of epochs and hardware.

Next inspect the saved training/validation curves and improve or ablate the
shared forecasting backbone using validation data. For example, a shared
last-observed-temperature residual or a head that preserves more recent temporal
information could be tested. These are hypotheses, not demonstrated fixes.
Keep the same backbone and tuning budget for all fusion variants. Then confirm
settings across several validation seeds before freezing a final protocol and
reporting test MSE/MAE for seeds 11, 22, and 33. An honest null result is valid.

## Reproduce

After the root README setup and one-time dataset download:

```powershell
python sweep.py --output runs/kernel-search-reproduction
```

It produces the same configurations, scores, checkpoints, and selection using
the recorded CPU environment. Training times may differ. All nine supplied
checkpoints were independently re-evaluated and exactly matched their saved
metrics; `verification.json` records those checks. The five scientific tests pass.

Evaluate one archived model without training:

```powershell
python evaluate.py --checkpoint artifacts/kernel-search/k3-7-25/attention_seed101/checkpoint.pt --data data/ETTh1.csv --split val
```

Replace the kernel folder and method name to evaluate any other run. Each model
folder contains `checkpoint.pt`, `history.csv`, `metrics.json`, and
`predictions.npz`; each setting folder contains config, data/scaler/environment
metadata, baseline predictions, summaries, and a first-window plot. Root study
files contain the search definition, source hashes, selection, shared candidate
configuration for later repeated-seed training, and the complete metric tables.
No final test result is claimed here.
