# Recent-feature head and linear baseline diagnostic

Validation only: nine new neural runs, nine verified reused controls, and a
deterministic Ridge baseline selected from five regularization values.
All use 96-hour history, the same seven features, 24-hour forecasts, the same
train-only scaling and ETT split, and 2,857 rolling validation windows.

## Results

Neural values are mean +/- sample standard deviation across seeds 101/202/303.

| Pooling | Fusion | Validation MSE | Validation MAE | Parameters | Epoch zero retained |
| --- | --- | ---: | ---: | ---: | ---: |
| mean | average | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 4408 | 3/3 |
| mean | gating | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 |
| mean | attention | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 |
| mean_last | average | 5.2802 +/- 0.1982 | 1.6930 +/- 0.0505 | 4792 | 0/3 |
| mean_last | gating | 5.3966 +/- 0.1563 | 1.7149 +/- 0.0402 | 5880 | 0/3 |
| mean_last | attention | 5.3046 +/- 0.0597 | 1.6977 +/- 0.0169 | 5880 | 0/3 |

Persistence: **MSE 5.8611; MAE 1.7930**.
Selected linear Ridge: **MSE 5.5012; MAE 1.7033**,
alpha 1000, 16152 coefficients/intercepts.
The linear model is deterministic; training-seed variability is not applicable.
All alpha trials are in `linear/alpha_search.csv`.

![Comparison](comparison.png)

## Controls and limitations

The new head concatenates the historical mean of fused features with the most
recent fused feature vector. It adds 384 weights to each neural model; this
comparison changes available information and capacity together. It does not
isolate information retention at an equal parameter count. Convolution widths
3/7/25, channels 16, training settings, residual output, zero-head initialization,
epoch-zero selection, maximum 15 epochs and patience 4 are fixed.

The mean-pooled controls are reused from `artifacts/head-ablation/residual`
(source commit `0c3c612017742fd074900eb1c77ea7aa82e24d40`). Shared configurations
and device match exactly and all nine checkpoints were re-evaluated before
reuse. The last study's direct-temperature controls are not used here.
Body initialization is unchanged by the new head; temporal pooling defaults to
the old mean for legacy checkpoints.

The linear model fits regularized changes from the latest temperature using
all 96 x 7 historical inputs flattened in time-major order. It fits training
windows only and selects alpha from the prespecified grid using validation MSE.
It uses float64 Cholesky solves with one BLAS thread, saves numeric coefficients,
and uses the same target scaling and rolling-origin metric definition as the
neural models. Its parameter count differs from the neural models.

Of the nine new neural runs, 9 retained trained checkpoints and 9
beat persistence on validation MSE. Read `neural_results.csv` for each selected
epoch and `paired_head_differences.csv` for matched-seed changes. Negative paired
differences favor the new head. Three seeds and repeated use of one validation
period do not establish statistical significance or final generalization.
Report attention's result alongside averaging, gating, and both baselines even
when another method is better. Epoch-zero predictions are persistence, not
learned gains. The earlier starter smoke run exposed test scores; this study
performs no test evaluation.

## Reproduce

After the root README setup and dataset download:

```powershell
python diagnostics.py --output runs/temporal-diagnostics-reproduction
```

Evaluate an archived new-head model without training:

```powershell
python evaluate.py --checkpoint artifacts/temporal-diagnostics/mean_last/attention_seed101/checkpoint.pt --data data/ETTh1.csv --split val
python linear_baseline.py evaluate --model artifacts/temporal-diagnostics/linear --data data/ETTh1.csv --split val
```

Replace method and seed for the other new models. Reused controls remain in
their original artifact directory. `verification.json` records exact checkpoint,
prediction-array, and linear-coefficient rechecks. Configurations, histories,
predictions, scaler, dataset digest, source hashes, and environments are saved.
The study has not selected or evaluated a final test model.
