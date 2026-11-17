# Recent-feature head and Ridge diagnostic

Validation comparison of nine new neural runs, nine reused controls, and a
deterministic Ridge baseline. All use 96-hour history, seven features, 24-hour
forecasts, training-only scaling, and 2,857 rolling validation windows.

## Results

Neural values are mean ± sample SD over seeds 101/202/303, in original units.

| Pooling | Fusion | Validation MSE | Validation MAE | Parameters | Epoch zero retained |
| --- | --- | ---: | ---: | ---: | ---: |
| mean | average | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 4408 | 3/3 |
| mean | gating | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 |
| mean | attention | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 |
| mean_last | average | 5.2802 +/- 0.1982 | 1.6930 +/- 0.0505 | 4792 | 0/3 |
| mean_last | gating | 5.3966 +/- 0.1563 | 1.7149 +/- 0.0402 | 5880 | 0/3 |
| mean_last | attention | 5.3046 +/- 0.0597 | 1.6977 +/- 0.0169 | 5880 | 0/3 |

Persistence: **MSE 5.8611; MAE 1.7930**. Selected Ridge: **MSE 5.5012;
MAE 1.7033**, alpha 1000, 16,152 coefficients/intercepts. Ridge is deterministic;
alpha trials are in `linear/alpha_search.csv`.

![Comparison](comparison.png)

All nine new neural models retained learned corrections and beat persistence
on validation MSE. Selected epochs are in `neural_results.csv`; matched-seed
changes are in `paired_head_differences.csv`, where negative favors the new head.

## Controls and limitations

Mean-plus-latest pooling adds 384 weights, changing both retained information
and capacity. Kernels 3/7/25, width 16, residual output, zero-head initialization,
epoch-zero selection, the 15-epoch limit, and patience 4 match the controls.
The mean-pooled controls come from `../head-ablation/residual/`, source commit
`0c3c612017742fd074900eb1c77ea7aa82e24d40`. Configurations and device match;
all nine control checkpoints were re-evaluated before reuse.

Ridge fits future changes from flattened historical inputs, using training
windows only, float64 Cholesky solves, and one BLAS thread. Validation selects
alpha from `[0.1, 1, 10, 100, 1000]`; parameter counts differ from the neural
models. This study evaluated validation only. Three seeds, repeated validation,
and prior smoke-test exposure limit generalization claims. The
[final test report](../final-test/README.md) contains the subsequent test results.

## Reproduction

```bash
python -m tka.cli.diagnostics --output runs/temporal-diagnostics-reproduction
python -m tka.cli.evaluate --checkpoint artifacts/temporal-diagnostics/mean_last/attention_seed101/checkpoint.pt --data data/ETTh1.csv --split val
python -m tka.cli.linear_baseline evaluate --model artifacts/temporal-diagnostics/linear --data data/ETTh1.csv --split val
```

[verification.json](verification.json) records exact neural checkpoint,
prediction-array, and Ridge coefficient checks. Reused controls remain in the
head-ablation directory. Configurations, histories, predictions, scaler, data
digest, source hashes, and environments are saved with the study.
