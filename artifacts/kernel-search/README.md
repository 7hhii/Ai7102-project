# ETTh1 kernel screening

Nine validation runs completed on Windows CPU on 2026-11-10.

## Protocol

Three kernel sets and three fusion methods use seed 101, 96-hour history,
24-hour forecasts, seven input features, 16 channels, batch size 64, AdamW
learning rate 0.001, at most 15 epochs, and patience 4. Scaling uses training
rows only. The ETT split supplies 8,521 training and 2,857 validation windows;
validation selects checkpoints and a shared kernel set. See the
[methodology](../../docs/methodology.md) for splits, metrics, and data provenance.

## Results

Errors use original temperature units; lower is better.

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

Persistence: **MSE 5.8611; MAE 1.7930**, on the same validation windows.

![Validation comparison](validation_comparison.png)

Every trained variant lost to persistence. Mean MSE across methods selected
**k3-7-25**; attention's ranking varied across kernel sets. One seed provides
no estimate of training variability: zero SD fields in the CSV indicate a
single run. Gating and attention have equal parameter counts; averaging has
fewer. Timings include validation and depend on hardware and early stopping.

This sweep evaluated validation only. An earlier smoke run had exposed test
scores. The [head ablation](../head-ablation/README.md) followed this study.

## Reproduction

After the root README setup and dataset download:

```bash
python -m tka.cli.sweep --base-config artifacts/kernel-search/base_config.json --output runs/kernel-search-reproduction
python -m tka.cli.evaluate --checkpoint artifacts/kernel-search/k3-7-25/attention_seed101/checkpoint.pt --data data/ETTh1.csv --split val
```

Replace the kernel folder and method to evaluate other runs.
[verification.json](verification.json) records exact metric rechecks of all
nine checkpoints in the recorded environment. Each run includes weights,
history, and metrics. The sweep command regenerates the per-model validation
forecasts. Setting directories hold data, scaler, configuration, and environment
records. Study-level files include selection,
source hashes, and the complete validation tables.
