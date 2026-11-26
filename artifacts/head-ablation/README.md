# Direct versus residual forecasts

Eighteen validation runs completed on Windows CPU on 2026-11-10, using paired
seeds 101, 202, and 303.

## Controls

The residual model predicts `last_observed_OT + predicted_change`; the direct
model predicts temperature. Both use kernels 3/7/25, context 96, horizon 24,
16 channels, temporal mean pooling, batch size 64, learning rate 0.001, weight
decay 0.0001, at most 15 epochs, and patience 4. Data, training-only scaling,
initial weights, and batch order match within each seed/fusion pair.

Both heads start at zero and may select epoch zero by validation MSE. At
initialization, direct forecasts equal the training mean and residual forecasts
equal persistence. The output skip adds no parameters. The earlier kernel
screening used random heads and excluded epoch zero, so its direct models are
not matched controls for this comparison.

## Results

Errors are in original units; values are mean ± sample SD over three seeds.

| Mode | Fusion | MSE mean +/- SD | MAE mean +/- SD | Parameters | Epoch zero retained | Mean train seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| direct | average | 15.9682 +/- 0.2955 | 3.1380 +/- 0.0465 | 4408 | 0/3 | 14.4 |
| direct | gating | 15.0842 +/- 0.9258 | 3.0968 +/- 0.0976 | 5496 | 0/3 | 17.3 |
| direct | attention | 14.6483 +/- 0.4341 | 3.0383 +/- 0.0588 | 5496 | 0/3 | 38.2 |
| residual | average | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 4408 | 3/3 | 11.4 |
| residual | gating | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 | 15.8 |
| residual | attention | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 | 27.0 |

Persistence on the same 2,857 validation windows: **MSE 5.8611; MAE 1.7930**.
Timings include validation and are not inference-latency measurements.

![Validation comparison](validation_comparison.png)

Paired differences are residual MSE minus direct MSE; negative favors residual:

| Fusion | Mean paired difference +/- sample SD | Seeds residual better |
| --- | ---: | ---: |
| attention | -8.7872 +/- 0.4341 | 3/3 |
| average | -10.1070 +/- 0.2955 | 3/3 |
| gating | -9.2230 +/- 0.9258 | 3/3 |

The shared selection rule chose **residual**. All nine residual models selected
epoch zero and exactly reproduce persistence. Their advantage over direct
models comes from the last-value skip; no learned correction or fusion
advantage was retained. Averaging's tied score is not a method win.

This study evaluated validation only. Three seeds and repeated use of one
validation period limit generalization claims; an earlier smoke run had
exposed test scores. The [temporal diagnostic](../temporal-diagnostics/README.md)
subsequently tested a head retaining recent features.

## Reproduction

```bash
python -m tka.cli.sweep --base-config artifacts/head-ablation/base_config.json --search configs/head-ablation-search.json --output runs/head-ablation-reproduction
python -m tka.cli.evaluate --checkpoint artifacts/head-ablation/residual/average_seed101/checkpoint.pt --data data/ETTh1.csv --split val
```

Replace mode, method, and seed for other checkpoints.
[verification.json](verification.json) records exact checks of all 18
checkpoints and their forecasts in the original run. Selected epochs and paired comparisons are
in `validation_results.csv`, `paired_mode_differences.csv`, and
`paired_fusion_differences.csv`. The sweep command regenerates the per-model
forecasts. All nine residual runs predicted the values in
`residual/persistence_predictions.npz`. Configurations, histories, scalers,
data digests, environments, and source hashes are archived.
`selected_config.json` restores the 30-epoch, patience-5 budget and reporting
seeds 11/22/33. The [final test](../final-test/README.md) uses the later
mean-plus-latest head.
