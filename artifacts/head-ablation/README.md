# Controlled comparison of direct and last-value residual forecasts

Completed 2026-11-10 on Windows CPU. **Validation evidence only; no new test
evaluation.** Eighteen runs use three paired seeds: 101, 202, and 303.

## Question and controls

Does adding the most recently observed oil temperature to a learned forecast
change improve the shared forecasting framework? This is separate from testing
which kernel fusion rule works best. The residual output is
`last_observed_OT + predicted_change`, in the standardized target scale.
After inverse scaling, it is the latest temperature plus a change in original units.

Both arms use kernels [3,7,25], context 96, horizon 24, channels 16, batch size
64, learning rate 0.001, weight decay 0.0001, the same causal convolutions and
mean pooling, the same train-only scaler and ETT split, at most 15 epochs, and
patience 4. Each paired seed/fusion uses identical initial weights and data
order. There are no extra learned parameters for the output skip.

Both final linear layers start at zero. Epoch zero is eligible for validation
selection in both arms: the direct model initially predicts the training mean;
the residual model initially equals last-value persistence exactly. A selected
epoch zero therefore means that no learned change was retained. The previous
kernel study used random final-layer initialization and excluded epoch zero;
use this study's direct arm as the matched control when attributing effects.

## Validation results

Values are mean +/- sample standard deviation across three training seeds.
These standard deviations describe training variability, not uncertainty over
new time series. Lower MSE/MAE are better; units are the original OT scale.

| Mode | Fusion | MSE mean +/- SD | MAE mean +/- SD | Parameters | Epoch zero retained | Mean train seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| direct | average | 15.9682 +/- 0.2955 | 3.1380 +/- 0.0465 | 4408 | 0/3 | 14.4 |
| direct | gating | 15.0842 +/- 0.9258 | 3.0968 +/- 0.0976 | 5496 | 0/3 | 17.3 |
| direct | attention | 14.6483 +/- 0.4341 | 3.0383 +/- 0.0588 | 5496 | 0/3 | 38.2 |
| residual | average | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 4408 | 3/3 | 11.4 |
| residual | gating | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 | 15.8 |
| residual | attention | 5.8611 +/- 0.0000 | 1.7930 +/- 0.0000 | 5496 | 3/3 | 27.0 |

Persistence on the same 2,857 validation windows: **MSE 5.8611;
MAE 1.7930**. It has no learned parameters. Baseline scores are
fixed across seeds. Timing includes validation during training and depends on
early stopping; it is not an inference-latency benchmark.

![Validation comparison](validation_comparison.png)

## Paired comparisons and interpretation

The following differences are residual MSE minus direct MSE for matching seeds;
negative values favor the residual output.

| Fusion | Mean paired difference +/- sample SD | Seeds residual better |
| --- | ---: | ---: |
| attention | -8.7872 +/- 0.4341 | 3/3 |
| average | -10.1070 +/- 0.2955 | 3/3 |
| gating | -9.2230 +/- 0.9258 | 3/3 |

The prespecified mean-MSE rule across methods and seeds selects shared output
mode **residual**. A lowest-mean residual method is **average**
with validation MSE 5.8611, equal to persistence; ties are not a method win.
There were 9/9 residual
runs retaining epoch zero. Inspect `validation_results.csv` for each selected
epoch and `paired_fusion_differences.csv` for attention-minus-average and
attention-minus-gating differences on matching seeds.

All nine residual runs selected epoch zero. Their selected models are exactly persistence: the lower error relative to the direct controls comes from the last-value shortcut, not a retained learned correction. There is no measured fusion advantage in this residual study.

The next diagnostic is to preserve more recent temporal information in the
shared prediction head and compare it with a simple linear autoregressive
baseline on validation data. Mean pooling may discard useful timing information;
this is a hypothesis to test, not an established explanation. Keep the fusion
comparison controlled and finish this diagnostic before final test evaluation.

Three seeds and repeated use of one validation period do not establish
statistical significance or final generalization. Check whether any advantage
of attention is consistent and practically large enough to justify complexity;
do not select it solely because it is the proposed method. The initial
two-epoch starter smoke run previously exposed test metrics, as documented in
the experiment plan. This study performs no test evaluation.

## Reproduce or evaluate without training

After the root README setup and dataset download:

```powershell
python sweep.py --base-config configs/head-ablation-base.json --search configs/head-ablation-search.json --output runs/head-ablation-reproduction
```

Evaluate an archived residual checkpoint using its saved config and scaler:

```powershell
python evaluate.py --checkpoint artifacts/head-ablation/residual/average_seed101/checkpoint.pt --data data/ETTh1.csv --split val
```

Replace the mode, method, and seed to evaluate the other models. All 18
checkpoints and saved prediction arrays were independently checked and exactly
reproduced their recorded metrics; `verification.json` records the checks.
All six scientific tests pass, including exact persistence initialization and
validation-only evaluation. The old synthetic checkpoint also still reproduces
its original metrics. Source hashes, configs, histories, predictions, dataset
digest, scaler, and environment are archived alongside the checkpoints.

`selected_config.json` restores the proposed final 30-epoch budget, patience 5,
and seeds 11/22/33. These final test runs have not been executed. Review this
validation evidence and freeze the protocol before evaluating the test set.
