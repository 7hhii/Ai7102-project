# Frozen ETTh1 test comparison

The shared configuration was fixed using validation evidence before this test
benchmark. All three fusion methods use the same residual mean-plus-latest head,
kernels 3/7/25, history 96, horizon 24, width 16, AdamW learning rate 0.001,
batch size 64, weight decay 0.0001, up to 30 epochs, patience 5, zero-head
initialization and validation selection including epoch zero. Reporting seeds
11/22/33 differ from tuning seeds 101/202/303. The linear model was not refit:
its alpha 1000 and coefficients were selected using validation.

## Test results

| Method | MSE mean +/- sample SD | MAE mean +/- sample SD | Parameters | MSE reduction vs persistence |
| --- | ---: | ---: | ---: | ---: |
| persistence | 2.8894 | 1.2793 | 0 | 0.00% |
| linear_ridge | 3.4169 | 1.4013 | 16152 | -18.26% |
| average | 3.9176 +/- 0.5259 | 1.4794 +/- 0.1018 | 4792 | -35.59% |
| gating | 3.9155 +/- 0.3134 | 1.4799 +/- 0.0558 | 5880 | -35.51% |
| attention | 3.8445 +/- 0.4463 | 1.4682 +/- 0.0763 | 5880 | -33.06% |

![Test comparison](test_comparison.png)

Baseline scores are deterministic; no training-seed SD is assigned to them.
Neural SD reflects only three training runs, not uncertainty over independent
datasets. Negative reductions mean worse MSE than persistence. Use
`paired_test_differences.csv` for attention-minus-average and attention-minus-
gating comparisons on matching seeds; negative differences favor attention.
Parameter counts and modest seed counts should inform the interpretation.
No statistical significance is claimed from these summaries.

Test targets are rows [11520,14400), with 2,857 rolling windows and 24 leads
equally weighted after inverse scaling. Historical observed values are available
at each forecast origin; no future loads or temperatures enter the inputs.
Normalization is fit on training rows [0,8640) only. Validation [8640,11520)
selects epochs. The unused final 3,020 rows are not part of this protocol.

## Interpretation

Persistence has the lowest test MSE and MAE among all tested methods. Attention
has the lowest neural mean MSE: 1.87% below averaging and
1.81% below gating, but 33.06% above persistence.
Attention beat averaging in 3/3
paired seeds and gating in 2/3.
It uses 22.70% more parameters than averaging and the same number as
gating. These modest seed counts and mixed paired results do not establish
statistical significance or a robust advantage over gating. The results do
not justify the neural fusion models over persistence in this 24-hour setup.
This is a bounded negative finding, not evidence that kernel attention can
never help on another horizon, architecture, or dataset.

The improved head did beat persistence during validation, and all final neural
models retained trained corrections selected by validation. Test performance
did not preserve that advantage. Selecting epoch zero or changing settings
using the final test errors would invalidate this frozen comparison, so the
reported trained checkpoints and their original scores are retained.

## Post-evaluation description of the performance gap

![Target history](analysis/target_history.png)

Validation OT has mean 15.5780 and standard
deviation 4.9740; test OT has mean
4.8499 and standard deviation
3.1482. Final neural predictions have positive
mean errors from 0.7003 to 1.1718, whereas
persistence has mean error 0.0319.
These descriptive differences are consistent with a possible distribution-shift
explanation, but do not establish its cause. This analysis was performed after
evaluation and did not change model selection or any reported result.

The CSVs in `analysis/` contain the complete split distributions and per-run
prediction biases. Reproduce the description with:

```powershell
python describe_results.py --study artifacts/final-test --output runs/final-description-reproduction
```

Further work could use several chronological validation folds and retain a
fresh evaluation period for any new design changes. Do not keep optimizing
against these reported test scores. The immediate next deliverable is the
course report documenting the hypothesis, controlled studies, frozen results,
baseline strength, generalization gap, and limitations.

## Transparency and limits

The original two-epoch smoke test printed test scores before the subsequent
validation studies; the test period was not completely unseen. Later kernel,
head and alpha choices used validation only. `protocol.json` was saved before
this benchmark's first test prediction. No hyperparameters are changed in
response to these final test results. This is one dataset and one horizon,
with repeated use of one validation period and limited search budgets.
The Ridge alpha grid ended at its selected upper boundary; it is a limited tuned baseline, not a claim of exhaustive linear-model optimization.

## Reproduction

After setup and dataset download, evaluate without training:

```powershell
python evaluate.py --checkpoint artifacts/final-test/neural/attention_seed11/checkpoint.pt --data data/ETTh1.csv --split test
python linear_baseline.py evaluate --model artifacts/temporal-diagnostics/linear --data data/ETTh1.csv --split test
```

Replace method and seed to check the other eight neural models. All nine
checkpoints, their stored prediction arrays, and the linear test metrics were
independently re-evaluated and reproduced exactly; see `verification.json`.
Configs, seed-level results, validation/training histories, best epochs, data
hashes, scalers, environments, and source-file hashes are supplied. The neural
per-lead table contains all 24 lead errors for every seed and fusion method.
The selected linear coefficient files remain in the diagnostic artifact folder.

To retrain the complete frozen comparison in the recorded CPU environment:

```powershell
python final_benchmark.py --output runs/final-test-reproduction
```

Review the validation study and `configs/final-frozen.json` for configuration
selection. Training times and platform metadata can differ across machines.
