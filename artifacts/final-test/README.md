# Frozen ETTh1 test comparison

The validation-selected configuration uses a residual mean-plus-latest head,
kernels 3/7/25, history 96, horizon 24, width 16, AdamW learning rate 0.001,
batch size 64, weight decay 0.0001, at most 30 epochs, patience 5, zero-head
initialization, and validation selection including epoch zero. Reporting seeds
11/22/33 differ from tuning seeds 101/202/303. Ridge coefficients and alpha
1000 were selected on validation and evaluated without refitting.

## Results

Errors are in original units. Neural values are mean ± sample SD over three
training seeds; deterministic baselines have no training-seed SD.

| Method | MSE mean +/- sample SD | MAE mean +/- sample SD | Parameters | MSE reduction vs persistence |
| --- | ---: | ---: | ---: | ---: |
| persistence | 2.8894 | 1.2793 | 0 | 0.00% |
| linear_ridge | 3.4169 | 1.4013 | 16152 | -18.26% |
| average | 3.9176 +/- 0.5259 | 1.4794 +/- 0.1018 | 4792 | -35.59% |
| gating | 3.9155 +/- 0.3134 | 1.4799 +/- 0.0558 | 5880 | -35.51% |
| attention | 3.8445 +/- 0.4463 | 1.4682 +/- 0.0763 | 5880 | -33.06% |

![Test comparison](test_comparison.png)

Persistence has the lowest MSE and MAE. Attention's mean MSE is 1.87% below
averaging and 1.81% below gating, but 33.06% above persistence. It beats averaging
in 3/3 paired seeds and gating in 2/3, using 22.70% more parameters than averaging
and the same count as gating. These results do not establish statistical
significance or justify the neural models over persistence in this setup.

All final neural checkpoints retained trained corrections selected on validation;
their validation advantage did not transfer to test. Paired differences are in
`paired_test_differences.csv`; negative favors attention. Per-lead neural errors
are in `neural_per_lead_metrics.csv`.

## Protocol and limitations

Training rows are [0,8640), validation [8640,11520), and test [11520,14400).
The final 3,020 rows are unused. Errors average 2,857 rolling origins and all
24 leads after inverse scaling. Observed history is available at each origin;
future loads and temperatures are excluded. Scaling uses training rows only.

The original two-epoch smoke run exposed test scores before validation studies.
Later choices used validation only, and `protocol.json` was saved before this
benchmark's test predictions. No subsequent tuning used these final results.
Evidence is limited to one dataset, one horizon, three seeds, and repeated use
of one validation period. Ridge's selected alpha lies at the grid's upper bound.

## Distribution and bias analysis

![Target history](analysis/target_history.png)

Validation OT has mean 15.5780 and SD 4.9740; test OT has mean 4.8499 and SD
3.1482. Neural predictions have positive mean errors of 0.7003–1.1718, compared
with 0.0319 for persistence. These post-evaluation observations are consistent
with distribution shift but do not establish its cause. They did not change
selection or reported results. Full distributions and biases are in `analysis/`.

## Reproduction

After setup and dataset download, evaluate saved models or reproduce the analysis:

```bash
python -m tka.cli.evaluate --checkpoint artifacts/final-test/neural/attention_seed11/checkpoint.pt --data data/ETTh1.csv --split test
python -m tka.cli.linear_baseline evaluate --model artifacts/temporal-diagnostics/linear --data data/ETTh1.csv --split test
python -m tka.cli.describe_results --study artifacts/final-test --output runs/final-description-reproduction
```

Replace method and seed for the other neural models. All nine checkpoints,
prediction arrays, and the Ridge test metrics reproduced exactly in the
recorded environment; see [verification.json](verification.json). Configurations,
histories, data/scaler/environment records, and source hashes are included.
Linear coefficients remain in `../temporal-diagnostics/linear/`.

Retrain the frozen comparison with:

```bash
python -m tka.cli.final_benchmark --output runs/final-test-reproduction
```

See [methodology](../../docs/methodology.md) for architecture and metric details.
