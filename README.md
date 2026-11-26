# Does attention across kernel widths improve oil-temperature forecasts?

This AI7102 experiment uses the previous 96 hours of electrical load and oil-temperature measurements to forecast a power transformer’s oil temperature over the next 24 hours. It compares three ways of combining short- and long-range convolution features on ETTh1. All three neural models beat persistence and multivariate Ridge on the calendar test period. The choice of fusion method made a much smaller difference.

## Calendar test results

<!-- calendar-test-table:start -->

| Comparison | Method | Learning rate | Parameters | Test MSE | Test MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Primary | Persistence | — | 0 | 4.0060 | 1.4736 |
| Primary | Ridge | — | 16,152 | 3.6142 | 1.3853 |
| Primary | Averaging | 0.001 | 4,792 | 3.1421 ± 0.0575 | 1.2644 ± 0.0128 |
| Primary | Gating | 0.001 | 5,880 | 3.1403 ± 0.0536 | 1.2661 ± 0.0078 |
| Primary | Attention | 0.001 | 5,880 | 3.1593 ± 0.0848 | 1.2697 ± 0.0166 |
| Secondary | Attention | 0.0005 | 5,880 | 3.1289 ± 0.0339 | 1.2646 ± 0.0066 |

<!-- calendar-test-table:end -->

Lower is better. MSE uses squared temperature units and MAE uses temperature units. Neural results are the mean ± sample standard deviation of scores from three matched training seeds (11, 22, and 33). [Per-seed test scores](artifacts/calendar/test_per_seed.csv) · [Validation scores](artifacts/calendar/validation_per_seed.csv)

At the shared learning rate of 0.001, all three models reduced MSE by 21.1–21.6% relative to persistence. Gating had the lowest mean MSE, just 0.055% below averaging. Averaging had the lowest MAE and used 1,088 fewer parameters. Attention led on validation and placed third on test. Its relative performance also varied by forecast hour. It had the lowest neural MSE over hours 7–12 as a group, while gating led over hours 19–24. [Per-hour scores](artifacts/calendar/test_per_lead.csv)

![Test MSE for each forecast hour, alongside the differences from averaging](artifacts/calendar/test_mse_by_lead.png)

## What the models compare

Each model passes the six load measurements and oil temperature through three causal convolutions with widths of 3, 7, and 25 hours. At each historical timestep, **averaging** gives the three kernels equal weight, **gating** learns weights for each feature channel, and **attention** computes self-attention among the three kernel features at that timestep. The shared forecast head combines the temporal mean and the most recent feature vector to predict 24 temperature changes. [Model implementation](tka/model.py)

![The shared convolution bank, three alternative fusion modules, and forecast head](artifacts/calendar/architecture.png)

**Persistence** repeats the last observed temperature at every forecast hour. **Ridge** fits a linear model to the same 96 × 7 input history and predicts 24 changes from that temperature. Validation selected its regularization strength of 1,000. [Ridge validation grid](artifacts/calendar/validation_ridge_grid.csv)

## Data and evaluation

| Split | Target dates, inclusive | Hourly observations | Complete 24-hour forecasts |
| --- | --- | ---: | ---: |
| Training | Jul 1, 2016 – Oct 24, 2017 | 11,544 | 11,425 |
| Validation | Oct 25, 2017 – Feb 21, 2018 | 2,880 | 2,857 |
| Test | Feb 22, 2018 – Jun 26, 2018 | 2,996 | 2,973 |

Scaling uses training observations only. At each forecast origin the model can use all 96 preceding observed hours, and its entire 24-hour target must fall inside the assigned split. Consecutive test forecasts therefore overlap. The test dates had been examined in earlier experiments, so the comparison is retrospective. The variation across seeds describes training variability on this one dataset and horizon. [Evaluation protocol](artifacts/calendar/protocol.json)

The neural models train on the full predicted change. For checkpoint selection and inference, the forecast is the latest temperature plus **0.5 × the predicted change**. The fixed weight came from an earlier validation study. Early stopping selects the lowest validation MSE under that same rule, with epoch zero eligible as persistence. [Primary configuration](configs/forecast.json) · [Checkpoint-selection comparison](artifacts/calendar/checkpoint_selection_before_after.csv)

## What the attention checks showed

- **Learned kernel weights.** Replacing attention’s learned weights with uniform weights while retaining its value and output projections increased mean development-fold MSE by 0.50% and reduced confirmation MSE by 0.32%. The direction changed across periods, which limits the evidence for a consistent benefit from learning the weights. [Development scores](artifacts/calendar/sensitivity/kernel_weight_development.csv) · [Confirmation scores](artifacts/calendar/sensitivity/kernel_weight_confirmation.csv)
- **Learning rate.** Attention at 0.0005 improved development-fold MSE by 0.33%, below the prespecified 1% adoption threshold. In the secondary test comparison it improved MSE by 0.97% against attention at 0.001. Two seeds improved and one worsened. Averaging and gating used 0.001 throughout the primary and secondary test comparisons. [Learning-rate sweep](artifacts/calendar/sensitivity/learning_rate_development.csv) · [Secondary configuration](configs/forecast-attention-lr0005.json)

## Reproduce the experiment

Run from the repository root with Python 3.12. A CPU is sufficient. For a fresh Conda environment, run the commands below. If the project environment already exists, start with `conda activate ai7102-project`.

```bash
conda create -n ai7102-project python=3.12
conda activate ai7102-project
python -m pip install -r requirements.txt
```

Download the data once. The downloader verifies the pinned ETTh1 file’s SHA-256 digest, schema, and hourly timestamps. Then run the benchmark in a fresh output directory.

```bash
python -m tka.cli.download_data
python -m tka.cli.calendar_benchmark --output runs/calendar-benchmark
```

The benchmark fits Ridge and 12 neural runs, verifies that every method uses identical test origins and targets, and writes the tables and figures to `runs/calendar-benchmark/report/`. The following commands evaluate one saved checkpoint and run the pipeline tests.

```bash
python -m tka.cli.evaluate --checkpoint runs/calendar-benchmark/primary/attention_seed11/checkpoint.pt --split test
python -m unittest discover -s tests -v
```

## Where to find things

| Location | Contents |
| --- | --- |
| [Model](tka/model.py), [data pipeline](tka/data.py), [training loop](tka/experiment.py) | Fusion modules, chronological windows, training and checkpoint selection |
| [Configurations](configs/) and [calendar benchmark](tka/cli/calendar_benchmark.py) | Experiment settings and the entry point for reproduction |
| [Calendar results](artifacts/calendar/) | Published scores, figures, validation studies, and protocol |
| [Historical Informer-split benchmark](artifacts/final-test/protocol.json) | Earlier experiment on different dates. Persistence won the raw comparison. Applying the fixed 0.5 correction brought all three historical neural means below persistence. [Calibration scores](artifacts/forecast-calibration/comparison.csv) |

The dataset comes from [ETDataset](https://github.com/zhouhaoyi/ETDataset). The gating and attention implementations draw on [Selective Kernel Networks](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Selective_Kernel_Networks_CVPR_2019_paper.html) and [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
