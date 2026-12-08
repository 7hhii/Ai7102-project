# Does attention across kernel widths improve oil-temperature forecasts?

This AI7102 experiment forecasts a power transformer's hourly oil temperature on ETTh1 using the previous 144 hours of oil temperature and six electrical load measurements. The primary task predicts each of the next 24 hours. A 96-hour forecast tests whether the result holds further ahead. A separate model is trained for each horizon, using the same three convolution widths and the same six-day daily-average forecast head.

A 3-hour convolution can respond to a recent load change, while a 25-hour convolution also sees the preceding daily cycle. To test whether learning to weight these timescales helps, the experiment compares learned attention with a separately trained version of the same model that gives all three widths equal weight.

## Running the Demo

From the repository root, run the following with Python 3.12. If the project environment is already set up, only the second command is needed.

```bash
python -m pip install -r requirements.txt
python demo.py
```

The demo runs on CPU with the [first 30 days of ETTh1](examples/ETTh1-sample.csv) bundled in the repository. It uses the first 18 days for training, the next six for validation, and the last six for testing. It fits all seven methods for the 24-hour forecast, using one seed and three training epochs for the neural models. The terminal displays sample holdout MSE and MAE. Open `runs/demo/forecast.png` for the first holdout forecast or `runs/demo/metrics.csv` for the scores. Rerunning the command refreshes both files. The published results below use the full calendar benchmark.

## Results

<!-- calendar-test-table:start -->

| Method | 24h MSE | 24h MAE | 96h MSE | 96h MAE |
| --- | ---: | ---: | ---: | ---: |
| Learned attention | 3.5267 | 1.3923 | 8.2274 | 2.2096 |
| Uniform attention | 3.5370 | 1.3937 | 8.2354 | 2.2119 |
| Plain kernel averaging | 3.5329 | 1.3935 | 8.1678 | 2.2003 |
| Gating | 3.5196 | 1.3915 | 8.1713 | 2.2006 |
| Persistence | 4.0060 | 1.4736 | 10.0083 | 2.4141 |
| Fixed daily blend | 3.6740 | 1.4545 | 8.1144 | 2.2386 |
| Ridge regression | 3.5706 | 1.3852 | 7.6861 | 2.1451 |

<!-- calendar-test-table:end -->

Lower is better. MSE is the primary metric, in squared temperature units. MAE is in temperature units. Each score covers all forecast hours at all eligible origins. Neural scores are means over three matched training seeds. [Scores and seed standard deviations](artifacts/calendar/test_summary.csv) · [Per-seed scores](artifacts/calendar/test_per_seed.csv) · [Per-hour scores](artifacts/calendar/test_per_lead.csv)

At 24 hours, learned and uniform attention reduced MSE by 11.96% and 11.71% relative to persistence. Uniform attention's holdout MSE was 0.29% higher than learned attention's. Uniform led on the February and autumn development folds and learned attention led in June. Mean MSE across folds was 6.0125 for uniform and 6.0130 for learned. The benchmark shows little consistent gain from learning the kernel weights on this transformer. [Development-fold scores](artifacts/calendar/development_per_seed.csv)

Gating had the lowest 24-hour MSE, while Ridge had the lowest 24-hour MAE. At 96 hours, Ridge led on both metrics. The fixed daily blend also beat all four neural models on 96-hour MSE, showing the value of a simple daily temperature profile at that horizon. [Supplementary 48- and 72-hour scores](artifacts/calendar/sensitivity/other_horizons.csv)

An earlier model using a 96-hour lookback and a residual forecast head achieved 3.1593 MSE for 24-hour attention, compared with 3.5267 here. The six-day daily profile lets this benchmark test the same attention mechanism at both horizons. [Earlier residual-head comparison](https://github.com/7hhii/Ai7102-project/blob/3a43ea8022149b7af392878693adcfd1ef94b812/artifacts/calendar/test_summary.csv)

## What the models compare

At each of the 144 observed hours, causal convolutions of widths 3, 7 and 25 produce one 16-channel vector apiece. The four neural models combine those vectors differently. [Model implementation](tka/model.py)

- **Learned attention** computes a 3 × 3 matrix at each observed hour. Each kernel's query scores all three keys, and its row of weights sums to one. Those weights mix the three value vectors. The model projects each mixture, adds it to the corresponding kernel's original vector, then averages the three outputs.
- **Uniform attention** fixes every entry of that matrix to one third. Its value and output projections still learn during training, so this comparison isolates the contribution of the learned attention weights.
- **Plain averaging** takes the mean of the three original vectors directly.
- **Gating** learns a separate distribution over the three kernels for each feature channel. It has the same parameter count as learned attention.

After combining kernels, all four models use the mean feature vector across the 144 hours and the vector from the latest hour to predict one blend weight per forecast lead. For a noon forecast, the daily reference is the mean oil temperature at noon on the six observed days. The 96-hour model reuses that reference at each future noon and can choose a different weight for each day. At evaluation, the fixed 0.5 correction caps the forecast's move from the latest reading at halfway toward the reference. [Configuration](configs/forecast.json)

**Persistence** repeats the latest oil temperature. The **fixed daily blend** uses the same daily reference as the neural models, with one weight shared across all origins and leads. Validation selected 0.315 for the 24-hour model and 0.500 for the 96-hour model. **Ridge regression** uses the flattened 144 × 7 observed inputs to predict a change from the latest reading at each lead. [Evaluation protocol](artifacts/calendar/protocol.json) · [Ridge validation grid](artifacts/calendar/validation_ridge_grid.csv)

## Data and evaluation

Training data span July 1, 2016 through October 24, 2017. The first 144 hours supply the input history for the first training target on July 7, 2016 at 00:00. Validation runs from October 25, 2017 through February 21, 2018. The February 22 through June 26, 2018 holdout contains 2,996 hourly observations, yielding 2,973 complete 24-hour forecasts and 2,901 complete 96-hour forecasts. For the first holdout forecast, the last input is February 21 at 23:00. The model predicts all 24 temperatures for February 22 in one pass. Once the midnight reading arrives, the history and forecast both advance by one hour. Consecutive forecasts therefore overlap, and each scored target window fits entirely within its split. [Evaluation protocol](artifacts/calendar/protocol.json)

The scaler and model parameters are fitted on training data. Validation MSE selects the checkpoint (including epoch zero, which predicts persistence), the fixed blend weight and the Ridge penalty. Each neural method uses a learning rate of 0.001 and seeds 11, 22 and 33. The 24-hour development check uses three expanding training periods, each followed by 28 days for checkpoint selection and 28 separate days for scoring, with matched seeds 101, 202 and 303. [Validation scores](artifacts/calendar/validation_per_seed.csv)

## Repository structure

| Path | Purpose |
| --- | --- |
| [demo.py](demo.py) and [examples/](examples/) | Run the grader demo on the bundled ETTh1 sample. |
| [configs/forecast.json](configs/forecast.json) | Defines the lookback, kernel widths, training settings, and seeds. |
| [tka/](tka/) | Contains the data pipeline, forecasting models, and training loop. The full benchmark runs from [calendar_benchmark.py](tka/cli/calendar_benchmark.py). |
| [artifacts/calendar/](artifacts/calendar/) | Holds the published evaluation protocol and score tables. |
| [tests/](tests/) | Checks data splits, model behavior, and agreement between the README and published scores. |

The full dataset downloads to `data/`. New runs write checkpoints, metrics, and plots under `runs/`.

## Reproduce the experiment

From the repository root, set up the environment once and download the pinned ETTh1 data.

```bash
conda create -n ai7102-project python=3.12
conda activate ai7102-project
python -m pip install -r requirements.txt
python -m tka.cli.download_data
```

Run the benchmark on CPU. The default command reproduces the development folds and both calendar horizons, checks that all methods forecast the same origins and targets within each horizon, and writes the tables to `runs/calendar-main/report/`. For the supplementary results, use `--horizon 48` or `--horizon 72` with a fresh `--output` directory.

```bash
python -m tka.cli.calendar_benchmark
python -m unittest discover -s tests -v
```

To recompute MSE and MAE over the full holdout for one saved checkpoint, run `python -m tka.cli.evaluate --checkpoint runs/calendar-main/h24/uniform_attention_seed11/checkpoint.pt --split test`. [Benchmark entry point](tka/cli/calendar_benchmark.py) · [Data pipeline](tka/data.py) · [Training loop](tka/experiment.py)

## References

The dataset comes from [ETDataset](https://github.com/zhouhaoyi/ETDataset). The gating and attention implementations draw on [Selective Kernel Networks](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Selective_Kernel_Networks_CVPR_2019_paper.html) and [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

**Use of Language Models.** OpenAI’s ChatGPT models assisted with debugging, tracing tensor shapes, finding PyTorch documentation, suggesting edge cases and tests, and generating plotting, logging and setup code.
