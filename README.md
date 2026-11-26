# Self-attention across temporal kernel sizes

An AI7102 research project comparing three ways to combine temporal convolution
features for transformer oil-temperature forecasting: fixed averaging,
input-dependent gating, and self-attention across kernel widths.

The models use 96 hours of load and temperature measurements to forecast the
next 24 hours on ETTh1. The final comparison includes trained checkpoints and
a linear Ridge baseline. Persistence—repeating the latest observed
temperature—achieved the lowest test error.

## Quick start

Use Python **3.12** and Git. A CPU is sufficient. Run commands from the
repository root.

```bash
git clone https://github.com/7hhii/Ai7102-project.git
cd Ai7102-project
python -m venv .venv
```

Activate the environment:

- **Windows PowerShell:** `.\.venv\Scripts\Activate.ps1`
- **macOS/Linux:** `source .venv/bin/activate`

Install dependencies and run the demo:

```bash
python -m pip install -r requirements.txt
python -m tka.cli.demo --output runs/demo
python -m tka.cli.evaluate --checkpoint runs/demo/attention_seed7/checkpoint.pt --data runs/demo/synthetic.csv
```

The offline demo generates synthetic hourly data, trains all three variants, and
saves their checkpoints and forecasts. The second command checks the attention
checkpoint on the same synthetic data. Choose a fresh output directory for each run.

CPU-only installation and the recorded Windows environment are described in
[Reproducibility](docs/methodology.md#reproducibility).

## Data and checkpoint evaluation

Download ETTh1 from the authors' [ETDataset repository](https://github.com/zhouhaoyi/ETDataset):

```bash
python -m tka.cli.download_data
```

The downloader writes `data/ETTh1.csv` and its source record, checking the
pinned revision, SHA-256 digest, schema, and hourly timestamps. Raw data is
excluded from Git.

Evaluate a supplied final checkpoint without training:

```bash
python -m tka.cli.evaluate --checkpoint artifacts/final-test/neural/attention_seed11/checkpoint.pt --data data/ETTh1.csv --split test
```

Replace the method or seed to evaluate the other supplied neural models.
Evaluation verifies the dataset digest and uses the checkpoint's saved scaler.
See the [final test report](artifacts/final-test/README.md) for baseline
evaluation commands.

## Training and experiments

New ETTh1 runs use all 17,420 hourly rows. Training covers July 1, 2016
through October 24, 2017, validation covers October 25, 2017 through
February 21, 2018, and testing covers February 22 through June 26, 2018.
The calendar forecast uses a fixed weight of 0.5 on the predicted temperature
change for checkpoint selection and evaluation. Epoch zero is eligible as the
persistence baseline. To train and score on validation data, run

```bash
python -m tka.cli.train --config configs/forecast.json --output runs/validation
```

Reproduce the frozen test comparison, including all nine neural training runs
and evaluation of the saved Ridge model:

```bash
python -m tka.cli.final_benchmark --output runs/final-test
```

Training defaults to CPU; add `--device cuda` for a compatible GPU.
Use a new output directory for each run. The
[configuration index](configs/README.md) covers kernel sweeps, head ablations,
and the Ridge diagnostic. The [methodology](docs/methodology.md) explains the
architecture, splits, metrics, and checkpoint selection.

## Results

The archived ETTh1 benchmark used the original Informer split. Its test
errors are in original temperature units; lower is better:

| Method | MSE | MAE |
| --- | ---: | ---: |
| Persistence | **2.8894** | **1.2793** |
| Linear Ridge | 3.4169 | 1.4013 |
| Averaging | 3.9176 ± 0.5259 | 1.4794 ± 0.1018 |
| Gating | 3.9155 ± 0.3134 | 1.4799 ± 0.0558 |
| Attention | 3.8445 ± 0.4463 | 1.4682 ± 0.0763 |

Neural results are means ± sample standard deviations over seeds 11, 22, and
33. Attention had the lowest neural mean error, but its MSE was 33.1% above
persistence. Validation improvements did not carry over to the test period.

The study uses one dataset and one horizon; an earlier smoke run had already
exposed test scores. Full results, limitations, predictions, and checkpoints
are in the [final test report](artifacts/final-test/README.md). The
[study index](artifacts/README.md) links the preceding validation experiments.

## Calibrated forecasts

The calibrated checkpoints apply half of each model's predicted change from
the latest oil temperature. One weight was selected across all fusion methods
and tuning seeds on the first half of validation. The later validation and
historical test scores are in the [calibration comparison](artifacts/forecast-calibration/comparison.csv).
The original checkpoints used the full validation period for early stopping.

Reproduce the selection from the saved forecasts, or evaluate a calibrated
checkpoint directly after downloading ETTh1.

```bash
python -m tka.cli.calibrate --test artifacts/final-test/neural --output runs/forecast-calibration
python -m tka.cli.evaluate --checkpoint artifacts/forecast-calibration/attention_seed11/checkpoint.pt --split test
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover training-only scaling, target boundaries, gradients,
repeatability, checkpoint verification, and validation-only model selection.

## Repository layout

| Path | Contents |
| --- | --- |
| `tka/` | Models, preprocessing, training, metrics, and reproducibility utilities |
| `tka/cli/` | Command-line entry points; use `python -m tka.cli.<command> --help` |
| [configs/](configs/README.md) | Experiment settings and command reference |
| `tests/` | Scientific pipeline checks |
| [docs/methodology.md](docs/methodology.md) | Architecture, evaluation protocol, and data provenance |
| [artifacts/](artifacts/README.md) | Archived studies, checkpoints, and results |
| `data/`, `runs/` | Local datasets and generated outputs, excluded from Git |

## References

- Dataset and split convention: [ETDataset](https://github.com/zhouhaoyi/ETDataset)
  and [Informer](https://github.com/zhouhaoyi/Informer2020/blob/main/data/data_loader.py).
- Gating inspiration: [Selective Kernel Networks](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Selective_Kernel_Networks_CVPR_2019_paper.html).
- Attention formulation: [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
