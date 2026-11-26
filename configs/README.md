# Experiment configurations

Run commands from the repository root. Paths inside configuration files are
relative to that root.

New training, smoke tests, Ridge fits and sweeps use the calendar dates in
the [split specification](../docs/methodology.md#splits-and-metrics).
The frozen benchmark and temporal diagnostic reproduce the archived Informer split.

| File | Purpose | Command |
| --- | --- | --- |
| [main.json](main.json) | Original direct, mean-pooled architecture and reporting budget | `python -m tka.cli.train --config configs/main.json` |
| [forecast.json](forecast.json) | Residual, mean-plus-latest architecture on the calendar split | `python -m tka.cli.train --config configs/forecast.json` |
| [smoke.json](smoke.json) | Two-epoch ETTh1 pipeline check | `python -m tka.cli.train --config configs/smoke.json` |
| [kernel-search.json](kernel-search.json) | Validation-only kernel candidates and screening budget | `python -m tka.cli.sweep` |
| [head-ablation-base.json](head-ablation-base.json) | Shared settings for the direct/residual head study | Used with the head-ablation search below |
| [head-ablation-search.json](head-ablation-search.json) | Direct/residual candidates and paired tuning seeds | `python -m tka.cli.sweep --base-config configs/head-ablation-base.json --search configs/head-ablation-search.json` |
| [temporal-diagnostics.json](temporal-diagnostics.json) | Recent-feature head, reused controls, and Ridge grid | `python -m tka.cli.diagnostics` |
| [final-frozen.json](final-frozen.json) | Frozen residual, mean-plus-latest reporting configuration | `python -m tka.cli.final_benchmark` |

Training and sweeps default to validation evaluation. The final benchmark
explicitly evaluates test data. Choose a fresh `--output` directory when
reproducing a study; existing output directories are rejected.

See the [methodology](../docs/methodology.md) for evaluation details and the
[archived studies](../artifacts/README.md) for recorded results.
