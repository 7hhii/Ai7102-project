# Archived experiments

Completed ETTh1 studies are listed below. Synthetic demos and smoke-test
evidence are in [examples](../examples/README.md); new runs are saved to the
ignored `runs/` directory.

| Study | Scope | Main evidence |
| --- | --- | --- |
| [Kernel search](kernel-search/README.md) | Validation-only kernel screening | Nine runs; persistence beat the trained variants |
| [Head ablation](head-ablation/README.md) | Direct versus last-value residual forecasts | Eighteen runs; all nine residual controls retained epoch zero |
| [Temporal diagnostics](temporal-diagnostics/README.md) | Mean-plus-latest features and a Ridge baseline | Nine new neural runs and nine reused controls; validation gains |
| [Final test](final-test/README.md) | Frozen reporting-seed comparison | Nine neural checkpoints; persistence has the lowest test error |

Each study includes its protocol, reproduction commands, and numerical
artifacts. The final benchmark uses the Ridge model in
`temporal-diagnostics/linear/`.

## Historical source paths

Source manifests retain the paths and hashes recorded for each run. Earlier
root-level commands now run as `python -m tka.cli.<command>`. Use the recorded
Git revision for exact historical source bytes; study READMEs use current
commands.
