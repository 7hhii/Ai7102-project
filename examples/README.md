# Examples

| Directory | Contents |
| --- | --- |
| `demo/` | Synthetic direct, mean-pooled demo: three epochs, seed 7, context 48, horizon 12, width 8 |
| `final-demo/` | Synthetic demo using the residual, mean-plus-latest architecture |
| `ett-smoke/` | Two-epoch ETTh1 summary with seed 11; checkpoints and predictions are not included |

Both synthetic examples include input CSVs, checkpoints, histories,
predictions, metrics, and a forecast plot. `validation.json` records checks of
the original demo and ETTh1 smoke run. Research results are in
[artifacts](../artifacts/README.md).

Evaluate a supplied synthetic checkpoint:

```bash
python -m tka.cli.evaluate --checkpoint examples/demo/attention_seed7/checkpoint.pt --data examples/demo/synthetic.csv
```

The recorded CPU result is MSE 4.330338274325606 and MAE 1.8553802822860297.
Replace the method name for other checkpoints, or use `examples/final-demo/`
for the residual architecture.

Regenerate either demo in a new `runs/demo-*` directory:

```bash
python -m tka.cli.demo
python -m tka.cli.demo --original
```
