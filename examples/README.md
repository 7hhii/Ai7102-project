# Verified starter outputs

These files show that the starter runs; they are not the final research study.

- `demo/`: complete offline synthetic demo, including its generated CSV,
  selected checkpoints for all three methods, histories, predictions, scores,
  and a forecast plot. Configuration: three epochs, seed 7, context 48,
  horizon 12, channels 8. All scores are on synthetic data.
- `final-demo/`: the current default demo with the final residual mean-plus-latest
  architecture. This is still synthetic data and is not an ETTh1 result.
- `ett-smoke/`: summary evidence from a two-epoch ETTh1 check with seed 11.
  Persistence outperformed all trained variants in this short check. It does
  not establish the result of the planned full training comparison. The full
  smoke checkpoints and predictions are in the locally generated, ignored
  `runs/ett-smoke/` folder and are deliberately omitted from this small example.
- `validation.json`: three passing scientific checks, successful default demo,
  and exact checkpoint re-evaluation metrics for each ETTh1 smoke variant.

Reproduce the supplied synthetic attention checkpoint without training:

```powershell
python evaluate.py --checkpoint examples/demo/attention_seed7/checkpoint.pt --data examples/demo/synthetic.csv
```

The verified CPU result is MSE `4.330338274325606` and MAE
`1.8553802822860297`. Use the recorded package versions and the same device.
For the other supplied demo models, replace `attention_seed7` with
`average_seed7` or `gating_seed7`. Run `python demo.py --original` to regenerate the original demo
artifacts in a new output directory. Training times and local platform details
will differ across machines.

Run `python demo.py` for the current architecture, or evaluate its archived
checkpoint using `examples/final-demo/attention_seed7/checkpoint.pt` and
`examples/final-demo/synthetic.csv`.
