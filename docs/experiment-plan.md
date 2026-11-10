# Experiment and report plan

## First implementation decisions

The proposal leaves kernel widths, context, horizon, exact split, and pooling
open. Initial choices are widths 3/7/25, context 96, horizon 24, channels 16,
causal convolution, per-timestep kernel fusion, and temporal mean pooling.
Treat these as starting settings to agree with the team, not proposal facts.

## Run sequence

1. Run the offline demo and scientific tests.
2. Download ETTh1 and inspect dates, values, and the recorded split boundaries.
3. Make a separate smoke configuration with one seed and two epochs; give it a
   separate output directory. Do not report it as the final comparison.
4. Freeze the main configuration before inspecting test results. Run all three
   fusions with identical tuning budgets and at least the three supplied seeds.
5. Use validation data for any tuning. If testing additional horizons (for
   example 48 or 96), create separate configurations and output directories.
6. Compare mean and sample standard deviation of test MSE/MAE, parameter counts,
   and persistence performance. Inspect paired-seed differences. Three seeds
   give limited evidence; do not claim statistical significance from means alone.
7. Save every reported configuration, checkpoint, prediction array, data hash,
   and environment. Verify evaluation from a clean checkout.

## Useful targeted ablations

- A single kernel under the same framework, to measure the benefit of multiple
  temporal scales (requires a separate config with one kernel).
- Different kernel sets and context lengths, tuned only on validation data.
- Attention without its residual, to examine whether that architectural choice
  contributes to any advantage (requires a code change and separate result label).
- An optional parameter-matched comparison; current variants share width and
  training settings but do not have equal parameter counts.

## Report evidence to collect

Include the research question, tensor dimensions, model equations, split and
normalization rules, rolling-origin evaluation definition, optimization and
selection procedure, hardware, package versions, seeds, MSE/MAE in original
units, parameter counts, limitations, and failures. Explain whether the size of
any improvement supports the added complexity. An honest null result is valid.
Do not claim that attention improved ETTh1 forecasting before running the study.

## Team coordination

Use the proposal's initial division: model implementation, data/experiment
setup, and evaluation/analysis. Review one another's changes. Agree the final
configuration, report metrics, and submission ownership together. Check your
course's rules on AI assistance and disclose assistance where required.
