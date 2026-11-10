# Experiment and report plan

## First implementation decisions

The proposal leaves kernel widths, context, horizon, exact split, and pooling
open. Initial choices are widths 3/7/25, context 96, horizon 24, channels 16,
causal convolution, per-timestep kernel fusion, and temporal mean pooling.
Treat these as starting settings to agree with the team, not proposal facts.

## Run sequence

1. Run the offline demo and scientific tests.
2. Download ETTh1 and inspect dates, values, and the recorded split boundaries.
3. Run `python sweep.py` for the prespecified three-kernel-set, three-method
   validation-only screening pass (seed 101, at most 15 epochs, patience 4).
   Review `validation_summary.csv` and learning curves. It is preliminary;
   a single screening seed cannot establish a robust method ranking.
4. The sweep chooses shared settings by mean validation MSE across methods.
   Freeze the main configuration before evaluating test data. Run all three
   fusions with identical tuning budgets and at least seeds 11, 22, and 33.
5. Use validation data for any further tuning. If testing additional horizons (for
   example 48 or 96), create separate configurations and output directories.
6. Compare mean and sample standard deviation of test MSE/MAE, parameter counts,
   and persistence performance. Inspect paired-seed differences. Three seeds
   give limited evidence; do not claim statistical significance from means alone.
7. Use `--evaluation-split test` only for the final frozen comparison; the CLI
   defaults to validation. Save every reported config, checkpoint, prediction array, data hash,
   and environment. Verify evaluation from a clean checkout.

## Useful targeted ablations

The completed controlled ablation uses `configs/head-ablation-base.json` and
`configs/head-ablation-search.json`: direct versus last-temperature residual,
three fusion methods, seeds 101/202/303, kernels 3/7/25, context 96, horizon 24,
15-epoch budget and patience 4. Both arms zero-initialize the final layer and
permit validation to select epoch zero. Compare matched seeds within this study;
the earlier random-head kernel sweep is historical context, not the matched
control. All nine residual runs retained epoch zero, so this study found no
retained learned correction beyond persistence. The detailed results and all
18 checkpoints are in `artifacts/head-ablation/`.

The next prespecified diagnostic is `python diagnostics.py`: compare a
multivariate linear Ridge baseline with a shared head that concatenates mean
and latest causal features, using validation data. It keeps kernels 3/7/25,
context 96, horizon 24, width 16 and the previous 15-epoch/patience-4 budget.
The nine verified residual mean-head controls are reused, and nine mean-plus-
latest models use the same seeds 101/202/303. The new head has 384 extra weights,
so information and capacity change together. Treat temporal pooling as a
possible bottleneck, not a proven cause. The linear baseline selects alpha
from 0.1/1/10/100/1000 on validation and is deterministic, with 16,152 parameters.

The diagnostic is complete: all nine recent-feature runs retained learned
corrections and beat persistence on validation MSE. Mean-plus-latest pooling
has lower mean validation MSE across all fusion methods than historical-mean
pooling. `configs/final-frozen.json` fixes that shared head for the reporting
comparison. It retains the original main budget (30 epochs, patience 5) and
uses separate seeds 11/22/33. `final_benchmark.py` records the protocol before
test predictions and evaluates the selected linear coefficients without refitting.

The frozen test benchmark is now complete, with exact rechecks of all nine
reporting-seed checkpoints and the linear test score. Persistence performed best.
The full table, paired differences, post-evaluation distribution/bias analysis,
and reproduction commands are in `artifacts/final-test/README.md`. No further
tuning used the final test outcomes. The next deliverable is the course report;
any future algorithm changes need validation and a fresh evaluation plan.

The earlier two-epoch smoke run already printed test metrics. Record that as
prior test exposure in the final report. The current search selects settings
using validation only; do not describe the test set as never previously seen.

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
