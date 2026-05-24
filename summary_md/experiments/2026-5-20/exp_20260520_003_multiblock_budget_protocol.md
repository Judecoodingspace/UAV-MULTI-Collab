# exp_20260520_003_multiblock_budget_protocol

## Purpose

Re-test the calibrated budget top-k idea with the stricter protocol identified
after `exp_20260520_001`: multiple validation blocks, conservative precision
guards, and automatic fallback to `raw p0.80` when no budget policy is safe.

## Hypothesis

If budgeted top-k is a stable replacement for fixed `p0.80`, then at least one
`(calibrator, k, lambda, risk_proxy)` policy should satisfy precision and
false-promotion guards on both validation blocks and still improve recall on
held-out test blocks.

## Setup

Inputs:

```text
outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv
outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/calibrator_samples.csv
```

Splits:

- train raw logistic: frames `1-200`
- calibration fit: frames `201-250`
- selection validation blocks: `251-300`, `301-400`
- final test blocks: `401-500`, `501-600`

Selection rule:

- Platt/Isotonic must improve mean selection-block ECE by at least `30%` and
  not worsen Brier by more than `0.005`; otherwise only `raw` is allowed.
- A budget policy must satisfy every selection block:
  - precision `>= raw_p0.80_precision - 0.002`
  - false-promotion rate `<= raw_p0.80_fpr + 0.02`
- If no policy satisfies the guards, select `raw_fixed_p0.80` and record
  `constraint_satisfied=false`.

## Code Change

Updated:

```text
scripts/run_m3ot_budget_calibration_experiment.py
```

New or extended CLI behavior:

```text
--input-csv <one or more CSVs>
--selection-blocks START END ...
--selection-rule conservative_multiblock
```

New output:

```text
selection_block_metrics.csv
```

The old single-block behavior remains available through
`--selection-rule single_block`.

## Command

```bash
python scripts/run_m3ot_budget_calibration_experiment.py \
  --input-csv \
    outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv \
    outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/calibrator_samples.csv \
  --output-dir outputs/m3ot_reid/exp_20260520_003_multiblock_budget_protocol \
  --train-frames 1 200 \
  --calib-frames 201 250 \
  --selection-blocks 251 300 301 400 \
  --test-blocks 401 500 501 600 \
  --selection-rule conservative_multiblock \
  --k-values 1 2 3 5 \
  --lambda-values 0 0.2 0.5 1.0 2.0 5.0 \
  --risk-proxies local_score support_score reid_margin \
  --ece-bins 15 \
  --random-seeds 20
```

## Output

```text
outputs/m3ot_reid/exp_20260520_003_multiblock_budget_protocol/
```

Key files:

```text
sample_audit.csv
calibration_metrics.csv
budget_policy_sweep.csv
selected_budget_policy.json
selection_block_metrics.csv
test_block_metrics.csv
random_promote_summary.csv
run_metadata.json
```

## Sample Audit

| Split | Samples | Positive | Positive Rate | Mean Candidates / Frame |
| --- | ---: | ---: | ---: | ---: |
| train 1-200 | 884 | 322 | 0.364253 | 5.893333 |
| calib 201-250 | 548 | 368 | 0.671533 | 10.960000 |
| selection 251-300 | 308 | 144 | 0.467532 | 6.160000 |
| selection 301-400 | 432 | 164 | 0.379630 | 4.645161 |
| test 401-500 | 228 | 42 | 0.184211 | 3.562500 |
| test 501-600 | 64 | 4 | 0.062500 | 2.560000 |

The distribution shift is stronger than in `exp_001`; later test blocks contain
many fewer positive promotion candidates.

## Calibration Result

| Split | Raw ECE | Platt ECE | Isotonic ECE |
| --- | ---: | ---: | ---: |
| selection 251-300 | 0.085267 | 0.099801 | 0.078817 |
| selection 301-400 | 0.061493 | 0.131901 | 0.130307 |
| test 401-500 | 0.248137 | 0.330522 | 0.324243 |
| test 501-600 | 0.283692 | 0.358249 | 0.337815 |

Neither Platt nor Isotonic passed the selection-block calibration rule:

```json
{
  "platt": {
    "allowed": false,
    "mean_ece_improvement": -0.657714,
    "mean_brier_delta": 0.006699
  },
  "isotonic": {
    "allowed": false,
    "mean_ece_improvement": -0.521705,
    "mean_brier_delta": 0.017189
  }
}
```

## Budget Selection Result

Selected policy:

```json
{
  "selected_policy_id": "raw_fixed_p0.80",
  "constraint_satisfied": false,
  "eligible_count": 0,
  "candidate_count": 72,
  "fallback_reason": "no_budget_candidate_met_multiblock_precision_and_fpr_guards"
}
```

Selection block baselines:

| Split | Policy | Precision | Recall | F1 | FPR | Mean Promoted |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 251-300 | raw `p0.80` | 1.000000 | 0.118056 | 0.211180 | 0.000000 | 0.340000 |
| 251-300 | raw `p0.60` | 0.804878 | 0.458333 | 0.584071 | 0.195122 | 1.640000 |
| 301-400 | raw `p0.80` | 0.736842 | 0.170732 | 0.277228 | 0.263158 | 0.408602 |
| 301-400 | raw `p0.60` | 0.692982 | 0.481707 | 0.568345 | 0.307018 | 1.225806 |

No budget policy satisfied the precision and FPR guards on both validation
blocks, so the conservative fallback behaved as designed.

## Test Metrics

Fallback `raw p0.80` on final test blocks:

| Split | Precision | Recall | F1 | FPR | Mean Promoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 401-500 | 1.000000 | 0.404762 | 0.576271 | 0.000000 | 0.265625 |
| 501-600 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

The `501-600` block has only four positive candidate labels and `raw p0.80`
promotes nothing, so precision is reported as `0.0` due to no selected
candidates. This is a candidate-level sparsity caveat, not a detection-level
claim.

## Interpretation

The stricter protocol prevents the earlier over-promotion failure. It also
shows that the current calibrated budget policy is not ready: calibration does
not transfer, and no simple budget configuration can satisfy multi-block
precision/FPR guards.

This is not a proof that budgeted decision-making is impossible. It is evidence
that the current candidate-level score/risk proxies are too unstable under
time-block distribution shift.

## Decision

Do not integrate budget top-k into `scripts/run_m3ot_reid_gated_fusion.py`.

Keep `raw p0.80` as the current conservative learned-calibrator operating
point. Treat budget top-k as a negative candidate-level result until a stronger
risk proxy or adaptive block-aware fallback is designed.

## Failed Attempts / Caveats

- Platt and Isotonic both failed the multi-block calibration rule.
- No budget candidate among `72` scanned policies satisfied both selection
  blocks.
- Candidate-level later blocks become very sparse; final detection-level F1 may
  not mirror candidate-level metrics exactly.

## Next Actions

- [ ] Stop tuning simple `(k, lambda, local_score/support_score/reid_margin)`
      budget policies for now.
- [ ] If budget is revisited, design a stronger precision-risk proxy or an
      adaptive fallback keyed to candidate density / positive-rate drift before
      another sweep.
- [ ] Keep final fusion claims on conservative `p0.80` unless a new candidate
      protocol passes multi-block guards.
