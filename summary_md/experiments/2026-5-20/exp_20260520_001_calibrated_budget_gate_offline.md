# exp_20260520_001_calibrated_budget_gate_offline

## Purpose

Test whether calibrated promotion probabilities plus per-frame budgeted top-k
selection can replace the current fixed `p0.80` learned-calibrator threshold at
the candidate level, before changing the formal detection-fusion script.

This is intentionally offline and candidate-level. It does not rerun YOLO,
ReID, or final detection fusion.

## Hypothesis

If fixed `p0.80` is mainly a workaround for missing budget control, then
Platt/Isotonic calibration followed by `top-k` utility ranking should preserve
candidate precision while reducing frame-to-frame promotion variance and
recovering more positives than `p0.80`.

## Setup

- Dataset/source pair: M3OT `1/rgb` base and `2/rgb` support, inherited from
  prior ReID-gated fusion experiments.
- Input candidate samples:
  `outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv`
- Candidate labels: local low-confidence proposal IoU with base GT `>= 0.50`
- Train frames: `1-200`
- Calibration frames: `201-250`
- Held-out candidate test frames: `251-300`
- Calibrators: raw logistic, Platt scaling, Isotonic/PAVA
- Budget scan:
  - `k = 1, 2, 3, 5`
  - `lambda = 0, 0.2, 0.5, 1.0, 2.0, 5.0`
  - risk proxies: `1-local_score`, `1-support_score`, normalized low
    `reid_margin`

Important caveat: the already existing `301-600` `reid_support_pairs.csv` does
not contain candidate labels, so this first offline candidate-level test uses
the label-bearing `1-300` sample file. A true `301-600` candidate-level test
requires regenerating labeled candidate samples or running the next
detection-level fusion experiment.

## Code Change

Added:

```text
scripts/run_m3ot_budget_calibration_experiment.py
```

The script is self-contained and uses only the standard library plus NumPy. It
trains the raw logistic model from the selected train frames, fits Platt and
Isotonic calibration on the calibration range, scans budgeted top-k policies,
and writes CSV/JSON summaries.

## Commands

Syntax check:

```bash
python -m py_compile scripts/run_m3ot_budget_calibration_experiment.py
```

Smoke:

```bash
python scripts/run_m3ot_budget_calibration_experiment.py \
  --input-csv outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv \
  --output-dir outputs/m3ot_reid/exp_20260520_001_smoke_budget_calibration \
  --train-frames 1 80 \
  --calib-frames 81 100 \
  --test-blocks 101 120 \
  --ece-bins 10 \
  --k-values 1 2 \
  --lambda-values 0 0.5 \
  --random-seeds 3
```

Formal offline candidate run:

```bash
python scripts/run_m3ot_budget_calibration_experiment.py \
  --input-csv outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv \
  --output-dir outputs/m3ot_reid/exp_20260520_001_calibrated_budget_gate_offline \
  --train-frames 1 200 \
  --calib-frames 201 250 \
  --test-blocks 251 300 \
  --k-values 1 2 3 5 \
  --lambda-values 0 0.2 0.5 1.0 2.0 5.0 \
  --risk-proxies local_score support_score reid_margin \
  --ece-bins 15 \
  --random-seeds 20
```

## Output

```text
outputs/m3ot_reid/exp_20260520_001_smoke_budget_calibration/
outputs/m3ot_reid/exp_20260520_001_calibrated_budget_gate_offline/
```

Key files:

```text
sample_audit.csv
calibration_metrics.csv
reliability_bins.csv
budget_policy_sweep.csv
selected_budget_policy.json
test_block_metrics.csv
random_promote_summary.csv
run_metadata.json
```

## Sample Audit

| Split | Frames | Samples | Positives | Positive Rate | Mean Candidates / Frame |
| --- | --- | ---: | ---: | ---: | ---: |
| train | 1-200 | 884 | 322 | 0.364253 | 5.893333 |
| calib | 201-250 | 548 | 368 | 0.671533 | 10.960000 |
| test | 251-300 | 308 | 144 | 0.467532 | 6.160000 |

The candidate distribution shifts strongly across the three time blocks. This
matters for interpreting Isotonic overfit and budget-policy transfer.

## Calibration Metrics

| Split | Calibrator | ECE | Brier | NLL |
| --- | --- | ---: | ---: | ---: |
| calib | raw | 0.111620 | 0.145265 | 0.446502 |
| calib | Platt | 0.067698 | 0.134760 | 0.407830 |
| calib | Isotonic | 0.000000 | 0.122948 | 0.370315 |
| test 251-300 | raw | 0.085267 | 0.185031 | 0.547952 |
| test 251-300 | Platt | 0.099801 | 0.183459 | 0.546553 |
| test 251-300 | Isotonic | 0.078817 | 0.195051 | 0.659868 |

Step 1 does not pass the planned success rule. Isotonic improves held-out ECE
by only about `7.6%` versus raw, not the required `>30%`, and worsens Brier/NLL.
Platt slightly improves Brier/NLL but worsens ECE on the held-out block.

## Budget Selection

Selected on calibration frames:

```json
{
  "selected_policy_id": "isotonic_topk5_lambda1.00_local_score",
  "selected_calibrator": "isotonic",
  "selected_k": 5,
  "selected_lambda": 1.0,
  "selected_risk_proxy": "local_score",
  "precision_floor": 0.97419,
  "constraint_satisfied": true
}
```

Candidate-level key rows:

| Split | Policy | Precision | Recall | F1 | FPR | Mean Promoted | Var Promoted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| calib | raw `p0.80` | 0.976190 | 0.445652 | 0.611940 | 0.023810 | 3.360000 | 5.910400 |
| calib | selected budget | 0.979058 | 0.508152 | 0.669052 | 0.020942 | 3.820000 | 2.387600 |
| test | raw `p0.80` | 1.000000 | 0.118056 | 0.211180 | 0.000000 | 0.340000 | 0.544400 |
| test | raw `p0.60` | 0.804878 | 0.458333 | 0.584071 | 0.195122 | 1.640000 | 2.830400 |
| test | selected budget | 0.800000 | 0.416667 | 0.547945 | 0.200000 | 1.500000 | 2.250000 |

## Interpretation

The offline result rejects the immediate jump from fixed `p0.80` to the tested
budgeted top-k policy.

On calibration frames, the budget rule looks useful: it keeps precision near
`p0.80`, improves recall/F1, and reduces promotion-count variance. On the
held-out block, however, the selected policy behaves much closer to `p0.60`:
precision drops to `0.800000`, and false promotion rate rises to `0.200000`.

This means the current calibration + budget protocol has not solved the
threshold-transfer problem. The most likely reason is distribution shift between
time blocks: calibration frames are much denser and more positive-heavy than
the held-out block.

## Decision

Do not integrate budgeted top-k into `scripts/run_m3ot_reid_gated_fusion.py`
yet.

Keep `p0.80` as the current conservative learned-calibrator operating point
until a candidate-level or detection-level budget protocol passes a stricter
held-out precision rule.

## Failed Attempts / Caveats

- The planned `301-600` offline candidate-level validation could not be run
  from existing CSVs because the available `reid_support_pairs.csv` lacks
  candidate labels.
- Isotonic perfectly calibrates the calibration block but does not transfer
  cleanly, so it should be treated as overfit under the current split.
- The selected budget policy reduced promotion variance on held-out data versus
  `p0.60`, but did not protect precision versus `p0.80`.

## Next Actions

- [ ] Generate labeled candidate samples for frames `301-600`, or extend the
      fusion script to emit candidate labels during learned-calibrator sweeps.
- [ ] Re-run budget selection with a stricter hold-out rule:
      `precision >= p0.80 - 0.002` on at least two validation blocks.
- [ ] If budget is revisited, prefer a conservative fallback that chooses
      `p0.80` when block-level positive rate or candidate density shifts.
