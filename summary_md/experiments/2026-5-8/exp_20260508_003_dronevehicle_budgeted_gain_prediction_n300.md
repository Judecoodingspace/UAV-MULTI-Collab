# exp_20260508_003_dronevehicle_budgeted_gain_prediction_n300

## Purpose

Replace the old image-level predictor policy zoo with a compact DroneVehicle
target-domain experiment:

```text
features -> B2/B3 utility regression -> budget-constrained action selection
```

The experiment asks whether trigger-budget calibration can reduce the
over-triggering observed in `exp_20260508_002`, and whether B0/B1 detection
state features are more useful than image-quality proxies on DroneVehicle.

## Hypothesis

Budgeted threshold selection should reduce false triggers versus the previous
unrestricted calibrated policies. Detection/proposal features were expected to
outperform visual quality proxies because they are closer to semantic-fusion
gain.

## Setup

- Script:
  `scripts/run_dronevehicle_budgeted_gain_prediction.py`
- Backend root:
  `outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned`
- Scenario:
  `clean` code path, meaning DroneVehicle raw RGB / no added degradation
- GT:
  `data/dronevehicle_yolo`, split `val`, class `0`
- Prediction classes merged as vehicle:
  `3,4,5,8`
- Samples:
  `300`
- Actions:
  `none`, `B2_RECALL`, `B3_TUNED`
- Feature groups:
  - `V`: image-quality proxy only
  - `D`: B0/B1 detection and proposal-state features only
  - `H`: D + cached YOLO latent + selected image-quality proxy
- Model:
  centered ridge gain regressor, no `sklearn` dependency
- Calibration fractions:
  `0.05`, `0.10`, `0.20`, `0.40`
- Seeds:
  `11`, `23`, `37`, `51`, `73`
- Budgets:
  `0.30`, `0.40`, `0.50`, `0.60`, `0.70`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_dronevehicle_budgeted_gain_prediction.py
```

Smoke command:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_dronevehicle_budgeted_gain_prediction.py \
  --output-dir outputs/communication_selector/exp_20260508_003_dronevehicle_budgeted_gain_prediction_smoke \
  --fractions 0.20 \
  --seeds 11 \
  --budgets 0.50 \
  --max-images 30
```

## Output

```text
outputs/communication_selector/exp_20260508_003_dronevehicle_budgeted_gain_prediction_n300/
```

Primary files:

```text
samples.csv
prediction_detail.csv
budget_summary.csv
policy_rank_summary.csv
action_confusion.csv
model_coefficients.csv
config.json
```

## Key Metrics

Aggregate metrics are means over five seeds.

Budget `0.60`:

| Fraction | Policy | Utility | Capture | Trigger | False Trigger |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.05 | `oracle_per_image` | 0.0923 | 1.000 | 0.446 | 0.000 |
| 0.05 | `always_b2_recall` | 0.0588 | 0.636 | 1.000 | 0.560 |
| 0.05 | `ridge_V_budgeted` | 0.0230 | 0.251 | 0.276 | 0.142 |
| 0.05 | `ridge_D_budgeted` | 0.0256 | 0.280 | 0.444 | 0.259 |
| 0.05 | `ridge_H_budgeted` | 0.0118 | 0.131 | 0.196 | 0.119 |
| 0.10 | `oracle_per_image` | 0.0906 | 1.000 | 0.444 | 0.000 |
| 0.10 | `always_b2_recall` | 0.0570 | 0.628 | 1.000 | 0.562 |
| 0.10 | `ridge_V_budgeted` | 0.0635 | 0.700 | 0.668 | 0.312 |
| 0.10 | `ridge_D_budgeted` | 0.0394 | 0.438 | 0.476 | 0.247 |
| 0.10 | `ridge_H_budgeted` | 0.0317 | 0.350 | 0.453 | 0.250 |
| 0.20 | `oracle_per_image` | 0.0873 | 1.000 | 0.443 | 0.000 |
| 0.20 | `always_b2_recall` | 0.0532 | 0.606 | 1.000 | 0.565 |
| 0.20 | `ridge_V_budgeted` | 0.0506 | 0.576 | 0.570 | 0.268 |
| 0.20 | `ridge_D_budgeted` | 0.0382 | 0.431 | 0.358 | 0.171 |
| 0.20 | `ridge_H_budgeted` | 0.0360 | 0.407 | 0.531 | 0.298 |
| 0.40 | `oracle_per_image` | 0.0823 | 1.000 | 0.436 | 0.000 |
| 0.40 | `always_b2_recall` | 0.0493 | 0.595 | 1.000 | 0.572 |
| 0.40 | `ridge_V_budgeted` | 0.0517 | 0.629 | 0.564 | 0.270 |
| 0.40 | `ridge_D_budgeted` | 0.0352 | 0.418 | 0.540 | 0.293 |
| 0.40 | `ridge_H_budgeted` | 0.0354 | 0.424 | 0.589 | 0.343 |

Selected budget highlights:

| Fraction | Budget | Best learned policy | Utility | Capture | Trigger | False Trigger |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.10 | 0.60 | `ridge_V_budgeted` | 0.0635 | 0.700 | 0.668 | 0.312 |
| 0.20 | 0.70 | `ridge_V_budgeted` | 0.0592 | 0.677 | 0.646 | 0.294 |
| 0.40 | 0.70 | `ridge_V_budgeted` | 0.0560 | 0.682 | 0.660 | 0.302 |

## Interpretation

Budgeted threshold selection fixes part of the previous failure: the strongest
learned policies now keep false-trigger rates near `0.27-0.31`, much lower than
the previous unrestricted calibrated policies at `0.44-0.56`.

The strongest result is `ridge_V_budgeted` at `10%` calibration and budget
`0.60`: utility `0.0635`, oracle capture `0.700`, and false-trigger rate
`0.312`. This is better than `always_b2_recall` in utility and false triggers,
although the observed test trigger rate `0.668` is above the nominal validation
budget because the budget is selected on calibration and evaluated on held-out
test images.

The feature hypothesis was not confirmed. `D` detection/proposal features did
not outperform visual proxies on this n300 split. `H` underperformed both `V`
and `D`, likely because the cached YOLO latent feature vector is high-dimensional
relative to the calibration set and overfits under simple ridge regression.

This result is useful but narrower than expected: it supports budget-constrained
prediction as a cleaner selector design, but it does not yet prove that B0/B1
detection-state features are the best semantic-gain signal on DroneVehicle.

## Failed Attempts / Caveats

- The script prints sandbox NVIDIA warnings from imported libraries, but no new
  detector inference was run.
- The trigger budget is enforced on calibration threshold selection, not as a
  hard test-time batch top-k constraint. Held-out trigger rate can drift above
  the nominal budget.
- `H` uses raw cached latent statistics without dimensionality reduction.

## Decision

Accept this as the first clean DroneVehicle target-domain predictor experiment.
The next step should be a compact feature-engineering pass on detection/proposal
features and latent dimensionality reduction, not a return to many guard/veto
rules.

## Next Actions

- [ ] Add confidence-distribution and proposal-density features to `D`.
- [ ] Add latent dimensionality reduction before using `H`.
- [ ] Add an optional hard batch-budget top-k evaluation to separate online
      threshold drift from ranking quality.
- [ ] Re-run n300 and then scale to the full DroneVehicle validation split.
