# exp_20260508_002_dronevehicle_calibration_curve_n300

## Purpose

Evaluate whether a small amount of DroneVehicle target-domain calibration can
make the image-level semantic-fusion trigger usable after the weak zero-shot
transfer observed in `exp_20260508_001`.

The experiment tests target calibration fractions:

```text
0.00, 0.05, 0.10, 0.20, 0.40
```

with seeds:

```text
11, 23, 37, 51, 73
```

## Hypothesis

Small DroneVehicle calibration should improve utility and oracle-gain capture,
but it may still over-trigger if the predictor mostly learns that
`B2_RECALL` is frequently useful on this target subset.

Success was defined per run as:

- mean utility >= `0.05`
- oracle capture >= `0.55`
- false trigger rate <= `0.40`
- predictor trigger rate <= `0.70`

## Setup

- Source domain: VisDrone synthetic degradation backend outcomes
- Source backend root:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100`
- Target domain: DroneVehicle raw RGB, no added degradation, n=300
- Target backend root:
  `outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned`
- Target GT:
  `data/dronevehicle_yolo`
- Target GT class:
  `0`
- Target prediction class IDs:
  `3,4,5,8`
- Actions:
  `none`, `B2_RECALL`, `B3_TUNED`
- Latent features:
  cached YOLO latent CSVs from previous runs
- Device:
  no new detector inference; cached latent features were reused with
  `--latent-device cpu`

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_transfer_calibration_curve.py
```

The run was interrupted once after most seeds completed. Re-running the same
command resumed safely because existing complete run directories were skipped.

## Output

```text
outputs/communication_selector/exp_20260508_002_dronevehicle_calibration_curve_n300/
```

Primary aggregate files:

```text
calibration_curve_summary.csv
false_trigger_curve_summary.csv
policy_rank_summary.csv
action_confusion_summary.csv
```

All planned fraction/seed runs completed:

```text
0.00: 5/5
0.05: 5/5
0.10: 5/5
0.20: 5/5
0.40: 5/5
```

## Key Metrics

Aggregate metrics are mean over five seeds.

| Fraction | Policy | Utility | Capture | Trigger | False Trigger | Success Rate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.00 | `oracle_per_image` | 0.0928 | 1.000 | 0.443 | 0.000 | 1.0 |
| 0.00 | `always_b2_recall` | 0.0594 | 0.641 | 1.000 | 0.563 | 0.0 |
| 0.00 | `image_ridge_with_scenario_action_calibrated` | 0.0607 | 0.655 | 0.969 | 0.549 | 0.0 |
| 0.00 | `target_light_b2_vs_none` | 0.0465 | 0.502 | 0.865 | 0.499 | 0.0 |
| 0.00 | `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.0099 | 0.107 | 0.441 | 0.276 | 0.0 |
| 0.05 | `oracle_per_image` | 0.0917 | 1.000 | 0.438 | 0.000 | 1.0 |
| 0.05 | `always_b2_recall` | 0.0577 | 0.629 | 1.000 | 0.568 | 0.0 |
| 0.05 | `image_ridge_with_scenario_action_calibrated` | 0.0571 | 0.622 | 0.962 | 0.548 | 0.0 |
| 0.05 | `target_light_b2_vs_none` | 0.0508 | 0.554 | 0.927 | 0.524 | 0.0 |
| 0.05 | `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.0083 | 0.091 | 0.549 | 0.345 | 0.0 |
| 0.10 | `oracle_per_image` | 0.0913 | 1.000 | 0.441 | 0.000 | 1.0 |
| 0.10 | `always_b2_recall` | 0.0575 | 0.630 | 1.000 | 0.565 | 0.0 |
| 0.10 | `image_ridge_with_scenario_action_calibrated` | 0.0600 | 0.656 | 0.916 | 0.508 | 0.0 |
| 0.10 | `target_light_b2_vs_none` | 0.0536 | 0.587 | 0.956 | 0.539 | 0.0 |
| 0.10 | `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.0108 | 0.117 | 0.596 | 0.369 | 0.0 |
| 0.20 | `oracle_per_image` | 0.0923 | 1.000 | 0.445 | 0.000 | 1.0 |
| 0.20 | `always_b2_recall` | 0.0580 | 0.628 | 1.000 | 0.561 | 0.0 |
| 0.20 | `image_ridge_with_scenario_action_calibrated` | 0.0608 | 0.657 | 0.892 | 0.478 | 0.0 |
| 0.20 | `target_light_b2_vs_none` | 0.0535 | 0.579 | 0.957 | 0.537 | 0.0 |
| 0.20 | `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.0105 | 0.114 | 0.557 | 0.346 | 0.0 |
| 0.40 | `oracle_per_image` | 0.0930 | 1.000 | 0.460 | 0.000 | 1.0 |
| 0.40 | `always_b2_recall` | 0.0592 | 0.635 | 1.000 | 0.546 | 0.0 |
| 0.40 | `image_ridge_with_scenario_action_calibrated` | 0.0604 | 0.648 | 0.843 | 0.438 | 0.2 |
| 0.40 | `target_light_b2_vs_none` | 0.0576 | 0.618 | 0.982 | 0.536 | 0.0 |
| 0.40 | `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.0130 | 0.140 | 0.557 | 0.336 | 0.0 |

Best mean-utility non-oracle policy by fraction:

| Fraction | Policy | Utility | Capture | Trigger | False Trigger | Success Rate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.00 | `image_ridge_with_scenario_action_calibrated` | 0.0607 | 0.655 | 0.969 | 0.549 | 0.0 |
| 0.05 | `image_ridge_with_scenario_calibrated` | 0.0581 | 0.633 | 0.956 | 0.546 | 0.0 |
| 0.10 | `image_ridge_with_scenario_calibrated` | 0.0606 | 0.663 | 0.895 | 0.491 | 0.0 |
| 0.20 | `image_ridge_with_scenario_calibrated` | 0.0608 | 0.657 | 0.913 | 0.504 | 0.0 |
| 0.40 | `image_ridge_with_scenario_action_calibrated` | 0.0604 | 0.648 | 0.843 | 0.438 | 0.2 |

## Interpretation

DroneVehicle has substantial true collaboration opportunity: oracle trigger
rate stays around `0.44-0.46` and oracle mean utility is about `0.092`.

The main failure mode is not lack of utility. Several calibrated policies reach
mean utility around `0.058-0.061`, close to always-`B2_RECALL`, and capture about
`0.63-0.66` of oracle utility. The failure is trigger discipline: the same
policies usually trigger on `0.84-1.00` of images and keep false-trigger rates
around `0.44-0.56`.

`target_light_b2_vs_none` confirms that the current target signal mostly learns
"use B2 often". It improves from utility `0.0465` zero-shot to `0.0576` at 40%
target calibration, but its trigger rate rises to `0.982` and false-trigger
rate remains `0.536`.

The previous safest VisDrone hybrid classifier
`image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated`
continues to be too conservative on DroneVehicle. It keeps false triggers lower
than the high-utility policies, but captures only `0.09-0.14` of oracle utility.

## Failed Attempts / Caveats

- The run was interrupted once. Re-running the driver resumed safely and filled
  only the incomplete `fraction_040_seed_051` and missing
  `fraction_040_seed_073` runs.
- Sandbox NVIDIA warnings appeared in child logs, for example
  `NvRmMemInitNvmap failed`; no new detector inference was needed because
  latent caches were reused.
- Success rate is strict and requires all four success criteria per seed. A few
  policies pass on one or two seeds, but no non-oracle policy is stable enough
  across seeds.

## Decision

Calibration helps utility but does not yet produce a paper-grade online
trigger. The next selector step should target abstention / OOD gating or
explicit trigger-budget calibration rather than only increasing the target
calibration fraction.

## Next Actions

- [ ] Add a trigger-budget or false-trigger-constrained threshold selection
      mode.
- [ ] Evaluate `target_light_b2_vs_none` with a validation-selected maximum
      trigger rate.
- [ ] Add an abstention / OOD gate that sends suspicious target-domain samples
      to `none` unless predicted gain clears a higher threshold.
- [ ] Re-run the same curve on a larger DroneVehicle split after the gate is
      implemented.
