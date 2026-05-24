# exp_20260429_001_communication_selector_bank

## Purpose

Build the first communication-aware integration layer above `B3_TUNED` semantic
fusion.

This experiment does not re-run YOLO inference. It converts the validated
`B3_TUNED - B0` VisDrone formal deltas into a selector-readable representation
bank, then applies a minimal incremental utility:

```text
utility = predicted_delta_quality
          - lambda_latency * extra_latency_ms
          - lambda_payload * extra_payload_bytes
```

## Setup

- Source experiment:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/`
- Source CSV:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/_analysis/delta_vs_b0.csv`
- Source action in CSV: `B3`
- Selector action id: `B3_TUNED`
- Baseline action: implicit `none / local_only` with zero incremental utility
- Predicted quality: `delta_f1`
- Lambda latency: `0.0002` per ms
- Lambda payload: `0.0000005` per byte

## Command

```bash
python scripts/build_communication_representation_bank.py
```

## Output

```text
outputs/communication_selector/20260429_visdrone_b3_tuned/
```

Files:

- `communication_cost_quality_bank.csv`
- `communication_selector_decisions.csv`
- `communication_utility_sweep.csv`

## Bank Rows

| Scenario | Action | Delta F1 | Delta Recall | Delta Small Recall | Extra Latency ms | Extra Payload Bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| clean | B3_TUNED | 0.008930 | 0.018218 | 0.018182 | 12.860027 | 4172.770000 |
| blur_heavy | B3_TUNED | 0.000208 | 0.017207 | 0.017045 | 20.666385 | 7323.270000 |
| dark_heavy | B3_TUNED | 0.005533 | 0.014170 | 0.015909 | 11.311557 | 3847.120000 |
| downscale_0.25 | B3_TUNED | 0.018251 | 0.028340 | 0.031818 | 12.002197 | 4461.350000 |
| fog | B3_TUNED | 0.000000 | 0.000000 | 0.000000 | 3.100595 | 249.560000 |
| occlusion | B3_TUNED | 0.026645 | 0.046559 | 0.042046 | 11.888440 | 3717.830000 |
| mixed | B3_TUNED | 0.009945 | 0.020243 | 0.020454 | 13.163979 | 4581.400000 |

## Selector Result

Default light-cost utility selected `B3_TUNED` in `5 / 7` scenarios.

| Scenario | Selected Action | Utility | Reason |
| --- | --- | ---: | --- |
| clean | B3_TUNED | 0.004272 | positive incremental utility |
| blur_heavy | none | -0.007587 | cost exceeds predicted gain |
| dark_heavy | B3_TUNED | 0.001347 | positive incremental utility |
| downscale_0.25 | B3_TUNED | 0.013620 | positive incremental utility |
| fog | none | -0.000745 | cost exceeds predicted gain |
| occlusion | B3_TUNED | 0.022408 | positive incremental utility |
| mixed | B3_TUNED | 0.005022 | positive incremental utility |

## Utility Sweep

The script also writes a small sweep:

- `quality_only`: triggers `B3_TUNED` for all positive-F1 scenarios except fog
- `light_cost`: triggers `B3_TUNED` for clean, dark, downscale, occlusion, mixed
- `strict_cost`: triggers `B3_TUNED` only for downscale and occlusion

This confirms the intended selector behavior: `B3_TUNED` becomes an optional
semantic communication action, not an always-on replacement for local detection.

## Interpretation

This is the first systems bridge from semantic-fusion evidence to
communication-aware decision-making.

The result distinguishes scenarios:

- `occlusion` and `downscale_0.25` are robust trigger candidates because their
  incremental F1 gain remains positive even under stricter cost penalties.
- `fog` should not trigger because the semantic-fusion gain is zero.
- `blur_heavy` has recall gain but almost no F1 gain and high extra cost, so it
  is rejected by the F1-based light-cost selector.
- `clean`, `dark_heavy`, and `mixed` are cost-sensitive trigger candidates.

## Caveats

- This is not a learned selector yet.
- `predicted_delta_quality` is currently the measured per-scenario `delta_f1`,
  not a model prediction from image/link features.
- The pseudo multi-UAV views from the backend-fusion experiment remain the
  source of the semantic-fusion deltas.
- Link and queue are represented only through the cost lambdas in this first
  version; a future version should use actual link/queue estimates per UAV pair.

## Decision

Keep this integration layer as the minimum paper-facing baseline for
communication-aware semantic fusion selection.

## Next Actions

- [ ] Add link/queue-conditioned cost scaling from the swarm scenario layer.
- [ ] Replace measured scenario labels with a learned or rule-based semantic
      gain predictor.
- [ ] Add `back_uav_id` and front-to-back link choice into the communication
      selector action space.
