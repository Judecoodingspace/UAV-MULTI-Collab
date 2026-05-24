# exp_20260506_001_action_specific_guard

## Purpose

Add action-specific guards to the communication selector so high-risk
`B2_RECALL` decisions can be vetoed without disabling conservative
`B3_TUNED` fallback decisions.

This follows the selector sensitivity and learned-policy discussion:

- `B2_RECALL` is recall-first and should be guarded more strictly.
- `B3_TUNED` is balanced and should remain available as a downgrade/fallback.
- A single global `min_delta_precision` guard is too blunt because it suppresses
  all actions equally.

## Implementation

Updated:

```text
src/swarm_selection/communication_selector.py
src/swarm_selection/__init__.py
scripts/run_communication_selection_matrix.py
tests/test_communication_selector.py
```

New core type:

```text
ActionGuard
```

Guard fields:

```text
min_delta_precision
min_delta_recall
min_delta_small_recall
min_predicted_delta_quality
min_utility
```

New matrix CLI flags:

```text
--action-min-delta-precision ACTION=VALUE
--action-min-delta-recall ACTION=VALUE
--action-min-delta-small-recall ACTION=VALUE
--action-min-predicted-quality ACTION=VALUE
--action-min-utility ACTION=VALUE
```

The flags are repeatable. Defaults preserve the old behavior.

## Smoke Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_communication_selection_matrix.py \
  --communication-bank-csv \
    outputs/communication_selector/20260429_visdrone_b3_tuned_precision_schema/communication_cost_quality_bank.csv \
    outputs/communication_selector/20260429_visdrone_b2_recall_precision_penalty050/communication_cost_quality_bank.csv \
  --action-id B3_TUNED B2_RECALL \
  --precision-penalty-weight 0.5 \
  --action-min-delta-precision B2_RECALL=-0.10 \
  --output-dir outputs/communication_selector/action_guard_smoke_b2_precision010
```

## Smoke Output

```text
outputs/communication_selector/action_guard_smoke_b2_precision010/
```

Overall selected action distribution:

| Action | Count | Fraction |
| --- | ---: | ---: |
| `B2_RECALL` | 4 | 0.142857 |
| `B3_TUNED` | 12 | 0.428571 |
| `none` | 12 | 0.428571 |

By degradation:

| Degradation | Selected Action |
| --- | --- |
| `clean` | `B3_TUNED` |
| `blur_heavy` | `none` |
| `dark_heavy` | `none` |
| `downscale_0.25` | `B3_TUNED` |
| `fog` | `none` |
| `mixed` | `B2_RECALL` |
| `occlusion` | `B3_TUNED` |

The candidate CSV records vetoed `B2_RECALL` rows with:

```text
action_guard_delta_precision_failed
```

## Interpretation

The guard now supports the intended action-specific safety behavior:

- `B2_RECALL` can be vetoed when its precision drop is too large.
- `B3_TUNED` remains selectable in the same degradation/fleet row.
- The selector can downgrade from recall-first to balanced behavior instead of
  falling directly to `none`.

The smoke threshold `B2_RECALL=-0.10` is not a final calibrated value. It is a
functional check showing that the mechanism works. A formal sweep should tune
the per-action guard thresholds.

## Verification

```bash
python -m py_compile scripts/run_communication_selection_matrix.py src/swarm_selection/communication_selector.py
env YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests -p 'test_communication_selector.py'
```

Result:

```text
Ran 8 tests in 0.003s
OK
```

## Next Actions

- [ ] Run a small per-action guard sweep for `B2_RECALL` precision threshold.
- [ ] Add `B2_RECALL` utility and recall guards if precision alone is too
      coarse.
- [ ] Compare guarded matrix results against the previous unguarded
      `precision_penalty_weight = 0.5` baseline.
