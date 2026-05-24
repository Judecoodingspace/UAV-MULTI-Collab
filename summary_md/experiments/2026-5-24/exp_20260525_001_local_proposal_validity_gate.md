# exp_20260525_001_local_proposal_validity_gate

## Purpose

Implement the first deployable gate after the view-relevance audit:

> Before asking whether source2 can support a low-confidence local proposal,
> decide whether the source1 local proposal itself is likely to be a real
> target.

This experiment deliberately avoids support/ReID features in the selected gate.
The primary evaluation is one row per local candidate, not one row per
local-support pair.

## Hypothesis

Lightweight local proposal features can predict `local_valid` well enough to
serve as a conservative first-stage gate. The gate should pass only if:

- held-out `301-400` and `401-500` local-valid AUC are both at least `0.72`;
- a threshold can satisfy precision `>=0.86` on `201-250`, `251-300`, and
  `301-400`;
- source2 support would only be considered after this local-validity gate.

## Setup

- Device: CPU table probe; no detector or ReID inference is run.
- CUDA / torch: not used.
- Dataset: M3OT `1/rgb` target and `2/rgb` support candidate rows.
- Candidate source:
  `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv`
- Audit source:
  `outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/proposal_support_relevance.csv`
- Pair rows: `2464`
- Deduplicated local candidate rows: `1232`
- Train frames: `1-200`
- Threshold candidate blocks: `201-250`, `251-300`
- Validation guard: `301-400`
- Test blocks: `401-500`, `501-600`
- Precision guard: `0.86`
- AUC guard: `0.72`

## Command

```bash
python scripts/run_m3ot_local_proposal_validity_gate.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --audit-csv outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/proposal_support_relevance.csv \
  --output-dir outputs/m3ot_reid/exp_20260525_001_local_proposal_validity_gate \
  --frame-start 1 \
  --frame-end 600 \
  --support-high-conf 0.50 \
  --precision-guard 0.86 \
  --auc-guard 0.72
```

## Output

```text
outputs/m3ot_reid/exp_20260525_001_local_proposal_validity_gate/
```

Key files:

```text
local_validity_feature_auc.csv
local_validity_gate_summary.csv
local_validity_model_metrics.csv
local_validity_scores.csv
local_validity_threshold_audit.csv
selected_gate_summary.csv
run_metadata.json
```

## Key Metrics

Selected gate:

```text
feature_set = local_temporal
threshold = 0.73
experiment_pass = 1
```

Primary local-candidate metrics:

| Split | Rows | Positive Rate | AUC | Precision | Recall | F1 | Pass Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train 1-200 | 442 | 0.364253 | 0.895228 | 0.857143 | 0.484472 | 0.619048 | 0.205882 |
| threshold 201-250 | 274 | 0.671533 | 0.927053 | 0.978495 | 0.494565 | 0.657040 | 0.339416 |
| threshold 251-300 | 154 | 0.467532 | 0.854336 | 0.888889 | 0.333333 | 0.484848 | 0.175325 |
| validation 301-400 | 216 | 0.379630 | 0.906443 | 0.875000 | 0.341463 | 0.491228 | 0.148148 |
| test 401-500 | 114 | 0.184211 | 0.948285 | 1.000000 | 0.380952 | 0.551724 | 0.070175 |
| test 501-600 | 32 | 0.062500 | 0.866667 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

Feature-set summary:

| Feature Set | Feature Count | Threshold | Threshold Guard | AUC Guard | Experiment Pass | Validation AUC | Test 401-500 AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local_basic` | 5 | 0.99 | 0 | 1 | 0 | 0.838551 | 0.797235 |
| `local_temporal` | 13 | 0.73 | 1 | 1 | 1 | 0.906443 | 0.948285 |
| `local_temporal_context` | 16 | 0.77 | 1 | 1 | 1 | 0.905533 | 0.932924 |

## Interpretation

The local proposal-validity direction is validated as a conservative first
stage. The selected `local_temporal` gate passes the AUC and multi-block
precision criteria without using source2 support or ReID matching features.

The result changes the promotion logic from:

```text
low-confidence local proposal + support evidence -> promote
```

to:

```text
local proposal validity gate -> then consider view relevance / support evidence
```

This is a better causal order. A support UAV should not be asked to justify a
local proposal until the local proposal has passed a basic validity check.

## Caveats

- The gate is intentionally conservative. On `401-500`, it keeps only `8/114`
  local candidates, but all kept candidates are valid.
- On `501-600`, there are only `2` positive local candidates after deduping, and
  the selected threshold keeps none. This block should be treated as
  prevalence-limited evidence, not as a recall claim.
- `local_basic` has good AUC but cannot satisfy the precision guard. Temporal
  persistence is what makes the conservative threshold viable.
- `local_temporal_context` also passes, but the selected gate is
  `local_temporal` because it is simpler and avoids candidate-density context
  that may depend on the pair-generation protocol.
- This is still a post-detector gate. It cannot recover targets for which the
  detector produced no low-confidence proposal.

## Decision

Accepted as the next first-stage gate. Future source2 support, view relevance,
or ReID evidence should only be applied after a local candidate passes this
gate.

## Verification

```bash
python -m py_compile scripts/run_m3ot_local_proposal_validity_gate.py tests/test_m3ot_local_proposal_validity_gate.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_local_proposal_validity_gate.py tests/test_m3ot_view_relevance_predictor_probe.py
```

Result:

```text
4 passed
```

## Next Actions

- [ ] Integrate the selected local-validity gate before view relevance/support
      matching in an offline promotion simulation.
- [ ] Report recall tradeoff explicitly because the accepted gate is
      high-precision and conservative.
- [ ] Treat `501-600` as a sparse-positive stress block, not as proof of
      full-sequence recall coverage.
