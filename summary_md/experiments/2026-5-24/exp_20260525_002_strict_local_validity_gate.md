# exp_20260525_002_strict_local_validity_gate

## Purpose

Check whether the accepted `local_temporal@0.73` gate from
`exp_20260525_001` is truly deployable before source2 support matching.

The previous gate passed, but some of its temporal fields may have been derived
from support/ReID promotion history. This experiment recomputes strictly
source1-only local tracklet features and compares them against the previous
feature set as a leakage reference.

## Hypothesis

Strict source1-only local temporal persistence can recover enough local
proposal-validity signal to become the first-stage gate:

- `301-400` AUC `>= 0.72`
- `401-500` AUC `>= 0.72`
- selected threshold has precision `>= 0.86` on `201-250`, `251-300`, and
  `301-400`
- validation recall and `401-500` recall are both `>= 0.25`

## Setup

- Device: CPU table probe.
- CUDA / torch: not used.
- Dataset: M3OT `1/rgb` target and `2/rgb` support candidate rows.
- Candidate source:
  `outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv`
- Audit source:
  `outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/proposal_support_relevance.csv`
- Pair rows: `2464`
- Deduplicated local candidate rows: `1232`
- Source1-only local track IoU scan: `0.10`, `0.30`, `0.50`
- Train frames: `1-200`
- Threshold candidate blocks: `201-250`, `251-300`
- Validation guard: `301-400`
- Test blocks: `401-500`, `501-600`
- Precision guard: `0.86`
- AUC guard: `0.72`
- Recall guard: `0.25`

## Command

```bash
python scripts/run_m3ot_local_proposal_validity_gate.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --audit-csv outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/proposal_support_relevance.csv \
  --output-dir outputs/m3ot_reid/exp_20260525_002_strict_local_validity_gate \
  --frame-start 1 \
  --frame-end 600 \
  --support-high-conf 0.50 \
  --precision-guard 0.86 \
  --auc-guard 0.72 \
  --recall-guard 0.25
```

## Output

```text
outputs/m3ot_reid/exp_20260525_002_strict_local_validity_gate/
```

Key files:

```text
strict_local_candidate_features.csv
strict_local_feature_auc.csv
strict_local_model_metrics.csv
strict_local_threshold_audit.csv
strict_local_gate_summary.csv
leakage_comparison_summary.csv
strict_local_feature_timing.csv
selected_gate_summary.csv
run_metadata.json
```

## Key Metrics

Selected gate:

```text
selected_feature_set = none
experiment_pass = 0
```

Local-candidate summary:

| Feature Kind | Feature Set | Threshold Guard | AUC Guard | Recall Guard | Experiment Pass | Validation AUC | Test 401-500 AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| local basic | `local_basic` | 0 | 1 | 0 | 0 | 0.838551 | 0.797235 |
| leaky reference | `leaky_reference_local_temporal` | 1 | 1 | 1 | 0 | 0.906443 | 0.948285 |
| leaky reference | `leaky_reference_local_temporal_context` | 1 | 1 | 1 | 0 | 0.905533 | 0.932924 |
| strict source1 only | `strict_local_tracklet_iou010` | 0 | 1 | 0 | 0 | 0.834365 | 0.798771 |
| strict source1 only | `strict_local_tracklet_iou030` | 0 | 1 | 0 | 0 | 0.814252 | 0.778290 |
| strict source1 only | `strict_local_tracklet_iou050` | 0 | 1 | 0 | 0 | 0.777576 | 0.786994 |

Strict feature extraction timing:

| Feature Set | ms / frame |
| --- | ---: |
| `strict_local_tracklet_iou010` | 0.638862 |
| `strict_local_tracklet_iou030` | 0.702734 |
| `strict_local_tracklet_iou050` | 0.860331 |

## Interpretation

This is a useful negative result. Strict source1-only features have acceptable
ranking AUC, but no strict feature set can satisfy the multi-block precision
guard with non-empty predictions. In contrast, the old `local_temporal` feature
set still passes as a leaky reference.

The difference means the previous `local_temporal@0.73` gate should not be
claimed as a clean pre-support deployable local gate. It likely benefits from
features coupled to support/ReID promotion history.

The source1-only local tracklet features are cheap enough for Jetson
deployment, but they are not sufficient as the first-stage validity gate under
the current precision requirement.

## Decision

Rejected as a deployable strict local-validity gate.

Do not integrate `local_temporal@0.73` before support matching. Treat it as a
diagnostic upper reference, not as a clean first-stage gate.

## Failed Attempts / Caveats

- `501-600` remains a sparse-positive block and is report-only.
- The strict source1-only gate fails threshold selection, not AUC ranking.
- A weaker precision guard could select a threshold, but that would violate the
  stated purpose of preventing false promotions before support matching.

## Verification

```bash
python -m py_compile scripts/run_m3ot_local_proposal_validity_gate.py tests/test_m3ot_local_proposal_validity_gate.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_local_proposal_validity_gate.py
```

Result:

```text
3 passed
```

## Next Actions

- [ ] Stop treating current pseudo-temporal local gate as deployable first
      stage.
- [ ] Redesign local validity around detector/proposal quality that is available
      before support matching, or move the problem earlier into detector
      training/proposal generation.
- [ ] If keeping post-detector gating, evaluate it as a conservative risk
      filter with explicit recall loss, not as a standalone promotion solution.
