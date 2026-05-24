# Current Project Status

This file is the rolling handoff for future Codex sessions. Read it after
`README.md` and before planning new experiments.

## Current Research Focus

The project has moved from proving whether split YOLO beats `full_local` or
`full_offload` on latency/energy, to testing multi-UAV backend semantic fusion:

- front-side UAV sends `bbox_only` or `proposal_all / proposal_rich` metadata
- back-side UAV/backend performs semantic review/fusion
- the main metric is detection quality under degradation, especially recall and
  small-object recall
- phase-1 and phase-2 split/offload results are now cost baselines

Current selector-facing action vocabulary:

```text
none / local_only
B3_TUNED   balanced proposal-rich backend augment
B2_RECALL  recall-first backend review with explicit precision penalty
```

## Latest Update 2026-05-24

Implemented and ran `exp_20260524_006_temporal_proposal_quality_gate`.

Changed files:

```text
scripts/train_m3ot_proposal_quality_head.py
tests/test_m3ot_proposal_quality_head.py
summary_md/experiments/2026-5-24/exp_20260524_006_temporal_proposal_quality_gate.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
```

New output:

```text
outputs/m3ot_reid/exp_20260524_006_temporal_proposal_quality_gate/
```

Key result: past-only source1 temporal proposal features improve ranking and
negative rejection but still fail the strict deployment guard. Best diagnostic
row is `temporal_elastic`: test `401-500` AUC `0.848298`, positive retention
`0.985195`, negative reject `0.424370`, but kept precision `0.842348 < 0.86`.
Stress `501-600` precision remains about `0.36`.

Decision: temporal consistency is useful evidence but not yet a deployable
pre-support gate. Do not integrate it into fusion before solving precision
drift or the `501-600` failure mode.

## Active Main Scripts

```text
scripts/run_backend_review_experiment.py
scripts/build_communication_representation_bank.py
scripts/run_communication_selection_scenario.py
scripts/run_communication_selection_matrix.py
scripts/run_multi_front_assignment_scenario.py
scripts/train_m3ot_yolo_reid_head.py
scripts/train_m3ot_proposal_reid_head.py
scripts/evaluate_m3ot_reid_proposal_association.py
scripts/run_m3ot_reid_gated_fusion.py
```

Primary backend-fusion strategies:

- `B0 bbox_only_post_nms`
- `B1 proposal_rich_low_conf`
- `B2 proposal_rich_backend_review`
- `B3 proposal_rich_backend_augment`

Selector-layer aliases currently used in paper-facing tables:

- `B3_TUNED`
- `B2_RECALL`

## Current Weights and Class Mapping

Use:

```text
weights/best.pt
```

Do not use `weights/yolov8n.pt` for the current backend-fusion quality
experiments unless explicitly running a COCO baseline.

Current checked mapping:

- `weights/best.pt` uses VisDrone-style classes
- predicted `car` class is `3`
- task_3 GT `car` class is `0`
- VisDrone GT `car` class is `3`

For task_3:

```text
--gt-category-id 0
--pred-class-id 3
--target-class-id 3
```

For VisDrone:

```text
--gt-category-id 3
--pred-class-id 3
--target-class-id 3
```

For converted DroneVehicle RGB single-class vehicle GT:

```text
--gt-category-id 0
--pred-class-id 3
--target-class-id 3
```

## Current Datasets

Small in-project smoke/stability set:

```text
data/task_3_dataset_2026_04_14_13_03_27_ultralytics yolo detection 1.0/
```

Image split:

```text
images/train
labels/train
```

Larger validation set for current backend-fusion conclusions:

```text
data/visdrone_det_yolo/
```

Split:

```text
images/val
labels/val
```

Current converted VisDrone val inventory:

- images: `548`
- labels: `548`
- boxes: `38759`
- ignored raw rows: `1410`

DroneVehicle RGB external validation set:

```text
data/dronevehicle_yolo/
```

Raw source:

```text
data/DroneVehicle_raw/val/val/valimg
data/DroneVehicle_raw/val/val/vallabel
```

Converted split:

```text
images/val
labels/val
```

Current converted DroneVehicle RGB val inventory:

- images: `1469`
- labels: `1469`
- boxes: `22462`
- empty labels: `27`
- class map: `0=vehicle`
- conversion script: `scripts/convert_dronevehicle_to_yolo.py`
- conversion mode: symlinked RGB images, XML `polygon`/`bndbox` to axis-aligned YOLO boxes
- skipped missing-box objects: `1`
- clipped boxes: `1`

M3OT true-source / RGB-IR current dataset state:

```text
data/M3OT -> /home/nvidia/datasets/M3OT_raw/M3OT
data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml
```

M3OT YOLO conversion:

- source labels: per-sequence MOT `gt/gt.txt`
- class map: `0=vehicle`
- images: symlinked into `data/m3ot_yolo_vehicle_mot/images/...`
- train images: `17261`
- val images: `2400`
- total boxes: `249826`
- bad labels: `0`
- important: `train.txt` and `val.txt` must point to the YOLO symlink image
  paths, not resolved raw M3OT paths, because Ultralytics derives labels by
  replacing `/images/` with `/labels/`

Latest M3OT detector smoke:

```text
summary_md/experiments/2026-5-17/exp_20260517_007_m3ot_detector_finetune_smoke.md
outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/
```

One-epoch balanced subset:

- start weights: `weights/best.pt`
- train images: `256`
- val images: `128`
- device: `cuda:0`
- saved:
  `outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/weights/best.pt`
  and `last.pt`
- val subset metrics: precision `0.64958`, recall `0.73750`, mAP50
  `0.68183`, mAP50-95 `0.34960`
- caveat: the `yolo` command ended with an Ultralytics logger
  `IndexError: 1` after successful validation and checkpoint save when using
  `YOLO_CONFIG_DIR=/tmp`; future runs should use a deeper config path such as
  `/tmp/ultralytics/config`

Current M3OT conclusion:

- raw image-space B2/B3 association is invalid for cross-UAV `1/rgb` vs
  `2/rgb`; same target IDs exist but boxes are in different image coordinate
  frames
- same-source RGB/IR is more aligned, but current `weights/best.pt` is too weak
  on IR, especially `1/ir`
- the longer balanced M3OT fine-tune is now complete:
  `summary_md/experiments/2026-5-18/exp_20260518_001_m3ot_balanced_finetune_eval.md`
- aggregate balanced val improved to precision `0.821`, recall `0.793`,
  mAP50 `0.804`, mAP50-95 `0.463`
- `exp_20260518_002` corrected the apparent `1/ir` zero-TP failure: the
  original `data/M3OT/Annotations/1/ir/val_cocoformat.json` points to `1-09T`,
  while the evaluated stream is `1-08T`
- with sequence-local MOT-derived GT, fine-tuned `1/ir` B0 over all 600 val
  frames is precision `0.806674`, recall `0.750803`, F1 `0.777737`
- `exp_20260518_003` implemented a cross-UAV mapped-association harness for
  M3OT `1/rgb` + `2/rgb`, including `identity`, `affine`, and `poly2`
  `2/rgb -> 1/rgb` box mappings learned from calibration GT track pairs
- the global mapping hypothesis failed: on frames `301-600`, test pass rate is
  `0.0` for identity/affine/poly2 and median normalized center distance remains
  about `9.94-11.08`
- the mapped fusion CLI now emits `B2_RECALL_IMAGE`, `B2_RECALL_MAPPED`,
  `B3_TUNED_IMAGE`, and `B3_TUNED_MAPPED`, but no formal mapped fusion matrix
  should be run with the failed global mapping
- `exp_20260518_004` tested appearance-aware association with GT crop pairs from
  M3OT `1/rgb` + `2/rgb`
- simple RGB/HSV/edge histograms have real but limited cross-UAV association
  signal: full n600 `combined` AUC `0.694796`, top-1 `0.413245`; n100 was much
  stronger with AUC `0.885366`, top-1 `0.789474`
- `exp_20260518_005` tested whether simple appearance can work as a Top-k
  shortlist; full n600 still failed the planned threshold with `combined`
  Top-3 `0.441943`, Top-5 `0.553863`, MRR `0.427682`
- `exp_20260518_006` tested YOLO ROI mean/max pooled embeddings from layers
  `15/18/21`; this also failed on full n600, with best row `l15` AUC
  `0.629867`, Top-3 `0.395806`, Top-5 `0.520751`, MRR `0.348036`
- `exp_20260519_001` trained lightweight ReID heads on frozen YOLO `l15` ROI
  features; this is the first positive YOLO-latent association result:
  `gem_proj` on frames `301-600` achieved AUC `0.790948`, Rank-1 `0.376959`,
  Rank-5 `0.832288`, mAP/MRR `0.568072`
- compared with the same experiment's resized-ROI `meanmax_l2` baseline,
  `gem_proj` improves AUC by `+0.098747`, Rank-1 by `+0.116771`, Rank-5 by
  `+0.061128`, and mAP by `+0.102624`
- GeM alone did not solve the problem: `gem_l2` was effectively flat versus
  `meanmax_l2`; the gain comes from the supervised projection head
- attention and part-based variants are useful ablations but not current
  winners: `attn_gem_proj` and `part_attn_gem_proj` did not beat `gem_proj` on
  Rank-1, Rank-5, mAP, or AUC
- `exp_20260519_002` validated `gem_proj` beyond the first GT ROI run:
  seed-11 stability repeat produced AUC `0.799697`, Rank-1 `0.389498`,
  Rank-5 `0.840125`, mAP/MRR `0.575345`
- the detector-proposal probe also passed: B0 `gem_proj` on frames `301-600`
  reached AUC `0.786262`, Rank-1 `0.333333`, Rank-5 `0.822397`, mAP/MRR
  `0.536469`; B1 `gem_proj` reached AUC `0.786487`, Rank-1 `0.298765`,
  Rank-5 `0.772016`, mAP/MRR `0.499424`
- B0 proposal association is currently stronger than B1 because B1 adds more
  low-confidence clutter; the first ReID-gated fusion should start with B0 or
  high-quality B1 proposals rather than all low-confidence proposals
- `exp_20260519_003` implemented the first ReID-gated fusion experiment:
  `2/rgb` is used only as semantic support, and final promoted boxes come from
  base `1/rgb` local proposals
- ReID-gated fusion is safer than image-space B2 but not yet a strong final
  fusion result: best balanced row `REID_B3_TUNED@0.75` gives F1 `0.795571`
  versus B0 `0.795396`, recall `0.849864` versus B0 `0.848954`, and precision
  `0.747798` versus B0 `0.748196`
- recall-first `REID_B2_RECALL@0.55` improves recall to `0.858963` versus B0
  `0.848954`, but F1 drops to `0.792944` and precision drops to `0.736349`
- direct low-confidence B1 has recall headroom (`0.894904`) but too much FP
  pressure; the remaining bottleneck is proposal-quality calibration and
  hard-negative ReID training, not merely cross-source association
- `exp_20260519_004` added `scripts/train_m3ot_proposal_reid_head.py` and
  trained detector-proposal ReID heads with matched-only and background-negative
  variants on B1 proposals from frames `1-300`
- proposal-level hard-negative training did not beat the old GT-ROI `gem_proj`
  baseline on the planned association gate: B1 `proposal_matched_gem_proj`
  essentially tied mAP (`0.499543` vs `0.499424`) but dropped Rank-5 by
  `-0.053497`; B1 `proposal_bgneg_gem_proj` dropped mAP by `-0.013211`
- do not run another final B2/B3 fusion sweep with the proposal-trained heads
  from `exp_20260519_004`; the next step is temporal/track-aware support or
  stronger proposal-quality calibration
- `exp_20260519_005` added proposal-quality, mutual-nearest-neighbor, and
  hard temporal-persistence gates to `scripts/run_m3ot_reid_gated_fusion.py`
- quality gating is a real but weak improvement: `REID_B3_TUNED_Q@0.65` and
  `REID_B3_TUNED_QM@0.65` reach F1 `0.796005` versus B0 `0.795396`, with
  recall `0.852138` and precision `0.746810`
- mutual nearest neighbor adds no extra filtering after quality in the tested
  setting; Q and QM rows are identical
- hard temporal persistence is too strict: B3 `QMT` promotes nothing and B2
  `QMT` only keeps tiny gains, so the next temporal version should use soft
  accumulated tracklet support rather than a hard count
- next step is not more global polynomial fitting, handcrafted histograms, naive
  YOLO ROI pooling, simple proposal-level hard-negative ReID, or OSNet/ResNet18
  as the immediate mainline; first replace hard temporal gating with soft
  tracklet support

## CUDA Status

CUDA works on the Jetson when commands are run outside the restricted Codex
sandbox.

Validated outside sandbox:

```text
torch.cuda.is_available() == True
device name: Orin
```

The default Codex sandbox can hide `/dev/nvmap` and `/dev/nvhost-*gpu`, causing
`NvRmMemInitNvmap failed`. This is a sandbox device visibility issue, not a
Jetson CUDA or PyTorch failure.

Formal Jetson experiments should use:

```text
--device cuda:0
```

CPU runs are only for command smoke/debug unless explicitly labeled as CPU
baselines.

## Validated Smoke Output

CUDA smoke:

```text
outputs/backend_review_smoke/mixed_best_car_cuda/
```

Setup:

- `weights/best.pt`
- task_3 dataset
- `mixed` degradation
- `max-images=3`
- `device=cuda:0`
- `gt-category-id=0`
- `pred-class-id=3`
- `target-class-id=3`

Observed smoke metrics:

| Action | F1 | Recall | Small Recall | Mean Latency ms | Mean Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.849315 | 0.815789 | 0.818182 | 46.003637 | 1500.000000 |
| B1 | 0.849315 | 0.815789 | 0.818182 | 45.521557 | 1537.000000 |
| B2 | 0.868421 | 0.868421 | 0.878788 | 52.020565 | 4491.333333 |
| B3 | 0.864865 | 0.842105 | 0.848485 | 51.682197 | 4491.333333 |

This is a smoke result only, not a paper conclusion.

DroneVehicle RGB CUDA smoke:

```text
outputs/backend_review_smoke/dronevehicle_rgb_clean_best_n20_cuda/
```

Setup:

- `weights/best.pt`
- converted DroneVehicle RGB val
- `clean` scenario
- `max-images=20`
- `device=cuda:0`
- `gt-category-id=0`
- `pred-class-id=3`
- `target-class-id=3`
- `skip-split`

Observed smoke metrics:

| Action | F1 | Recall | Small Recall | Mean Latency ms | Mean Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.463320 | 0.307692 | 0.312500 | 42.722926 | 486.050000 |
| B1 | 0.463320 | 0.307692 | 0.312500 | 42.516981 | 736.400000 |
| B2 | 0.563574 | 0.420513 | 0.427083 | 47.263680 | 2372.050000 |
| B3 | 0.581081 | 0.441026 | 0.447917 | 47.312637 | 2372.050000 |

This is a clean `n=20` external-data smoke only. It confirms the converted
DroneVehicle RGB dataset is wired into the existing backend-fusion pipeline;
it is not a formal policy conclusion.

DroneVehicle RGB calibration smokes:

```text
outputs/backend_review_smoke/dronevehicle_rgb_clean_car_only_gt_best_n20_cuda/
outputs/backend_review_smoke/dronevehicle_rgb_clean_all_vehicle_pred_best_n20_cuda/
```

Purpose:

- `car_only_gt`: keep only DroneVehicle XML `car` GT, evaluate VisDrone `car=3`
- `all_vehicle_pred`: keep all DroneVehicle vehicle GT, evaluate merged VisDrone
  vehicle prediction classes `car=3, van=4, truck=5, bus=8`

Observed `clean`, `max-images=20`, `cuda:0`, `skip-split` metrics:

| Calibration | Action | F1 | Recall | Small Recall | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| all GT + car pred | B0 | 0.463320 | 0.307692 | 0.312500 | original smoke |
| all GT + car pred | B3 | 0.581081 | 0.441026 | 0.447917 | original smoke |
| car-only GT + car pred | B0 | 0.495652 | 0.343373 | 0.343373 | removes non-car GT |
| car-only GT + car pred | B3 | 0.621723 | 0.500000 | 0.500000 | removes non-car GT |
| all GT + vehicle pred | B0 | 0.604167 | 0.446154 | 0.437500 | merges pred classes 3/4/5/8 |
| all GT + vehicle pred | B3 | 0.680723 | 0.579487 | 0.572917 | merges pred classes 3/4/5/8 |

Interpretation:

- merging DroneVehicle `truck/bus/freight` into GT while evaluating only
  VisDrone `car=3` does depress recall
- the larger issue remains detector/domain mismatch: even car-only GT with
  raw/no-added-degradation DroneVehicle RGB reaches only `B0` recall `0.343373`
- the fairer all-vehicle merged evaluation improves recall substantially, but
  still leaves many false negatives on this external dataset
- all values are `n=20` calibration smokes, not formal policy conclusions

DroneVehicle RGB raw/no-added-degradation all-vehicle `n=100`:

```text
summary_md/experiments/2026-5-7/exp_20260507_002_dronevehicle_rgb_clean_all_vehicle_n100.md
outputs/backend_review/20260507_dronevehicle_rgb_clean_all_vehicle_pred_best_n100/
```

Setup:

- `weights/best.pt`
- converted DroneVehicle RGB val
- internal `clean` scenario, meaning no added synthetic degradation
- `max-images=100`
- `device=cuda:0`
- `gt-category-id=0`
- `target-class-ids=3 4 5 8`
- `skip-split`

Observed metrics:

| Action | F1 | Precision | Recall | Small Recall | Mean Latency ms | Mean Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 43.619214 | 1088.270000 |
| B1 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 43.219396 | 1296.290000 |
| B2 | 0.711809 | 0.734899 | 0.690126 | 0.696544 | 48.446527 | 4156.990000 |
| B3 | 0.781011 | 0.759682 | 0.803571 | 0.809935 | 48.586459 | 4156.990000 |

Interpretation:

- the first `n=20` smoke was not representative; raw all-vehicle `B0` recall
  rises from `0.446154` to `0.743697` at `n=100`
- `weights/best.pt` is usable on this raw/no-added-degradation DroneVehicle RGB
  subset under fair vehicle mapping, but night/dark/real-degradation subsets
  still need validation
- `B3` remains recall-first: recall improves by about `+0.0599`, but F1 drops
  because false positives more than double
- `B2` is too aggressive for this raw DroneVehicle RGB subset

Correction / updated DroneVehicle RGB semantic-fusion run:

```text
summary_md/experiments/2026-5-7/exp_20260507_003_dronevehicle_rgb_b2recall_b3tuned_n100.md
outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n100_b2recall_b3tuned/
```

This reruns the same DroneVehicle RGB `n=100` all-vehicle setting with the
documented semantic actions:

- `B2_RECALL`: recall-first backend review row
- `B3_TUNED`: tuned balanced backend augment thresholds

Tuned backend parameters:

```text
cluster_iou_thres=0.30
center_dist_diag_factor=0.30
review_multi_source_score_thres=0.80
review_min_support_sources=2
support_bonus_per_extra_source=0.05
augment_conflict_iou_thres=0.40
```

Observed metrics:

| Action | F1 | Precision | Recall | Small Recall | Mean Latency ms | Mean Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 43.713828 | 1088.270000 |
| B1 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 43.406054 | 1296.290000 |
| B2_RECALL | 0.782123 | 0.757129 | 0.808824 | 0.815335 | 48.986321 | 4156.990000 |
| B3_TUNED | 0.797342 | 0.843091 | 0.756303 | 0.761339 | 49.131879 | 4156.990000 |

Interpretation:

- the earlier `B2 < B3 recall` issue was caused by comparing original/default
  `B2/B3`, not the documented `B2_RECALL/B3_TUNED` operating points
- `B2_RECALL` is the recall-first row on DroneVehicle RGB: recall `0.808824`
  and small recall `0.815335`
- `B3_TUNED` is the lower-FP balanced semantic augmentation row: FP `134`
  instead of original B3's `242`, with recall slightly above B0
- internal `degradation_scenario=clean` should be described as raw/no-added
  synthetic degradation DroneVehicle RGB, because DroneVehicle itself may
  contain real day/night/dark imaging conditions

## Current Backend-Fusion Mainline

Main tuned formal result:

```text
summary_md/experiments/2026-4-28/exp_20260428_004_backend_fusion_visdrone_tuned_formal_n100.md
outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/
```

Current validated mainline:

- `B3_TUNED` is the balanced semantic-fusion strategy
- `B2` remains a stronger recall-first reference
- split-feature execution is not the current main paper contribution

Non-fog 6-scenario VisDrone formal mean for `B3_TUNED` vs `B0`:

| Delta Precision | Delta Recall | Delta F1 | Delta Small Recall | Delta Latency ms | Delta Payload Bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -0.003590 | +0.024123 | +0.011585 | +0.024242 | +13.648764 | +4683.956667 |

Interpretation:

- this supports a balanced quality-improvement claim
- it is no longer correct to frame the project as "split YOLO vs full local"

## ROI Fallback Status

Negative-result cards:

```text
summary_md/experiments/2026-4-28/exp_20260428_005_roi_fallback_pilot.md
summary_md/experiments/2026-4-28/exp_20260428_006_roi_triggered_subset_eval.md
summary_md/experiments/2026-4-28/exp_20260428_007_roi_changed_subset_and_v2_pilot.md
```

Current conclusion:

- ROI changed-subset analysis is useful and should be kept
- rule-based ROI feature fallback did not outperform `B3_TUNED`
- do not continue tuning this heuristic path as the mainline

## Communication-Aware Selector Progression

### exp_20260429_001 Communication Selector Bank

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_001_communication_selector_bank.md
```

Outputs:

```text
outputs/communication_selector/20260429_visdrone_b3_tuned/
```

Main result:

- converted `B3_TUNED - B0` VisDrone deltas into a selector-readable bank
- under light-cost utility, `B3_TUNED` is selected in `5 / 7` degradation
  scenarios
- robust trigger regimes: `downscale_0.25`, `occlusion`
- robust reject regimes: `fog`
- cost-sensitive regimes: `clean`, `dark_heavy`, `mixed`

### exp_20260429_002 Pair-Level Communication Selector

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_002_pair_level_communication_selector.md
```

Main result:

- added front/back UAV pair selection with A2A transmission and queue-delay
  costs
- in the queue-tradeoff scenario, the selector prefers the farther idle back
  UAV over the closer busy UAV when queue delay dominates
- this is the first selector layer that chooses not only whether to trigger
  collaboration, but also where to send the metadata

### exp_20260429_003 Fleet x Degradation Matrix

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_003_communication_selector_matrix.md
```

Outputs:

```text
outputs/communication_selector/matrix_20260429_b3_tuned/
```

Main result:

```text
selection_rows = 28
candidate_rows = 140
trigger_count = 17 / 28
```

Stable trigger cases:

- `clean`
- `downscale_0.25`
- `mixed`
- `occlusion`

Stable rejection cases:

- `blur_heavy`
- `fog`

Borderline case:

- `dark_heavy`

### exp_20260429_004 Monte Carlo Occupancy Sampling

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_004_monte_carlo_occupancy_sampling.md
```

Outputs:

```text
outputs/communication_selector/matrix_20260429_b3_tuned_mc500/
```

Main result:

```text
sampled decisions = 14000
B3_TUNED trigger count = 6827
B3_TUNED trigger rate = 0.487643
```

Robust trigger regimes:

- `downscale_0.25`
- `occlusion`

Robust rejection regimes:

- `blur_heavy`
- `fog`

Queue-sensitive regimes:

- `clean`
- `mixed`
- `dark_heavy`

### exp_20260429_005 B2_RECALL Multi-Action Selector

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_005_b2_recall_multi_action_selector.md
```

Outputs:

```text
outputs/communication_selector/20260429_visdrone_b3_tuned_precision_schema/
outputs/communication_selector/20260429_visdrone_b2_recall_precision_penalty050/
outputs/communication_selector/matrix_20260429_b3_b2_recall_penalty050/
outputs/communication_selector/matrix_20260429_b3_b2_recall_penalty050_mc500/
```

Action set:

```text
none / local_only
B3_TUNED
B2_RECALL
```

`B2_RECALL` definition:

```text
predicted_delta_quality = 0.5 * delta_recall + 0.5 * delta_small_recall
precision_penalty = 0.5 * max(0, -delta_precision)
```

Deterministic matrix:

```text
selection rows = 28
candidate rows = 280
trigger count = 16 / 28
```

Selected action distribution:

| Action | Count | Fraction |
| --- | ---: | ---: |
| `B2_RECALL` | 12 | 0.428571 |
| `B3_TUNED` | 4 | 0.142857 |
| `none` | 12 | 0.428571 |

By degradation:

| Degradation | Selected Action |
| --- | --- |
| clean | `B3_TUNED` |
| blur_heavy | `none` |
| dark_heavy | `none` |
| downscale_0.25 | `B2_RECALL` |
| fog | `none` |
| mixed | `B2_RECALL` |
| occlusion | `B2_RECALL` |

Monte Carlo occupancy sampling:

```text
samples = 14000
trigger count = 6980 / 14000
trigger rate = 0.498571
```

MC selected action distribution:

| Action | Count | Fraction |
| --- | ---: | ---: |
| `B2_RECALL` | 6000 | 0.428571 |
| `B3_TUNED` | 980 | 0.070000 |
| `none` | 7020 | 0.501429 |

Interpretation:

- `B2_RECALL` is viable only when precision loss is explicitly penalized
- at the current `0.5` penalty, `B2_RECALL` is used for
  `downscale_0.25 / mixed / occlusion`
- `B3_TUNED` remains the balanced action and appears mainly in `clean`

### exp_20260429_006 Multi-Action Selector Sensitivity Sweep

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_006_multi_action_selector_sensitivity.md
```

Output root:

```text
outputs/communication_selector/exp_20260429_006_multi_action_selector_sensitivity/
```

This selector-only sweep reused the existing formal VisDrone delta table and the
two communication banks from `exp_20260429_005`. No YOLO inference was rerun.

Completed sweep:

```text
precision_penalty_weight = 0.0, 0.25, 0.5, 0.75, 1.0
```

Fixed selector costs:

```text
lambda_latency = 0.0002
lambda_payload = 0.0000005
```

Monte Carlo setting:

```text
500 occupancy samples per fleet scenario, seed 123
```

Aggregated summary CSVs:

```text
outputs/communication_selector/exp_20260429_006_multi_action_selector_sensitivity/deterministic_penalty_summary.csv
outputs/communication_selector/exp_20260429_006_multi_action_selector_sensitivity/monte_carlo_penalty_summary.csv
outputs/communication_selector/exp_20260429_006_multi_action_selector_sensitivity/deterministic_selected_action_by_degradation.csv
outputs/communication_selector/exp_20260429_006_multi_action_selector_sensitivity/monte_carlo_selected_action_by_degradation.csv
```

Deterministic overall selected action distribution:

| Precision Penalty | Trigger Count / 28 | `B2_RECALL` | `B3_TUNED` | `none` |
| --- | ---: | ---: | ---: | ---: |
| `0.00` | 25 | 25 | 0 | 3 |
| `0.25` | 24 | 24 | 0 | 4 |
| `0.50` | 16 | 12 | 4 | 12 |
| `0.75` | 16 | 4 | 12 | 12 |
| `1.00` | 16 | 0 | 16 | 12 |

Monte Carlo overall selected action distribution:

| Precision Penalty | Trigger Count / 14000 | `B2_RECALL` | `B3_TUNED` | `none` |
| --- | ---: | ---: | ---: | ---: |
| `0.00` | 12308 | 12308 | 0 | 1692 |
| `0.25` | 12000 | 12000 | 0 | 2000 |
| `0.50` | 6980 | 6000 | 980 | 7020 |
| `0.75` | 6392 | 1412 | 4980 | 7608 |
| `1.00` | 6365 | 0 | 6365 | 7635 |

Deterministic operating-region summary:

| Precision Penalty | clean | blur_heavy | dark_heavy | downscale_0.25 | fog | mixed | occlusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0.00` | `B2_RECALL` | `B2_RECALL` | `B2_RECALL` | `B2_RECALL` | mostly `none` | `B2_RECALL` | `B2_RECALL` |
| `0.25` | `B2_RECALL` | `B2_RECALL` | `B2_RECALL` | `B2_RECALL` | `none` | `B2_RECALL` | `B2_RECALL` |
| `0.50` | `B3_TUNED` | `none` | `none` | `B2_RECALL` | `none` | `B2_RECALL` | `B2_RECALL` |
| `0.75` | `B3_TUNED` | `none` | `none` | `B3_TUNED` | `none` | `B2_RECALL` | `B3_TUNED` |
| `1.00` | `B3_TUNED` | `none` | `none` | `B3_TUNED` | `none` | `B3_TUNED` | `B3_TUNED` |

Interpretation:

- the selector is not brittle around `precision_penalty_weight = 0.5`
- the sweep shows a smooth transition from recall-first (`0.0/0.25`) to
  balanced-only (`0.75/1.0`) behavior
- `0.5` is the only tested operating point where `B2_RECALL`, `B3_TUNED`, and
  `none` all appear with non-degenerate roles
- `downscale_0.25` and `occlusion` remain collaboration-worthy across the whole
  sweep; only the chosen action changes
- `blur_heavy`, `dark_heavy`, and `fog` are reject regimes once the precision
  penalty becomes moderate
- `mixed` is a boundary regime: it stays `B2_RECALL` at `0.5`, remains partly
  recall-first at `0.75` under MC queues, and flips to `B3_TUNED` at `1.0`
- `clean` is not a robust always-trigger regime under Monte Carlo queues; from
  `0.5` upward it becomes `B3_TUNED` vs `none`, not `B2_RECALL`

### exp_20260429_007 Communication Cost Sensitivity Sweep

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_007_cost_sensitivity.md
```

Output root:

```text
outputs/communication_selector/exp_20260429_007_cost_sensitivity/
```

This selector-only sweep fixed the precision penalty at the current default
midpoint and swept latency/payload utility weights.

Fixed selector setting:

```text
precision_penalty_weight = 0.5
```

Completed grid:

```text
lambda_latency = 0, 0.0001, 0.0002, 0.0004, 0.0008
lambda_payload = 0, 0.00000025, 0.0000005, 0.000001, 0.000002
```

Runs completed:

```text
25 deterministic selector matrices
25 Monte Carlo selector matrices
500 occupancy samples per fleet scenario, seed 123
```

Aggregated summary CSVs:

```text
outputs/communication_selector/exp_20260429_007_cost_sensitivity/deterministic_cost_summary.csv
outputs/communication_selector/exp_20260429_007_cost_sensitivity/monte_carlo_cost_summary.csv
outputs/communication_selector/exp_20260429_007_cost_sensitivity/deterministic_selected_action_by_degradation.csv
outputs/communication_selector/exp_20260429_007_cost_sensitivity/monte_carlo_selected_action_by_degradation.csv
outputs/communication_selector/exp_20260429_007_cost_sensitivity/deterministic_trigger_summary_by_degradation.csv
outputs/communication_selector/exp_20260429_007_cost_sensitivity/monte_carlo_trigger_summary_by_degradation.csv
```

Representative operating points:

| Mode | Lambda Latency | Lambda Payload | Trigger Rate | `B2_RECALL` | `B3_TUNED` | `none` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| deterministic | 0 | 0 | 0.714286 | 0.428571 | 0.285714 | 0.285714 |
| deterministic | 0.0002 | 0.0000005 | 0.571429 | 0.428571 | 0.142857 | 0.428571 |
| deterministic | 0.0008 | 0.000002 | 0.357143 | 0.357143 | 0.000000 | 0.642857 |
| Monte Carlo | 0 | 0 | 0.714286 | 0.428571 | 0.285714 | 0.285714 |
| Monte Carlo | 0.0002 | 0.0000005 | 0.498571 | 0.428571 | 0.070000 | 0.501429 |
| Monte Carlo | 0.0008 | 0.000002 | 0.193357 | 0.193357 | 0.000000 | 0.806643 |

Operating-region conclusion:

- `B2_RECALL` is robust for `downscale_0.25`, `mixed`, and `occlusion`;
  under Monte Carlo, the mean trigger rates across the grid are `0.868`,
  `0.879`, and `0.958`.
- `B3_TUNED` mainly occupies the low-cost `clean` region and disappears as
  latency/payload costs rise.
- `blur_heavy` and `fog` are stable reject regimes across the whole grid.
- `dark_heavy` is mostly reject and only triggers under low-cost conditions.
- Increasing communication cost shifts the selector monotonically toward
  `none`, while preserving interpretable degraded-scene recall-first regions.

### exp_20260429_008 Image-Level Gain Prediction Pilot

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_008_image_level_gain_prediction.md
```

Output root:

```text
outputs/communication_selector/exp_20260429_008_image_level_gain_prediction/
```

New script:

```text
scripts/run_image_level_gain_prediction.py
```

Purpose:

- build per-image utility labels from `backend_review_detail.csv` and VisDrone
  YOLO GT
- compare scenario-level lookup against image-level utility prediction
- test whether B0/B1 pre-collaboration detection features can replace or
  improve scenario-level semantic-gain lookup

Setup:

```text
source backend root = outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/
GT = data/visdrone_det_yolo/
GT split = val
GT class = 3
pred class = 3
precision_penalty_weight = 0.5
lambda_latency = 0.0002
lambda_payload = 0.0000005
split by image_name = 60% train / 20% validation / 20% test
seed = 123
```

Output files:

```text
config.json
image_level_samples.csv
policy_summary.csv
policy_by_degradation.csv
policy_selection_detail.csv
ridge_feature_weights.csv
```

Test-set policy summary:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `always_none` | 0.000000 | 0.000000 | 0.707143 | 0.000000 |
| `always_b2_recall` | 0.006943 | 0.201978 | 0.242857 | 1.000000 |
| `scenario_bank_lookup` | 0.010535 | 0.306476 | 0.514286 | 0.571429 |
| `image_ridge_no_scenario` | 0.009918 | 0.288510 | 0.442857 | 0.685714 |
| `image_ridge_with_scenario` | 0.013273 | 0.386110 | 0.378571 | 0.750000 |
| `oracle_per_image` | 0.034375 | 1.000000 | 1.000000 | 0.292857 |

Interpretation:

- image-level oracle has large headroom over scenario-level lookup, so
  per-image selection is worth pursuing
- `image_ridge_with_scenario` beats formal `scenario_bank_lookup`, showing that
  per-image features add value when degradation state is available or estimated
- `image_ridge_no_scenario` does not yet beat the formal scenario bank, meaning
  B0/B1 detection statistics alone are not enough to replace degradation-state
  knowledge
- next image-level work should add explicit online visual-state features:
  blur, brightness, contrast, haze/fog proxy, and occlusion proxy

### exp_20260429_009 Visual-State Feature Pilot

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_009_visual_state_features.md
```

Output root:

```text
outputs/communication_selector/exp_20260429_009_visual_state_features/
```

Updated script:

```text
scripts/run_image_level_gain_prediction.py
```

New online visual-state features:

```text
brightness, contrast, Laplacian blur, edge density, saturation/value stats,
dark-channel haze proxy, black/dark/bright pixel fractions, occlusion proxy
```

Compared image-level policies:

- `image_ridge_detection_no_scenario`: B0/B1 detection statistics only
- `image_ridge_visual_no_scenario`: B0/B1 detection statistics plus `img_*`
  visual-state features
- `image_ridge_with_scenario`: B0/B1 detection statistics plus `img_*`
  features plus scenario one-hot
- `scenario_bank_lookup`
- `oracle_per_image`

Test-set summary:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.010535 | 0.306476 | 0.514286 | 0.571429 |
| `image_ridge_detection_no_scenario` | 0.009918 | 0.288510 | 0.442857 | 0.685714 |
| `image_ridge_visual_no_scenario` | 0.007239 | 0.210583 | 0.442857 | 0.642857 |
| `image_ridge_with_scenario` | 0.014255 | 0.414688 | 0.464286 | 0.671429 |
| `oracle_per_image` | 0.034375 | 1.000000 | 1.000000 | 0.292857 |

Interpretation:

- hand-crafted visual proxies did not improve the no-scenario online selector
  in this pilot
- `image_ridge_with_scenario` improved over `scenario_bank_lookup`, so
  per-image features are useful when degradation state is available or
  estimated
- the current no-scenario model still does not replace scenario/degradation
  state
- the oracle gap remains large, so image-level selection remains worth pursuing
  with stronger state estimation or nonlinear models

### exp_20260429_010 LOSO State / Threshold / Tree Follow-Up

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_010_loso_state_threshold_tree.md
```

Output root:

```text
outputs/communication_selector/exp_20260429_010_loso_state_threshold_tree/
```

Updated script:

```text
scripts/run_image_level_gain_prediction.py
```

New evaluator additions:

- leave-one-scenario-out (LOSO) generalization evaluation
- online degradation-state estimator from `img_*` visual features using a
  normalized nearest-centroid model
- validation-selected predicted-utility trigger thresholds
- dependency-free shallow regression-tree utility policies

Base random test split:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.010535 | 0.306476 | 0.514286 | 0.571429 |
| `image_ridge_detection_no_scenario` | 0.009918 | 0.288510 | 0.442857 | 0.685714 |
| `image_ridge_visual_no_scenario` | 0.007239 | 0.210583 | 0.442857 | 0.642857 |
| `image_ridge_visual_estimated_state_calibrated` | 0.012280 | 0.357239 | 0.442857 | 0.635714 |
| `image_ridge_with_scenario` | 0.014255 | 0.414688 | 0.464286 | 0.671429 |
| `oracle_per_image` | 0.034375 | 1.000000 | 1.000000 | 0.292857 |

LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.009727 | 0.278968 | 0.491429 | 0.571429 |
| `image_ridge_detection_no_scenario` | 0.011838 | 0.339497 | 0.398571 | 0.750000 |
| `image_ridge_visual_no_scenario` | 0.009863 | 0.282865 | 0.451429 | 0.634286 |
| `image_ridge_visual_no_scenario_calibrated` | 0.011212 | 0.321544 | 0.582857 | 0.462857 |
| `image_ridge_visual_estimated_state` | 0.009833 | 0.281987 | 0.400000 | 0.674286 |
| `image_tree_visual_no_scenario_calibrated` | 0.008715 | 0.249944 | 0.381429 | 0.651429 |
| `oracle_per_image` | 0.034869 | 1.000000 | 1.000000 | 0.258571 |

Interpretation:

- estimated-state features help on the random split, beating
  `scenario_bank_lookup`, but they do not generalize reliably under LOSO
- threshold calibration reduces over-triggering and gives the best balanced
  LOSO no-scenario visual policy
- the highest LOSO mean utility is uncalibrated detection-only ridge, but it
  triggers too often and has negative utility on held-out `blur_heavy`
- the shallow tree policies underperform ridge and are not a mainline result
- the deployable no-scenario selector still needs a stronger state estimator or
  better utility-prediction model

### exp_20260429_011 Learned State / Guard / Paper Plots

Experiment card:

```text
summary_md/experiments/2026-4-29/exp_20260429_011_learned_state_guard_plots.md
```

Output root:

```text
outputs/communication_selector/exp_20260429_011_learned_state_guard_plots/
```

Updated script:

```text
scripts/run_image_level_gain_prediction.py
```

New evaluator additions:

- learned softmax degradation-state estimator over online `img_*` features
- learned-state utility predictor policies
- conservative blur-like guard policy
- dependency-free SVG paper plots

Paper plot outputs:

```text
paper_plots/policy_capture_random_vs_loso.svg
paper_plots/policy_trigger_random_vs_loso.svg
paper_plots/loso_capture_by_heldout_scenario.svg
```

Random test split:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.010535 | 0.306476 | 0.514286 | 0.571429 |
| `image_ridge_visual_estimated_state_calibrated` | 0.012280 | 0.357239 | 0.442857 | 0.635714 |
| `image_ridge_visual_learned_state` | 0.012809 | 0.372630 | 0.442857 | 0.692857 |
| `image_ridge_visual_learned_state_calibrated` | 0.011389 | 0.331314 | 0.571429 | 0.492857 |
| `image_ridge_with_scenario` | 0.014255 | 0.414688 | 0.464286 | 0.671429 |

LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.009727 | 0.278968 | 0.491429 | 0.571429 |
| `image_ridge_visual_no_scenario_calibrated` | 0.011212 | 0.321544 | 0.582857 | 0.462857 |
| `image_ridge_visual_learned_state` | 0.009820 | 0.281617 | 0.452857 | 0.600000 |
| `image_ridge_visual_learned_state_calibrated` | 0.010409 | 0.298512 | 0.620000 | 0.360000 |
| `image_ridge_visual_learned_state_blur_guard` | 0.006895 | 0.197749 | 0.667143 | 0.245714 |

Interpretation:

- learned state improves over nearest-centroid state on the random split
- LOSO learned-state calibrated is above scenario bank, but still below the
  calibrated visual no-scenario baseline
- learned state partly mitigates held-out `blur_heavy` damage
  (`-0.001686` mean utility vs `-0.015448` for visual no-scenario calibrated)
- the fixed blur guard is too conservative and hurts aggregate utility
- current best label-free LOSO policy remains
  `image_ridge_visual_no_scenario_calibrated`

### exp_20260430_001 Action-Specific Calibration

Experiment card:

```text
summary_md/experiments/2026-4-30/exp_20260430_001_action_specific_calibration.md
```

Output root:

```text
outputs/communication_selector/exp_20260430_001_action_specific_calibration/
```

Updated script:

```text
scripts/run_image_level_gain_prediction.py
```

New evaluator additions:

- per-action predicted-utility threshold calibration for `B2_RECALL` and
  `B3_TUNED`
- validation grid search over `(threshold_B2, threshold_B3)`
- action-calibrated variants for detection-only, visual, estimated-state,
  learned-state, and scenario-aware ridge policies

LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.009727 | 0.278968 | 0.491429 | 0.571429 |
| `image_ridge_visual_no_scenario_calibrated` | 0.011212 | 0.321544 | 0.582857 | 0.462857 |
| `image_ridge_visual_no_scenario_action_calibrated` | 0.007146 | 0.204926 | 0.532857 | 0.467143 |
| `image_ridge_visual_learned_state_calibrated` | 0.010409 | 0.298512 | 0.620000 | 0.360000 |
| `image_ridge_visual_learned_state_action_calibrated` | 0.010725 | 0.307568 | 0.655714 | 0.322857 |
| `oracle_per_image` | 0.034869 | 1.000000 | 1.000000 | 0.258571 |

Interpretation:

- per-action calibration slightly improves learned-state
  (`0.010409 -> 0.010725` mean utility) but still does not beat the current
  best label-free LOSO baseline, `visual calibrated` (`0.011212`)
- learned-state action calibration remains safer on held-out `blur_heavy`
  (`-0.001686` mean utility vs `-0.015448` for visual calibrated)
- the gain lost on `downscale_0.25` and `occlusion` is larger than the blur
  safety gain, so the aggregate still trails visual calibrated
- visual action calibration is a negative result (`0.007146`), suggesting that
  per-action thresholds can overfit validation regimes and harm the already
  useful visual ridge ranking

Decision:

- do not replace `image_ridge_visual_no_scenario_calibrated` with per-action
  calibration
- keep `image_ridge_visual_learned_state_action_calibrated` as a small positive
  learned-state ablation
- next selector experiment should use visual calibrated as the base predictor
  and apply learned-state/OOD indicators only as a high-risk guard

### exp_20260430_002 Uncertainty Guard Hybrid

Experiment card:

```text
summary_md/experiments/2026-4-30/exp_20260430_002_uncertainty_guard_hybrid.md
```

Output root:

```text
outputs/communication_selector/exp_20260430_002_uncertainty_guard_hybrid/
```

Updated script:

```text
scripts/run_image_level_gain_prediction.py
```

New evaluator additions:

- visual calibrated + learned-state threshold-raising guards
- visual calibrated + learned-state hard-veto guards
- visual calibrated + OOD-distance threshold/veto guards

Best new hybrid:

```text
image_ridge_visual_learned_none_veto_calibrated
```

Definition:

- use `image_ridge_visual_no_scenario_calibrated` as the primary utility
  predictor
- run `image_ridge_visual_learned_state_calibrated` as an independent risk
  guard
- if learned-state calibrated selects `none`, veto the visual trigger
- otherwise keep the visual calibrated decision

LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.009727 | 0.278968 | 0.491429 | 0.571429 |
| `image_ridge_visual_learned_state_calibrated` | 0.010409 | 0.298512 | 0.620000 | 0.360000 |
| `image_ridge_visual_learned_state_action_calibrated` | 0.010725 | 0.307568 | 0.655714 | 0.322857 |
| `image_ridge_visual_no_scenario_calibrated` | 0.011212 | 0.321544 | 0.582857 | 0.462857 |
| `image_ridge_visual_learned_low_utility_guard_calibrated` | 0.011042 | 0.316676 | 0.604286 | 0.420000 |
| `image_ridge_visual_ood_distance_veto_calibrated` | 0.011088 | 0.317984 | 0.582857 | 0.448571 |
| `image_ridge_visual_learned_none_veto_calibrated` | 0.011332 | 0.324987 | 0.672857 | 0.295714 |
| `oracle_per_image` | 0.034869 | 1.000000 | 1.000000 | 0.258571 |

Interpretation:

- the learned-state module is more useful as a veto guard than as the primary
  predictor
- this is the first label-free LOSO policy in the image-level sequence to beat
  `visual calibrated`, but the margin is small:
  `0.011332` vs `0.011212`
- the gain comes mainly from reducing held-out `blur_heavy` damage
  (`-0.015448 -> -0.001686`)
- the cost is lower trigger rate and missed opportunities in
  `downscale_0.25`, `mixed`, and `occlusion`

Decision:

- keep `image_ridge_visual_learned_none_veto_calibrated` as the current best
  label-free LOSO selector
- present it as a small positive hybrid-guard ablation, not a fully solved
  learned selector
- next useful step is either a larger validation set or a more selective guard
  that vetoes high-risk `B2_RECALL` while still allowing conservative
  `B3_TUNED`

### exp_20260430_003 Direct Regret-Weighted Action Policy

Experiment card:

```text
summary_md/experiments/2026-4-30/exp_20260430_003_direct_regret_policy.md
```

Output roots:

```text
outputs/communication_selector/exp_20260430_003_direct_regret_policy/
outputs/communication_selector/exp_20260430_003_direct_regret_policy_scale25/
outputs/communication_selector/exp_20260430_003_direct_regret_policy_scale50/
outputs/communication_selector/exp_20260430_003_direct_regret_policy_scale200/
```

Updated script:

```text
scripts/run_image_level_gain_prediction.py
```

New evaluator additions:

- dependency-free multinomial softmax action classifier
- direct classes: `none`, `B2_RECALL`, `B3_TUNED`
- sample weighting modes:
  - uniform
  - oracle-utility weighted
  - regret-margin weighted
- confidence-threshold calibration for direct action policies
- sensitivity over action-classifier weight scale `25 / 50 / 100 / 200`

Primary LOSO aggregate (`weight_scale = 100`):

| Policy | Mean Utility | Oracle Capture | Action Accuracy | Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| `image_ridge_visual_no_scenario_calibrated` | 0.011212 | 0.321544 | 0.582857 | 0.462857 |
| `image_ridge_visual_learned_none_veto_calibrated` | 0.011332 | 0.324987 | 0.672857 | 0.295714 |
| `image_action_visual_regret_weighted` | 0.008556 | 0.245369 | 0.664286 | 0.458571 |
| `image_action_visual_regret_weighted_calibrated` | 0.009862 | 0.282837 | 0.718571 | 0.294286 |
| `image_action_learned_state_regret_weighted` | 0.010867 | 0.311652 | 0.695714 | 0.405714 |
| `image_action_learned_state_regret_weighted_calibrated` | 0.004518 | 0.129571 | 0.708571 | 0.214286 |

Best direct policy across tested weight scales:

| Weight Scale | Policy | Mean Utility | Oracle Capture | Trigger Rate |
| ---: | --- | ---: | ---: | ---: |
| 25 | `image_action_visual_regret_weighted` | 0.010533 | 0.302073 | 0.394286 |
| 50 | `image_action_learned_state_regret_weighted` | 0.009990 | 0.286494 | 0.364286 |
| 100 | `image_action_learned_state_regret_weighted` | 0.010867 | 0.311652 | 0.405714 |
| 200 | `image_action_learned_state_regret_weighted` | 0.010005 | 0.286927 | 0.434286 |

Interpretation:

- direct action classification is a random-split positive but LOSO negative
  result
- it can achieve high action accuracy, but utility still trails the hybrid
  veto policy
- the best direct LOSO policy reaches `0.010867`, below the current best
  `visual + learned-none veto` at `0.011332`
- the primary failure is held-out `blur_heavy` over-triggering; for
  `image_action_learned_state_regret_weighted`, held-out `blur_heavy` utility
  is `-0.029545`

Decision:

- do not replace the current best hybrid with a direct action classifier
- keep `image_ridge_visual_learned_none_veto_calibrated` as the current best
  label-free LOSO selector
- direct action classification should be reported as a diagnostic/ablation:
  direct labels help on random split, but the current feature set is not robust
  under unseen degradation

### exp_20260506_001 Action-Specific Guard

Experiment card:

```text
summary_md/experiments/2026-5-6/exp_20260506_001_action_specific_guard.md
```

Updated files:

```text
src/swarm_selection/communication_selector.py
src/swarm_selection/__init__.py
scripts/run_communication_selection_matrix.py
tests/test_communication_selector.py
```

New selector behavior:

- action-specific guards can be applied without changing default behavior
- supported guard fields are precision, recall, small recall, predicted quality,
  and post-cost utility
- matrix CLI accepts repeatable `ACTION=VALUE` flags:
  `--action-min-delta-precision`, `--action-min-delta-recall`,
  `--action-min-delta-small-recall`, `--action-min-predicted-quality`, and
  `--action-min-utility`

Smoke command:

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

Smoke result:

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

Interpretation:

- this implements the desired action-specific safety path
- high-risk `B2_RECALL` can be vetoed while `B3_TUNED` remains selectable
- the smoke threshold `B2_RECALL=-0.10` is only a functional check, not a final
  calibrated value

### exp_20260506_002 YOLO Latent Image-Level Predictor

Experiment card:

```text
summary_md/experiments/2026-5-6/exp_20260506_002_yolo_latent_image_predictor.md
```

Updated files:

```text
scripts/run_image_level_gain_prediction.py
tests/test_yolo_latent_predictor.py
```

Output:

```text
outputs/communication_selector/exp_20260506_002_yolo_latent_image_predictor/
```

New predictor input:

- YOLO latent feature statistics from `weights/best.pt`
- layers `15`, `18`, `21`
- extracted on `cuda:0`
- cached in `yolo_latent_features.csv`

LOSO aggregate comparison:

| Policy | Mean Utility | Oracle Capture | Trigger Rate |
| --- | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.009727 | 0.278968 | 0.571429 |
| `image_ridge_visual_no_scenario_calibrated` | 0.011212 | 0.321544 | 0.462857 |
| `image_ridge_visual_b2_learned_none_downgrade_calibrated` | 0.012220 | 0.350443 | 0.418571 |
| `image_ridge_yolo_latent_b2_downgrade_calibrated` | 0.013220 | 0.379127 | 0.491429 |
| `image_ridge_yolo_latent_calibrated` | 0.013360 | 0.383148 | 0.504286 |
| `image_ridge_yolo_latent_state_calibrated` | 0.013415 | 0.384715 | 0.485714 |

Interpretation:

- YOLO latent statistics are a positive aggregate result for image-level
  utility prediction.
- This is the first image-level direction that clearly improves LOSO mean
  utility over the visual calibrated and visual guard baselines.
- Held-out `blur_heavy` remains negative (`-0.010306` for the best aggregate
  latent-state policy), so the UAV online trigger is still not solved.
- The next step should combine latent utility capture with action-specific or
  blur/fog-risk guards.

### exp_20260506_003 Latent Guard Safety Sweep

Experiment card:

```text
summary_md/experiments/2026-5-6/exp_20260506_003_latent_guard_safety_sweep.md
```

Updated files:

```text
scripts/run_image_level_gain_prediction.py
tests/test_yolo_latent_predictor.py
```

Output:

```text
outputs/communication_selector/exp_20260506_003_latent_guard_safety_sweep/
```

This run reused the cached latent features from `exp_20260506_002`; it did not
rerun backend detections or YOLO latent extraction.

New guarded latent policies:

```text
image_ridge_yolo_latent_state_ood_guard_calibrated
image_ridge_yolo_latent_state_blur_guard_calibrated
image_ridge_yolo_latent_state_fog_guard_calibrated
image_ridge_yolo_latent_b2_ood_downgrade_calibrated
image_ridge_yolo_latent_b2_blur_downgrade_calibrated
image_ridge_yolo_latent_b2_fog_downgrade_calibrated
```

LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Trigger Rate |
| --- | ---: | ---: | ---: |
| `image_ridge_yolo_latent_state_calibrated` | 0.013415 | 0.384715 | 0.485714 |
| `image_ridge_yolo_latent_state_blur_guard_calibrated` | 0.013633 | 0.390971 | 0.367143 |
| `image_ridge_yolo_latent_state_fog_guard_calibrated` | 0.013312 | 0.381771 | 0.445714 |
| `image_ridge_yolo_latent_state_ood_guard_calibrated` | 0.013178 | 0.377923 | 0.385714 |
| `image_ridge_visual_learned_state_blur_guard` | 0.013875 | 0.397925 | 0.390000 |

Held-out `blur_heavy`:

| Policy | Mean Utility | Trigger Rate |
| --- | ---: | ---: |
| `image_ridge_yolo_latent_state_calibrated` | -0.010306 | 0.620000 |
| `image_ridge_yolo_latent_state_blur_guard_calibrated` | -0.001234 | 0.280000 |
| `oracle_per_image` | 0.016796 | 0.190000 |

Interpretation:

- latent blur guard is the best latent safety candidate so far
- it largely fixes the blur/fog over-trigger failure without reducing aggregate
  utility
- later implementation review found that latent-enabled learned-state feature
  groups could include `latent_*`; use `exp_20260506_004` for the corrected
  pure-visual vs visual+latent comparison
- next useful step is a compact visual+latent hybrid guard, not more tuning of
  hand-only blur thresholds

### exp_20260506_004 Visual + YOLO Latent Hybrid Guard

Experiment card:

```text
summary_md/experiments/2026-5-6/exp_20260506_004_visual_latent_hybrid_guard.md
```

Updated files:

```text
scripts/run_image_level_gain_prediction.py
tests/test_yolo_latent_predictor.py
```

Output:

```text
outputs/communication_selector/exp_20260506_004_visual_latent_hybrid_guard/
```

This run reused the cached latent features from `exp_20260506_002`; it did not
rerun backend detections or YOLO latent extraction.

Important implementation correction:

```text
visual learned-state feature groups now exclude latent_* features
hybrid feature groups explicitly include visual + latent + learned_scenario_* features
```

Feature separation check:

| Policy | Latent Weights | Learned-State Weights | Image Weights |
| --- | ---: | ---: | ---: |
| `image_ridge_visual_learned_state` | 0 | 18 | 34 |
| `image_ridge_visual_yolo_latent_state_calibrated` | 1828 | 18 | 34 |

LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Trigger Rate |
| --- | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.009727 | 0.278968 | 0.571429 |
| `image_ridge_visual_no_scenario_calibrated` | 0.011212 | 0.321544 | 0.462857 |
| `image_ridge_visual_learned_state_blur_guard` | 0.006895 | 0.197749 | 0.245714 |
| `image_ridge_yolo_latent_state_blur_guard_calibrated` | 0.013633 | 0.390971 | 0.367143 |
| `image_ridge_visual_yolo_latent_state_blur_guard_calibrated` | 0.013776 | 0.395082 | 0.357143 |
| `image_action_learned_state_regret_weighted` | 0.010867 | 0.311652 | 0.405714 |
| `image_action_visual_yolo_latent_learned_state_regret_weighted` | 0.015845 | 0.454416 | 0.342857 |
| `oracle_per_image` | 0.034869 | 1.000000 | 0.258571 |

Held-out `blur_heavy`:

| Policy | Mean Utility | Trigger Rate |
| --- | ---: | ---: |
| `image_ridge_yolo_latent_state_blur_guard_calibrated` | -0.001234 | 0.280000 |
| `image_ridge_visual_yolo_latent_state_blur_guard_calibrated` | -0.000714 | 0.190000 |
| `image_action_visual_yolo_latent_learned_state_regret_weighted` | -0.016311 | 0.570000 |
| `oracle_per_image` | 0.016796 | 0.190000 |

Interpretation:

- hybrid action classifier is the strongest aggregate image-level predictor so
  far, but it still over-triggers on held-out `blur_heavy`
- hybrid ridge + blur guard is the safest hybrid trigger so far and improves
  over latent-only blur guard on blur/fog safety
- the next experiment should add a blur/fog safety guard to the high-utility
  hybrid action classifier

### exp_20260506_005 Hybrid Action Guard Sweep

Experiment card:

```text
summary_md/experiments/2026-5-6/exp_20260506_005_hybrid_action_guard_sweep.md
```

Updated files:

```text
scripts/run_image_level_gain_prediction.py
src/detection/degradation.py
scripts/run_backend_review_experiment.py
tests/test_yolo_latent_predictor.py
tests/test_degradation.py
```

Output:

```text
outputs/communication_selector/exp_20260506_005_hybrid_action_guard_sweep/
```

New image-level policies:

```text
image_action_visual_yolo_latent_learned_state_blur_veto_calibrated
image_action_visual_yolo_latent_learned_state_blur_confidence_guard_calibrated
image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated
image_action_visual_yolo_latent_learned_state_b2_safe_ridge_downgrade_calibrated
```

New diagnostic CSVs:

```text
false_trigger_detail.csv
false_trigger_summary.csv
loso_false_trigger_detail.csv
loso_false_trigger_summary.csv
```

LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Trigger Rate |
| --- | ---: | ---: | ---: |
| `scenario_bank_lookup` | 0.009727 | 0.278968 | 0.571429 |
| `image_ridge_visual_yolo_latent_state_blur_guard_calibrated` | 0.013776 | 0.395082 | 0.357143 |
| `image_action_visual_yolo_latent_learned_state_regret_weighted` | 0.015845 | 0.454416 | 0.342857 |
| `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.014157 | 0.405996 | 0.195714 |
| `image_action_visual_yolo_latent_learned_state_b2_safe_ridge_downgrade_calibrated` | 0.014469 | 0.414943 | 0.218571 |

Held-out safety cases:

| Policy | Blur Utility | Blur Trigger | Fog Utility | Fog Trigger |
| --- | ---: | ---: | ---: | ---: |
| unguarded hybrid action | -0.016311 | 0.570000 | -0.000036 | 0.070000 |
| safe-ridge veto guard | -0.000558 | 0.130000 | 0.000000 | 0.000000 |
| B2 safe-ridge downgrade | -0.000558 | 0.130000 | -0.000036 | 0.070000 |
| hybrid ridge blur guard | -0.000714 | 0.190000 | 0.000000 | 0.000000 |

Interpretation:

- `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated`
  is the current safe hybrid action-classifier candidate.
- The unguarded hybrid action classifier remains the highest aggregate policy,
  but it is still unsafe on held-out `blur_heavy`.
- The B2 safe-ridge downgrade is slightly stronger in aggregate than safe-ridge
  veto, but it keeps weak `fog` triggers and should remain an ablation.
- Parameterized continuous degradation names are now accepted by the backend
  experiment CLI:
  `blur_kXX` and `fog_sXXX`.

### exp_20260506_006 Continuous Blur/Fog Guard Validation

Experiment card:

```text
summary_md/experiments/2026-5-6/exp_20260506_006_continuous_blur_fog_guard_validation.md
```

Backend output:

```text
outputs/backend_review/20260506_visdrone_continuous_blur_fog_n100/
outputs/backend_review_smoke/continuous_blur_k07_best_car_cuda_n2/
```

Predictor outputs:

```text
outputs/communication_selector/exp_20260506_006_continuous_blur_fog_validation/
outputs/communication_selector/exp_20260506_006_continuous_blur_fog_validation_8scenario/
outputs/communication_selector/exp_20260506_006_continuous_blur_fog_validation_8scenario_no_latent/
```

Continuous backend scenarios:

```text
blur_k03 blur_k05 blur_k07 blur_k09
fog_s010 fog_s025 fog_s050 fog_s075
```

Backend quality trend:

| Scenario | B0 F1 | B0 Recall | B0 Small Recall | B2 Recall | B3 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `blur_k03` | 0.762805 | 0.776316 | 0.756818 | 0.831984 | 0.767191 |
| `blur_k05` | 0.710208 | 0.742915 | 0.721591 | 0.801619 | 0.711832 |
| `blur_k07` | 0.648596 | 0.678138 | 0.650000 | 0.748988 | 0.656590 |
| `blur_k09` | 0.596509 | 0.605263 | 0.572727 | 0.669028 | 0.598349 |
| `fog_s010` | 0.067308 | 0.035425 | 0.015909 | 0.082996 | 0.072867 |
| `fog_s025` | 0.016016 | 0.008097 | 0.002273 | 0.018219 | 0.019980 |
| `fog_s050` | 0.000000 | 0.000000 | 0.000000 | 0.002024 | 0.002022 |
| `fog_s075` | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

Completed continuous LOSO:

- full visual+latent 15-scenario and 8-scenario LOSO runs wrote random-split
  outputs but did not write `loso_*` outputs in this environment
- no-latent 8-scenario LOSO completed and should be used only as a continuous
  strength trend check, not as a replacement for the visual+latent fixed-scenario
  main result

No-latent continuous LOSO aggregate:

| Policy | Mean Utility | Oracle Capture | Trigger Rate |
| --- | ---: | ---: | ---: |
| `always_none` | 0.000000 | 0.000000 | 0.000000 |
| `image_action_visual_unweighted_calibrated` | 0.000012 | 0.000706 | 0.062500 |
| `image_ridge_visual_learned_state_blur_guard` | 0.001863 | 0.106730 | 0.257500 |
| `image_ridge_visual_no_scenario_calibrated_blur_guard` | 0.000633 | 0.036285 | 0.178750 |
| `oracle_per_image` | 0.017451 | 1.000000 | 0.162500 |

False-trigger inspection for
`image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` on
held-out `blur_heavy` from `exp_20260506_005`:

- remaining false triggers: `8`
- all selected action: `B2_RECALL`
- mean true B2 utility: `-0.061349`
- mean true B3 utility: `-0.030307`
- mean predicted B2 probability: `0.989746`
- 5 of 8 have zero B2 recall gain and still pay extra precision/cost penalties
- these are not obvious low-Laplacian blur cases, so a simple blur threshold
  misses them

Two-stage guard pilot:

| Policy | Mean Utility | Selected None | Selected B2 | Selected B3 |
| --- | ---: | ---: | ---: | ---: |
| `safe_ridge_veto` | 0.004471 | 144 | 15 | 1 |
| `B2_safe_ridge_downgrade` | 0.004119 | 144 | 14 | 2 |
| post-hoc two-stage guard | 0.007084 | 138 | 20 | 2 |

Interpretation:

- continuous blur still has collaboration opportunities, but the useful region
  changes with strength
- synthetic fog is a detector-domain failure by `fog_s025` and should be
  rejected aggressively at stronger levels
- the existing B2 safe-ridge downgrade is not enough
- a two-stage guard is worth implementing formally, but the current best
  two-stage numbers are post-hoc pilot results and should not be treated as a
  final policy

### exp_20260508_001 DroneVehicle Predictor Transfer n300

Experiment card:

```text
summary_md/experiments/2026-5-8/exp_20260508_001_dronevehicle_predictor_transfer_n300.md
```

Output:

```text
outputs/communication_selector/exp_20260508_001_dronevehicle_predictor_transfer_n300/
```

Implemented true source-to-target transfer mode in:

```text
scripts/run_image_level_gain_prediction.py
tests/test_yolo_latent_predictor.py
```

The normal backend/GT arguments define the source dataset. New
`--transfer-target-*` arguments define the target dataset. The script now writes
separate zero-shot and target-calibrated policy summaries, false-trigger
summaries, and action confusion tables.

Source:

- VisDrone backend root:
  `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100`
- scenarios: `clean`, `blur_heavy`, `dark_heavy`, `downscale_0.25`, `fog`,
  `occlusion`, `mixed`
- samples: `700` source image-scenario samples
- source transfer split: `560` train, `140` validation

Target:

- DroneVehicle backend root:
  `outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n300_b2recall_b3tuned`
- scenario: `clean` code path, meaning raw/no-added-degradation RGB
- target samples: `300`
- GT class: `0=vehicle`
- predicted classes merged as vehicle: `3`, `4`, `5`, `8`

DroneVehicle n300 backend quality:

| Action | F1 | Recall | Small Recall | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B0` | 0.792479 | 0.726692 | 0.734293 | 43.612220 | 1159.683333 |
| `B1` | 0.792479 | 0.726692 | 0.734293 | 43.204190 | 1392.956667 |
| `B2_RECALL` | 0.793303 | 0.809387 | 0.815118 | 48.897550 | 4444.920000 |
| `B3_TUNED` | 0.802099 | 0.756386 | 0.763089 | 49.051853 | 4444.920000 |

Zero-shot target result on all `300` DroneVehicle samples:

| Policy | Mean Utility | Oracle Capture | Oracle Trigger | Predictor Trigger | False Trigger |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle_per_image` | 0.092762 | 1.000000 | 0.443333 | 0.443333 | 0.000000 |
| `always_none` | 0.000000 | 0.000000 | 0.443333 | 0.000000 | 0.000000 |
| `always_b2_recall` | 0.059448 | 0.640868 | 0.443333 | 1.000000 | 0.563333 |
| `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.012520 | 0.134970 | 0.443333 | 0.670000 | 0.413333 |
| `image_ridge_visual_ood_distance_guard_calibrated` | 0.061145 | 0.659162 | 0.443333 | 0.920000 | 0.500000 |

Target-calibrated result with `20%` target validation and `240` target test
samples:

| Policy | Mean Utility | Oracle Capture | Oracle Trigger | Predictor Trigger | False Trigger |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle_per_image` | 0.090038 | 1.000000 | 0.454167 | 0.454167 | 0.000000 |
| `always_b2_recall` | 0.057006 | 0.633125 | 0.454167 | 1.000000 | 0.554167 |
| `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated` | 0.010656 | 0.118354 | 0.454167 | 0.579167 | 0.358333 |
| `image_ridge_with_scenario_calibrated` | 0.064483 | 0.716168 | 0.454167 | 0.841667 | 0.425000 |

Oracle distribution:

- zero-shot target: `122` B2, `11` B3, `167` none
- calibrated target test: `100` B2, `9` B3, `131` none

Interpretation:

- DroneVehicle has real semantic-fusion opportunities: around `44%` oracle
  trigger rate, mostly `B2_RECALL`.
- The current safe VisDrone hybrid action-classifier policy does not transfer:
  zero-shot capture `0.134970`, target-calibrated capture `0.118354`.
- Ridge-style policies can achieve positive utility on DroneVehicle, but mostly
  by over-triggering `B2_RECALL`; false-trigger rates remain too high for a
  paper-grade online selector.
- Treat this as an external-domain calibration problem, not as a solved
  predictor result.

Verification:

```text
python -m py_compile scripts/run_backend_review_experiment.py scripts/run_image_level_gain_prediction.py
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_backend_review.py tests/test_dronevehicle_converter.py tests/test_scale_aware_eval.py tests/test_yolo_latent_predictor.py
```

Result: `30 passed`.

## Current Paper Framing and Selector Direction

Current paper-facing position:

- the mainline is `B3_TUNED` proposal-level semantic fusion
- do not frame the current contribution as split-YOLO execution improvement
- use split/offload results as system cost baselines and optional high-payload
  references

How the old swarm/queue/distance idea should be reused:

- old question: which UAV should execute the full detection task?
- new useful question: after local detection exists, should the system trigger
  collaboration, what semantic representation should be sent, and which back
  UAV/backend should receive it?

Current recommended systems story:

- local full YOLO is the mandatory base path
- collaboration is an opportunistic enhancement path
- the selector should optimize incremental perception gain against extra link,
  queue, latency, and payload cost

Recommended selector action space now supported by code and docs:

- `none`
- `B3_TUNED`
- `B2_RECALL`
- optional `back_uav_id`

## Current Decision

- keep `B3_TUNED` as the balanced semantic-fusion mainline
- keep `B2_RECALL` as the recall-first selector candidate, not the default
  always-on policy
- keep `precision_penalty_weight = 0.5` as the current default operating point
  for the multi-action selector
- keep `image_action_visual_yolo_latent_learned_state_safe_ridge_veto_calibrated`
  as the current safest VisDrone synthetic-degradation image-level hybrid
  action-classifier policy, but do not treat it as externally validated on
  DroneVehicle
- use `exp_20260508_001` as the current external-domain predictor-transfer
  baseline; it shows positive utility opportunities but insufficient
  zero-shot/calibrated trigger quality
- use `exp_20260508_002` as the current target-calibration curve result for
  DroneVehicle n300; it shows calibration improves utility but still does not
  solve over-triggering
- use `exp_20260508_003` as the current cleaner target-domain predictor result;
  it shows trigger-budget calibration reduces false triggers, but visual proxy
  features currently beat detection/proposal and high-dimensional latent groups
- treat strong synthetic fog as a detector-domain failure mode under
  `weights/best.pt`, not as a reliable collaboration opportunity
- do not claim real blur/fog robustness yet; current degradation evidence is
  controlled synthetic VisDrone validation
- present the selector as an operating-region controller, not a single
  hard-coded policy

## Latest Experiment: DroneVehicle Calibration Curve n300

Experiment card:

```text
summary_md/experiments/2026-5-8/exp_20260508_002_dronevehicle_calibration_curve_n300.md
```

Output:

```text
outputs/communication_selector/exp_20260508_002_dronevehicle_calibration_curve_n300/
```

Command:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_transfer_calibration_curve.py
```

The run covered target calibration fractions `0.00`, `0.05`, `0.10`, `0.20`,
and `0.40`, each with seeds `11`, `23`, `37`, `51`, and `73`. The run was
interrupted once, then resumed with the same command; the driver skipped
completed runs and finished the missing `fraction_040` seeds before writing the
aggregate CSVs.

Aggregate files:

```text
calibration_curve_summary.csv
false_trigger_curve_summary.csv
policy_rank_summary.csv
action_confusion_summary.csv
```

Key aggregate results over five seeds:

| Fraction | Policy | Utility | Capture | Trigger | False Trigger |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.00 | `oracle_per_image` | 0.0928 | 1.000 | 0.443 | 0.000 |
| 0.00 | `always_b2_recall` | 0.0594 | 0.641 | 1.000 | 0.563 |
| 0.00 | `target_light_b2_vs_none` | 0.0465 | 0.502 | 0.865 | 0.499 |
| 0.10 | `image_ridge_with_scenario_calibrated` | 0.0606 | 0.663 | 0.895 | 0.491 |
| 0.20 | `image_ridge_with_scenario_action_calibrated` | 0.0608 | 0.657 | 0.892 | 0.478 |
| 0.40 | `image_ridge_with_scenario_action_calibrated` | 0.0604 | 0.648 | 0.843 | 0.438 |
| 0.40 | `target_light_b2_vs_none` | 0.0576 | 0.618 | 0.982 | 0.536 |

Interpretation:

- DroneVehicle has consistent semantic-fusion opportunity: oracle trigger rate
  is around `0.44-0.46`, and oracle utility is around `0.092`.
- Target calibration improves utility and oracle capture, but the high-utility
  policies still trigger too often.
- The strict success criterion is not met stably by any non-oracle policy; the
  best 40% calibrated policies pass only `1/5` seeds.
- The next experiment should constrain trigger rate / false triggers directly,
  not only add more target calibration data.

## Latest Experiment: DroneVehicle Budgeted Gain Prediction n300

Experiment card:

```text
summary_md/experiments/2026-5-8/exp_20260508_003_dronevehicle_budgeted_gain_prediction_n300.md
```

Output:

```text
outputs/communication_selector/exp_20260508_003_dronevehicle_budgeted_gain_prediction_n300/
```

Command:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_dronevehicle_budgeted_gain_prediction.py
```

New standalone script:

```text
scripts/run_dronevehicle_budgeted_gain_prediction.py
tests/test_dronevehicle_budgeted_gain_prediction.py
```

This experiment does not extend the old predictor policy zoo. It uses a compact
pipeline:

```text
feature group -> ridge B2/B3 gain regression -> budget-constrained thresholded argmax
```

Feature groups:

- `V`: image quality proxy only
- `D`: B0/B1 detection and proposal-state features only
- `H`: D + cached YOLO latent + selected image quality proxy

Primary aggregate result at trigger budget `0.60`:

| Fraction | Policy | Utility | Capture | Trigger | False Trigger |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.10 | `ridge_V_budgeted` | 0.0635 | 0.700 | 0.668 | 0.312 |
| 0.10 | `ridge_D_budgeted` | 0.0394 | 0.438 | 0.476 | 0.247 |
| 0.10 | `ridge_H_budgeted` | 0.0317 | 0.350 | 0.453 | 0.250 |
| 0.20 | `ridge_V_budgeted` | 0.0506 | 0.576 | 0.570 | 0.268 |
| 0.40 | `ridge_V_budgeted` | 0.0517 | 0.629 | 0.564 | 0.270 |
| 0.40 | `always_b2_recall` | 0.0493 | 0.595 | 1.000 | 0.572 |

Interpretation:

- Budgeted threshold selection reduces false triggers compared with the previous
  unrestricted calibrated policies.
- The strongest learned setting is `ridge_V_budgeted` at `10%` calibration and
  budget `0.60`: utility `0.0635`, capture `0.700`, false trigger `0.312`.
- The expected feature conclusion did not hold: `D` and `H` did not beat
  visual proxy features on this n300 split.
- `H` likely overfits because raw cached YOLO latent features are high
  dimensional relative to the calibration set.
- The next work should improve detection/proposal features and reduce latent
  dimensionality, not reintroduce many heuristic guards.

## Latest Experiments: DroneVehicle Budgeted Feature Gate

Experiment cards:

```text
summary_md/experiments/2026-5-9/exp_20260509_001_dronevehicle_budgeted_feature_gate_n300.md
summary_md/experiments/2026-5-9/exp_20260509_002_dronevehicle_budgeted_feature_gate_full.md
```

Updated script/test:

```text
scripts/run_dronevehicle_budgeted_gain_prediction.py
tests/test_dronevehicle_budgeted_gain_prediction.py
```

New predictor additions:

- richer B0/B1 score distribution, score-band, grid-density, and proposal-delta
  features
- `ridge_*_false_trigger_constrained` threshold policy
- `ridge_*_hard_topk` batch-budget policy
- compact latent feature group `HC`

Validation:

```text
python -m py_compile scripts/run_dronevehicle_budgeted_gain_prediction.py scripts/run_backend_review_experiment.py
env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_dronevehicle_budgeted_gain_prediction.py tests/test_backend_review.py tests/test_scale_aware_eval.py
```

Result:

```text
16 passed
```

### n300 Feature Gate

Output:

```text
outputs/communication_selector/exp_20260509_001_dronevehicle_budgeted_feature_gate_n300/
```

Setup:

- samples: `300`
- feature groups: `V`, `D`, `H`, `HC`
- fractions: `0.05`, `0.10`, `0.20`, `0.40`
- seeds: `11`, `23`, `37`, `51`, `73`
- budgets: `0.30`, `0.40`, `0.50`, `0.60`, `0.70`
- false-trigger constraint: `0.35`

Best learned rows:

| Fraction | Budget | Policy | Utility | Capture | Trigger | False Trigger |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.10 | 0.60 | `ridge_V_budgeted` | 0.063456 | 0.700096 | 0.668148 | 0.311852 |
| 0.10 | 0.60 | `ridge_V_false_trigger_constrained` | 0.063444 | 0.699968 | 0.666667 | 0.311111 |
| 0.10 | 0.70 | `ridge_V_hard_topk` | 0.063079 | 0.694645 | 0.700000 | 0.328889 |
| 0.20 | 0.70 | `ridge_V_hard_topk` | 0.062518 | 0.714334 | 0.700000 | 0.312500 |

Decision:

- n300 gate is passed.
- Select `ridge_V_hard_topk`, `10%` calibration, budget `0.70` as the clean
  budgeted ranking operating point because it passes `4/5` seeds.
- `V` still beats improved `D` and compact latent `HC`; the expected
  detection/proposal feature advantage is not confirmed.

### Full DroneVehicle Val

Backend output:

```text
outputs/backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned/
```

Predictor output:

```text
outputs/communication_selector/exp_20260509_002_dronevehicle_budgeted_feature_gate_full/
```

Backend run used `cuda:0` outside the restricted sandbox.

Backend full-split quality:

| Action | F1 | Precision | Recall | Small Recall | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.716549 | 0.862034 | 0.613080 | 0.624816 | 43.597331 | 1425.698434 |
| B2_RECALL | 0.716934 | 0.770265 | 0.670510 | 0.683944 | 51.680981 | 5518.807352 |
| B3_TUNED | 0.722269 | 0.841435 | 0.632669 | 0.644431 | 51.920540 | 5518.807352 |

Predictor full-split best learned row:

| Fraction | Budget | Policy | Utility | Capture | Trigger | False Trigger |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.40 | 0.60 | `ridge_V_budgeted` | 0.035154 | 0.610380 | 0.598184 | 0.319410 |

Full-split references at the same operating point:

| Policy | Utility | Capture | Trigger | False Trigger |
| --- | ---: | ---: | ---: | ---: |
| `oracle_per_image` | 0.057573 | 1.000000 | 0.358683 | 0.000000 |
| `always_b2_recall` | 0.023132 | 0.401163 | 1.000000 | 0.652667 |
| `always_none` | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

Decision:

- Full split confirms positive predictor utility and semantic-fusion
  opportunity, but the n300 absolute utility threshold does not scale because
  full-split oracle utility is lower.
- Paper-facing full-split metrics should emphasize oracle-capture percentage
  and false-trigger reduction over always-B2, not the n300 absolute utility
  threshold.
- Do not claim detection/proposal-state features beat visual proxies.

## Current Next Actions

- run a multi-front assignment stress sweep over front count, back count,
- add min-cost flow or ILP for larger assignment scenarios where exhaustive
  global matching is too expensive
- connect image-level semantic-gain predictors to per-front assignment utility
  instead of using fixed scenario labels
- prepare final compact paper tables from the communication-selector
  sensitivity CSVs and image-level selector CSVs
- decide whether `ridge_V_hard_topk` is reported only as a batch-budget ranking
  probe or as a deployable policy
- add lighting/day-night subset analysis for DroneVehicle full val if labels or
  filename metadata are recoverable
- use full-split normalized metrics: oracle capture and false-trigger reduction
  over always-B2
- decide whether to generate a full latent cache before making final claims
  about `H/HC`
- add task-profile utility weights before further guard tuning
- implement a formal two-stage guard with validation-selected high-risk and
  moderate-risk thresholds
- add a real-degradation external check, starting with low-light vehicle or
  hazy UAV data, before making claims about real fog/blur robustness
- later run a per-action guard sweep for `B2_RECALL` precision / utility
  thresholds if selector-layer safety still needs tuning
- try a true small image encoder or frozen CNN embedding if dependencies and
  runtime allow; softmax learned state helped but did not solve LOSO
- later decide whether to add a contextual bandit / offline policy learning
  layer after the one-step selector is stable

## 2026-05-14 Multi-Front Assignment Update

Experiment card:

```text
summary_md/experiments/2026-5-14/exp_20260514_001_multi_front_assignment_greedy_failure.md
```

Output:

```text
outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/
```

Changed files:

```text
src/swarm_selection/communication_assignment.py
scripts/run_multi_front_assignment_scenario.py
configs/fleet_scenarios/semantic_comm_multi_front_contention.json
tests/test_communication_assignment.py
summary_md/experiments/2026-5-14/exp_20260514_001_multi_front_assignment_greedy_failure.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Key deterministic result:

| Algorithm | Accepted | Realized Utility | Regret vs Global | Capacity Violations | Deadline Misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| `independent_greedy` | 4 / 4 | 0.044509 | 0.007652 | 3 | 1 |
| `capacity_aware_greedy` | 2 / 4 | 0.052160 | 0.000000 | 0 | 0 |
| `global_matching` | 2 / 4 | 0.052160 | 0.000000 | 0 | 0 |

Key MC500 result:

| Algorithm | Mean Realized Utility | Mean Accepted | Mean Capacity Violations | Mean Regret |
| --- | ---: | ---: | ---: | ---: |
| `independent_greedy` | 0.042640 | 3.776 | 2.776 | 0.005289 |
| `capacity_aware_greedy` | 0.047754 | 1.992 | 0.000 | 0.000175 |
| `global_matching` | 0.047928 | 1.994 | 0.000 | 0.000000 |

Decision:

- Independent greedy is confirmed as a failure-exposing baseline under
  multi-front contention.
- Capacity-aware greedy is the first practical assignment baseline.
- Global matching is the small-scenario oracle.
- The run did not require CUDA because it reused existing backend-fusion
  deltas and phase-2 performance banks.

Verification:

```text
python -m py_compile src/swarm_selection/communication_assignment.py scripts/run_multi_front_assignment_scenario.py
python -m json.tool configs/fleet_scenarios/semantic_comm_multi_front_contention.json
python -m unittest discover -s tests -p 'test_communication_assignment.py'
python -m unittest discover -s tests -p 'test_communication_selector.py'
python -m unittest discover -s tests
```

All tests passed. The full test run printed Jetson sandbox CUDA/EGL warnings
but still completed with `66` passing tests.

## 2026-05-14 Multi-Front Assignment Stress Sweep

Experiment card:

```text
summary_md/experiments/2026-5-14/exp_20260514_002_multi_front_assignment_stress_sweep.md
```

Output:

```text
outputs/communication_selector/exp_20260514_002_multi_front_assignment_stress_sweep/
```

Changed files:

```text
scripts/run_multi_front_assignment_stress_sweep.py
summary_md/experiments/2026-5-14/exp_20260514_002_multi_front_assignment_stress_sweep.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Sweep grid:

```text
front_count: 2, 3, 4, 5
back_count: 1, 2, 3
back_capacity: 1, 2
deadline_ms: 35, 60, 90
payload_budget_bytes: 4000, 6500, 10000
```

Key outputs:

```text
stress_sweep_algorithm_summary.csv
stress_sweep_comparison.csv
stress_sweep_front_back_summary.csv
stress_sweep_load_ratio_summary.csv
stress_sweep_load_ratio_plot.svg
```

Key result:

| Metric | Value |
| --- | ---: |
| Configurations | 216 |
| Independent failure rate | 0.972222 |
| Capacity-aware close-to-global rate | 0.953704 |
| Mean independent valid regret | 0.009794 |
| Mean capacity-aware regret | 0.000148 |
| Mean independent capacity violations | 1.750000 |
| Mean independent deadline misses | 0.916667 |
| Mean independent payload violations | 1.916667 |

Decision:

- Independent greedy failure is stable across the stress sweep.
- Capacity-aware greedy is a strong practical baseline for this size regime.
- The few capacity-aware not-close cases occur mostly in relaxed-resource
  settings with payload budget `10000`, deadline `60/90 ms`, and back capacity
  `2`; these are exactly where a more global optimizer can exploit spare
  resources better.
- Next algorithmic step is min-cost flow or ILP, then rolling-horizon
  scheduling.

## 2026-05-14 Min-Cost-Flow Assignment Optimizer

Experiment card:

```text
summary_md/experiments/2026-5-14/exp_20260514_003_multi_front_assignment_min_cost_flow.md
```

Output:

```text
outputs/communication_selector/exp_20260514_003_multi_front_assignment_min_cost_flow/
```

Changed files:

```text
src/swarm_selection/communication_assignment.py
src/swarm_selection/__init__.py
scripts/run_multi_front_assignment_stress_sweep.py
tests/test_communication_assignment.py
EXPERIMENT_CONCEPTS.md
summary_md/experiments/2026-5-14/exp_20260514_003_multi_front_assignment_min_cost_flow.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Core implementation:

- Added `min_cost_flow_assignment`.
- Implemented a stdlib-only back-slot min-cost-flow model.
- Each back UAV capacity slot is represented as a service slot, so queue wait
  changes the edge cost.
- Deadline and conservative payload-slot feasibility are filtered before
  solving the flow.
- Exhaustive `global_matching` is now skipped when `front_count` or estimated
  combination count exceeds configured limits.

Formal command:

```bash
python scripts/run_multi_front_assignment_stress_sweep.py \
  --algorithm capacity_aware_greedy global_matching min_cost_flow \
  --max-exhaustive-front-count 5 \
  --max-exhaustive-combinations 200000 \
  --front-count 2 3 4 5 6 8 10 12 16 \
  --back-count 1 2 3 4 6 \
  --back-capacity 1 2 3 \
  --deadline-ms 35 60 90 \
  --payload-budget-bytes 4000 6500 10000 \
  --emit-optimizer-reports \
  --output-dir outputs/communication_selector/exp_20260514_003_multi_front_assignment_min_cost_flow
```

Key outputs:

```text
optimizer_algorithm_summary.csv
optimizer_small_alignment.csv
optimizer_medium_scaling.csv
optimizer_gap_by_constraint.csv
stress_sweep_comparison.csv
```

Key result:

| Metric | Value |
| --- | ---: |
| Configurations | 1215 |
| Algorithm rows | 2970 |
| Small exhaustive-alignment cases | 540 |
| Medium non-exhaustive cases | 675 |
| MCF exact-global rate | 0.948148 |
| Mean MCF gap vs global | 0.000011 |
| Max MCF gap vs global | 0.000209 |
| Mean MCF runtime, all cases | 0.743174 ms |
| Max MCF runtime, all cases | 7.491648 ms |

Decision:

- Accept `min_cost_flow` as the scalable static assignment optimizer.
- Keep exhaustive `global_matching` only for small alignment checks.
- Add ILP later only if future constraints require exact cumulative payload,
  cross-link conflict constraints, or multi-step coupling.
- Next assignment direction is rolling-horizon scheduling.

Verification:

```text
python -m py_compile src/swarm_selection/__init__.py src/swarm_selection/communication_assignment.py scripts/run_multi_front_assignment_stress_sweep.py
python -m unittest discover -s tests -p 'test_communication_assignment.py'
env YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests
```

All tests passed: `70` tests. The full test run printed Jetson sandbox
CUDA/EGL warnings but completed successfully.

## 2026-05-14 Rolling-Horizon Assignment Scheduler

Experiment card:

```text
summary_md/experiments/2026-5-14/exp_20260514_004_multi_front_rolling_horizon_scheduling.md
```

Formal output:

```text
outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling_step10/
```

Negative-control output:

```text
outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling/
```

Changed files:

```text
src/swarm_selection/rolling_assignment.py
src/swarm_selection/__init__.py
scripts/run_multi_front_rolling_horizon_scenario.py
tests/test_rolling_assignment.py
summary_md/experiments/2026-5-14/exp_20260514_004_multi_front_rolling_horizon_scheduling.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Core implementation:

- Added rolling requests, step summaries, request-level summaries, and run
  summaries.
- Added queue residual carryover across time steps.
- Added `reset_min_cost_flow` as an optimism baseline where queue residual is
  deliberately reset each step.
- Added `rolling_capacity_aware_greedy` and `rolling_min_cost_flow`.
- Added a rolling sweep CLI that writes algorithm, step, request, queue,
  comparison, load, and config CSVs.

Formal command:

```bash
python scripts/run_multi_front_rolling_horizon_scenario.py \
  --step-ms 10 \
  --output-dir outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling_step10
```

Key outputs:

```text
rolling_algorithm_summary.csv
rolling_step_detail.csv
rolling_request_detail.csv
rolling_queue_summary.csv
rolling_comparison_summary.csv
rolling_load_summary.csv
rolling_run_config.json
```

Key result, formal `10 ms` step run:

| Algorithm | Mean Accepted | Mean Deadline Miss Rate | Mean Latency ms | Mean Utility |
| --- | ---: | ---: | ---: | ---: |
| `reset_min_cost_flow` | 116.537 | 0.326075 | 21.193 | 2.730606 |
| `rolling_capacity_aware_greedy` | 76.676 | 0.500595 | 54.823 | 1.444895 |
| `rolling_min_cost_flow` | 76.708 | 0.500505 | 54.402 | 1.449950 |

Aggregate comparison:

| Metric | Value |
| --- | ---: |
| Configurations | 432 |
| Algorithm rows | 1296 |
| Mean reset optimism gap vs rolling MCF | 1.280656 |
| Mean reset deadline-miss underestimation | 0.174430 |
| Mean greedy regret vs rolling MCF | 0.005055 |
| Greedy worse than rolling MCF | 260 / 432 |
| Greedy better than rolling MCF | 172 / 432 |

Decision:

- Accept `rolling_min_cost_flow` as the current exact per-step rolling baseline.
- Keep `rolling_capacity_aware_greedy` as the low-complexity online baseline.
- Use `reset_min_cost_flow` only as an optimism reference, not as a realistic
  policy.
- The default `50 ms` run is a negative control: service residuals mostly decay
  before the next step, so reset and rolling MCF are nearly identical.
- Next assignment direction is finite lookahead over 2-5 future steps, plus
  aging/priority rules for old pending requests.

Verification:

```text
python -m py_compile src/swarm_selection/rolling_assignment.py scripts/run_multi_front_rolling_horizon_scenario.py
python -m unittest discover -s tests -p 'test_rolling_assignment.py'
env YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests
```

All tests passed: `75` tests. The full test run printed Jetson sandbox
CUDA/EGL warnings but completed successfully.

## 2026-05-17 Finite-Lookahead Rolling Scheduler

Implemented and ran the first finite-lookahead rolling scheduler experiment:

```text
summary_md/experiments/2026-5-17/exp_20260517_001_finite_lookahead_rolling_scheduler.md
outputs/communication_selector/exp_20260517_001_finite_lookahead_rolling_scheduler_narrow/
```

Code changed:

```text
src/swarm_selection/rolling_assignment.py
scripts/run_multi_front_rolling_horizon_scenario.py
tests/test_rolling_assignment.py
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
```

Behavior added:

- Added `rolling_lookahead_min_cost_flow`.
- The policy estimates deterministic future back-pressure over a short horizon
  and applies it as a soft reservation penalty to current candidates.
- Added CLI sweep parameters:
  `--lookahead-steps` and `--lookahead-pressure-weight`.
- Added compact output switches:
  `--skip-step-detail` and `--skip-request-detail`.

Formal narrow command:

```bash
python scripts/run_multi_front_rolling_horizon_scenario.py \
  --front-count 4 8 12 \
  --back-count 2 4 \
  --back-capacity 1 2 \
  --arrival-prob 0.5 0.75 \
  --deadline-ms 60 120 \
  --payload-budget-bytes 6500 \
  --steps 50 \
  --step-ms 10 \
  --seed 11 23 37 \
  --algorithm rolling_min_cost_flow rolling_lookahead_min_cost_flow \
  --lookahead-steps 2 3 5 \
  --lookahead-pressure-weight 0.005 0.010 0.020 \
  --skip-step-detail \
  --skip-request-detail \
  --output-dir outputs/communication_selector/exp_20260517_001_finite_lookahead_rolling_scheduler_narrow
```

Overall result across all lookahead settings:

| Algorithm | Rows | Mean Accepted | Mean Deadline Miss | Mean Latency ms | Mean Utility |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rolling_min_cost_flow` | 1296 | 83.264 | 0.588400 | 62.591 | 1.568446 |
| `rolling_lookahead_min_cost_flow` | 1296 | 82.625 | 0.593250 | 61.509 | 1.607283 |

Best tested setting:

```text
lookahead_steps=5
lookahead_pressure_weight=0.020
```

This setting improved utility by `+6.14%` versus myopic rolling MCF with
deadline miss gap `+0.016167`, satisfying the planned aggregate decision rule.

Caveat:

- At offered load `0.25`, lookahead was slightly negative and increased
  deadline miss. Treat lookahead as a congested-regime policy and add a
  load/residual guard before calling it deployable.

Verification:

```text
python -m py_compile src/swarm_selection/rolling_assignment.py scripts/run_multi_front_rolling_horizon_scenario.py
python -m unittest discover -s tests -p 'test_rolling_assignment.py'
env YOLO_CONFIG_DIR=/tmp python -m unittest discover -s tests
```

All tests passed: `77` tests. The full run printed expected Jetson sandbox
CUDA/EGL warnings but completed successfully.

Next exact command to run:

```bash
python scripts/run_multi_front_rolling_horizon_scenario.py \
  --front-count 8 \
  --back-count 4 \
  --back-capacity 1 \
  --arrival-prob 0.75 \
  --deadline-ms 60 \
  --payload-budget-bytes 6500 \
  --steps 50 \
  --step-ms 10 \
  --seed 11 \
  --algorithm rolling_min_cost_flow rolling_lookahead_min_cost_flow \
  --lookahead-steps 5 \
  --lookahead-pressure-weight 0.020 \
  --output-dir outputs/communication_selector/exp_20260517_001_finite_lookahead_debug_f8_b4_load
```

## Latest Handoff: 2026-05-19 Proposal ReID Hard Negatives

Changed files:

```text
scripts/train_m3ot_proposal_reid_head.py
summary_md/experiments/2026-5-19/exp_20260519_004_m3ot_proposal_reid_hard_negative.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```text
python -m py_compile scripts/train_m3ot_proposal_reid_head.py scripts/evaluate_m3ot_reid_proposal_association.py scripts/run_m3ot_reid_gated_fusion.py src/detection/yolo_reid.py
CPU smoke: outputs/m3ot_reid/exp_20260519_004_cpu_smoke_proposal_reid/
CUDA formal: outputs/m3ot_reid/exp_20260519_004_m3ot_proposal_reid_hard_negative_cuda/
```

Verified result:

- Formal run used `cuda:0`.
- B1 old GT-ROI baseline: Rank-5 `0.772016`, mAP `0.499424`.
- B1 `proposal_matched_gem_proj`: Rank-5 `0.718519`, mAP `0.499543`.
- B1 `proposal_bgneg_gem_proj`: Rank-5 `0.746502`, mAP `0.486213`.
- Association gate failed; no fusion sweep was run with the proposal-trained
  heads.

Next exact command to design, not run blindly:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-19/exp_20260519_004_m3ot_proposal_reid_hard_negative.md
sed -n '1,260p' scripts/run_m3ot_reid_gated_fusion.py
```

Use those to design a temporal/track-aware ReID gate where a base proposal must
receive support across a short frame window before promotion.

## Latest Handoff: 2026-05-19 Temporal Quality Gate

Changed files:

```text
scripts/run_m3ot_reid_gated_fusion.py
summary_md/experiments/2026-5-19/exp_20260519_005_m3ot_temporal_quality_gate.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```text
python -m py_compile scripts/run_m3ot_reid_gated_fusion.py src/detection/yolo_reid.py
CPU smoke: outputs/m3ot_reid/exp_20260519_005_cpu_smoke_temporal_quality_301_310/
CUDA formal: outputs/m3ot_reid/exp_20260519_005_m3ot_temporal_quality_gate_301_600_cuda/
```

Verified result:

- Formal run used `cuda:0`.
- Best quality-gated balanced rows:
  `REID_B3_TUNED_Q@0.65` and `REID_B3_TUNED_QM@0.65`.
- These reach precision `0.746810`, recall `0.852138`, F1 `0.796005`.
- Delta versus B0: precision `-0.001386`, recall `+0.003184`, F1 `+0.000609`.
- Hard temporal persistence is too strict: B3 `QMT` promotes `0` boxes.

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-19/exp_20260519_005_m3ot_temporal_quality_gate.md
sed -n '1,340p' scripts/run_m3ot_reid_gated_fusion.py
```

Next experiment should replace hard temporal persistence with soft accumulated
tracklet support.

## Suggested Next Command for a New Session Bootstrap

```bash
sed -n '1,260p' AGENTS.md
sed -n '1,220p' README.md
sed -n '1,320p' summary_md/current_status.md
tail -n 260 summary_md/current_status.md
sed -n '1,240p' summary_md/multi_uav_backend_fusion_summary.md
sed -n '1,260p' summary_md/swarm_selection_skeleton.md
sed -n '1,260p' summary_md/experiments/2026-5-8/exp_20260508_001_dronevehicle_predictor_transfer_n300.md
sed -n '1,260p' summary_md/codex_notes/20260428_semantic_fusion_selector_handoff.md
git status --short
```

## Latest Handoff: 2026-05-19 Soft Tracklet Support Gate

Changed files:

```text
scripts/run_m3ot_reid_gated_fusion.py
summary_md/experiments/2026-5-19/exp_20260519_006_m3ot_soft_tracklet_support_gate.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```text
python -m py_compile scripts/run_m3ot_reid_gated_fusion.py src/detection/yolo_reid.py
CPU smoke: outputs/m3ot_reid/exp_20260519_006_cpu_smoke_soft_tracklet_301_320/
CUDA formal: outputs/m3ot_reid/exp_20260519_006_m3ot_soft_tracklet_support_gate_301_600_cuda/
```

Behavior added:

- Added `_QMS` actions to `scripts/run_m3ot_reid_gated_fusion.py`.
- `_QMS` means quality gate + mutual nearest neighbor + soft local-tracklet
  support.
- New action IDs use both thresholds, for example
  `REID_B3_TUNED_QMS@0.65_s1.20`.
- New summary fields:
  `tracklet_score_threshold`, `mean_tracklet_score`, `mean_tracklet_age`.
- New `reid_support_pairs.csv` fields:
  `action_id`, `tracklet_score_threshold`, `tracklet_id`,
  `tracklet_score_before`, `tracklet_score_after`, `tracklet_frame_gap`,
  `tracklet_age`, `soft_temporal`.

Verified result:

- Formal run used `cuda:0`.
- QMS support-pair schema is populated: `7602` QMS rows, all with
  `tracklet_score_after`, and `304` accepted QMS rows.
- B0: precision `0.748196`, recall `0.848954`, F1 `0.795396`.
- Previous best Q/QM from exp_005:
  `REID_B3_TUNED_Q@0.65`, precision `0.746810`, recall `0.852138`,
  F1 `0.796005`.
- Best B3 QMS:
  `REID_B3_TUNED_QMS@0.65_s1.60`, precision `0.747899`, recall `0.850318`,
  F1 `0.795827`, mean promoted `0.016667`.
- Best B2 QMS F1:
  `REID_B2_RECALL_QMS@0.60_s1.60`, precision `0.747204`, recall `0.851228`,
  F1 `0.795832`, mean promoted `0.033333`.

Decision:

- Main pass rule failed.
- Weak pass rule failed.
- QMS behaves as a conservative precision filter, but loses enough recall that
  it stays below Q/QM F1.
- Do not replace Q/QM with the current hand-tuned QMS gate.
- Next direction should be learned proposal-quality/ReID/tracklet calibration,
  or at most one narrow soft-threshold check before moving on.

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-19/exp_20260519_006_m3ot_soft_tracklet_support_gate.md
python - <<'PY'
import csv
from pathlib import Path
p = Path("outputs/m3ot_reid/exp_20260519_006_m3ot_soft_tracklet_support_gate_301_600_cuda/reid_gated_fusion_summary.csv")
rows = list(csv.DictReader(p.open()))
for row in sorted((r for r in rows if "_QMS@" in r["action_id"]), key=lambda r: float(r["f1"]), reverse=True)[:8]:
    print(row["action_id"], row["precision"], row["recall"], row["f1"], row["mean_promoted_count"])
PY
```

## Latest Handoff: 2026-05-19 Learned Promotion Calibrator

Changed files:

```text
scripts/run_m3ot_reid_gated_fusion.py
scripts/train_m3ot_promotion_calibrator.py
summary_md/experiments/2026-5-19/exp_20260519_007_m3ot_learned_promotion_calibrator.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```text
python -m py_compile scripts/run_m3ot_reid_gated_fusion.py scripts/train_m3ot_promotion_calibrator.py src/detection/yolo_reid.py
CPU train smoke: outputs/m3ot_reid/exp_20260519_007_cpu_smoke_calibrator_train_1_30/
CPU eval smoke: outputs/m3ot_reid/exp_20260519_007_cpu_smoke_calibrator_eval_301_320/
CUDA train: outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/
CUDA formal eval: outputs/m3ot_reid/exp_20260519_007_m3ot_learned_promotion_calibrator_301_600_cuda/
```

Behavior added:

- Added `scripts/train_m3ot_promotion_calibrator.py`.
- Added NumPy logistic promotion calibrator saved as JSON because `sklearn`
  and `joblib` are unavailable in this environment.
- Added fusion flags:
  `--learned-calibrator-gates`, `--calibrator-checkpoint`,
  `--calibrator-thresholds`.
- Added learned action rows:
  `REID_B3_TUNED_CAL_LOGREG@p<THRESH>` and
  `REID_B2_RECALL_CAL_LOGREG@p<THRESH>`.
- Added `calibrator_probability` to `reid_support_pairs.csv`.

Formal training result:

- Train frames: `1-300`.
- Samples: `1740`.
- Positive samples: `834`.
- Best sample-level validation threshold: `0.30`.
- Best sample-level validation F1: `0.757426`.
- Checkpoint:
  `outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_best.json`.

Formal fusion result on frames `301-600`:

- B0: precision `0.748196`, recall `0.848954`, F1 `0.795396`.
- Previous Q/QM best: `REID_B3_TUNED_Q@0.65`, precision `0.746810`,
  recall `0.852138`, F1 `0.796005`.
- Best B3 learned row:
  `REID_B3_TUNED_CAL_LOGREG@p0.70`, precision `0.742734`,
  recall `0.860328`, F1 `0.797218`.
- Best B2 learned row:
  `REID_B2_RECALL_CAL_LOGREG@p0.70`, precision `0.745476`,
  recall `0.862147`, F1 `0.799578`.
- Best learned delta vs B0: precision `-0.002720`, recall `+0.013193`,
  F1 `+0.004182`.
- Best learned delta vs Q/QM: precision `-0.001334`, recall `+0.010009`,
  F1 `+0.003573`.
- CAL support rows: `3620`; rows with `calibrator_probability`: `3620`;
  accepted CAL rows: `1590`.

Decision:

- Main pass rule was met by `REID_B2_RECALL_CAL_LOGREG@p0.70`.
- Learned promotion calibration should replace hand-tuned Q/QM/QMS as the next
  M3OT fusion baseline.
- The result supports the diagnosis that the bottleneck was promotion
  calibration, not necessarily the `gem_proj` embedding.
- Before OSNet/ResNet18, validate split/seed stability and avoid choosing the
  final probability threshold directly on the formal test split.

Next exact command to inspect:

```bash
sed -n '1,280p' summary_md/experiments/2026-5-19/exp_20260519_007_m3ot_learned_promotion_calibrator.md
python - <<'PY'
import csv
from pathlib import Path
p = Path("outputs/m3ot_reid/exp_20260519_007_m3ot_learned_promotion_calibrator_301_600_cuda/reid_gated_fusion_summary.csv")
rows = list(csv.DictReader(p.open()))
for row in sorted((r for r in rows if "_CAL_LOGREG@" in r["action_id"]), key=lambda r: float(r["f1"]), reverse=True):
    print(row["action_id"], row["precision"], row["recall"], row["f1"], row["mean_promoted_count"])
PY
```

## Latest Handoff: 2026-05-19 Calibrator Threshold Protocol

Changed files:

```text
scripts/select_m3ot_calibrator_threshold.py
summary_md/experiments/2026-5-19/exp_20260519_008_m3ot_calibrator_stability_threshold_protocol.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```text
python -m py_compile scripts/train_m3ot_promotion_calibrator.py scripts/run_m3ot_reid_gated_fusion.py scripts/select_m3ot_calibrator_threshold.py src/detection/yolo_reid.py
CPU smoke train: outputs/m3ot_reid/exp_20260519_008_cpu_smoke_calibrator_train_1_30/
CPU smoke val: outputs/m3ot_reid/exp_20260519_008_cpu_smoke_calibrator_val_31_40/
CPU smoke test: outputs/m3ot_reid/exp_20260519_008_cpu_smoke_calibrator_test_301_320/
CUDA train: outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda/
CUDA val sweep: outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/
CUDA test: outputs/m3ot_reid/exp_20260519_008_calibrator_test_301_600_cuda/
```

Behavior added:

- Added `scripts/select_m3ot_calibrator_threshold.py`.
- It selects `*_CAL_LOGREG@p*` rows from validation summary with precision
  floor `0.745`, then max F1, then recall, lower promoted count, higher p.
- It writes `selected_calibrator_threshold.json`.

Formal result:

- Train frames `1-200`: `884` samples, `322` positive.
- Validation frames `201-300` selected `REID_B3_TUNED_CAL_LOGREG@p0.50`.
- Validation selected metrics: precision `0.853516`, recall `0.873127`,
  F1 `0.863210`, mean promoted `2.540000`.
- Test frames `301-600`, using only selected `p0.50`:
  - B0 F1 `0.795396`.
  - Q/QM F1 `0.796005`.
  - `REID_B3_TUNED_CAL_LOGREG@p0.50`: precision `0.724972`,
    recall `0.873066`, F1 `0.792157`.
  - `REID_B2_RECALL_CAL_LOGREG@p0.50`: precision `0.723684`,
    recall `0.875796`, F1 `0.792507`.
- CAL test support rows: `724`; rows with `calibrator_probability`: `724`;
  accepted rows: `319`.

Decision:

- Main pass failed.
- Weak pass failed.
- The learned calibrator direction remains promising, but the current
  validation threshold-selection protocol is not stable.
- `exp_20260519_007` likely benefited from selecting `p0.70` directly on the
  formal test sweep.
- Next step should improve precision-constrained threshold selection or
  calibration before OSNet/ResNet18.

Next exact command to inspect:

```bash
sed -n '1,280p' summary_md/experiments/2026-5-19/exp_20260519_008_m3ot_calibrator_stability_threshold_protocol.md
cat outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/selected_calibrator_threshold.json
python - <<'PY'
import csv
from pathlib import Path
p = Path("outputs/m3ot_reid/exp_20260519_008_calibrator_test_301_600_cuda/reid_gated_fusion_summary.csv")
for row in csv.DictReader(p.open()):
    if row["action_id"] in {"B0_BASE", "REID_B3_TUNED_Q@0.65", "REID_B3_TUNED_CAL_LOGREG@p0.50", "REID_B2_RECALL_CAL_LOGREG@p0.50"}:
        print(row["action_id"], row["precision"], row["recall"], row["f1"], row["mean_promoted_count"])
PY
```

## Latest Handoff: 2026-05-19 Conservative Calibrator Threshold

Changed files:

```text
scripts/select_m3ot_calibrator_threshold.py
summary_md/experiments/2026-5-19/exp_20260519_009_m3ot_conservative_threshold_selection.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```text
python -m py_compile scripts/select_m3ot_calibrator_threshold.py scripts/run_m3ot_reid_gated_fusion.py scripts/train_m3ot_promotion_calibrator.py src/detection/yolo_reid.py
selection: outputs/m3ot_reid/exp_20260519_009_threshold_precision_floor086/
selection: outputs/m3ot_reid/exp_20260519_009_threshold_promoted_budget020/
selection: outputs/m3ot_reid/exp_20260519_009_threshold_match_q_precision/
CUDA test: outputs/m3ot_reid/exp_20260519_009_conservative_threshold_test_301_600_cuda/
```

Behavior added:

- Extended `scripts/select_m3ot_calibrator_threshold.py` with:
  `max_f1_precision_floor`, `promoted_budget`, and
  `match_baseline_precision`.
- Added explicit conservative fallback behavior when no validation row meets a
  strict budget or baseline-precision constraint.

Selection results from exp_008 validation:

- `precision_floor=0.86` selected `REID_B2_RECALL_CAL_LOGREG@p0.60`.
- `promoted_budget=0.20` had no strict eligible row; fallback selected
  `REID_B3_TUNED_CAL_LOGREG@p0.80`.
- `match_baseline_precision` had no strict eligible row; fallback selected
  `REID_B3_TUNED_CAL_LOGREG@p0.80`.

Formal test on frames `301-600`:

- B0: precision `0.748196`, recall `0.848954`, F1 `0.795396`.
- Q/QM: precision `0.746810`, recall `0.852138`, F1 `0.796005`.
- `REID_B3_TUNED_CAL_LOGREG@p0.60`: precision `0.731212`,
  recall `0.867607`, F1 `0.793591`.
- `REID_B2_RECALL_CAL_LOGREG@p0.60`: precision `0.730725`,
  recall `0.866697`, F1 `0.792924`.
- `REID_B3_TUNED_CAL_LOGREG@p0.80`: precision `0.745067`,
  recall `0.858963`, F1 `0.797971`.
- `REID_B2_RECALL_CAL_LOGREG@p0.80`: precision `0.745261`,
  recall `0.858508`, F1 `0.797886`.

Decision:

- `p0.60` is still too permissive.
- Conservative `p0.80` satisfies the main pass rule and beats B0/Q/QM on F1.
- Keep `p0.80` as the current conservative learned-calibrator operating point
  for this split.
- Do not call threshold generalization solved yet: the rules that selected
  `p0.80` did so via fallback, not by strictly satisfying budget or Q-precision
  on validation.
- Next step should validate a stricter rule that directly selects `p0.80`, for
  example precision floor `0.875`, validation promoted budget `<=0.60`, or
  choosing the highest validation precision row.

Next exact command to inspect:

```bash
sed -n '1,280p' summary_md/experiments/2026-5-19/exp_20260519_009_m3ot_conservative_threshold_selection.md
python - <<'PY'
import csv
from pathlib import Path
p = Path("outputs/m3ot_reid/exp_20260519_009_conservative_threshold_test_301_600_cuda/reid_gated_fusion_summary.csv")
for row in csv.DictReader(p.open()):
    if row["action_id"] in {"B0_BASE", "REID_B3_TUNED_Q@0.65", "REID_B3_TUNED_CAL_LOGREG@p0.80", "REID_B2_RECALL_CAL_LOGREG@p0.80"}:
        print(row["action_id"], row["precision"], row["recall"], row["f1"], row["mean_promoted_count"])
PY
```

## 2026-05-20 Offline Calibrated Budget Gate

Implemented the planned offline candidate-level calibration and per-frame
budget top-k sweep.

Changed files:

```text
scripts/run_m3ot_budget_calibration_experiment.py
summary_md/experiments/2026-5-20/exp_20260520_001_calibrated_budget_gate_offline.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```bash
python -m py_compile scripts/run_m3ot_budget_calibration_experiment.py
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

Outputs:

```text
outputs/m3ot_reid/exp_20260520_001_smoke_budget_calibration/
outputs/m3ot_reid/exp_20260520_001_calibrated_budget_gate_offline/
```

Key result:

- Step 1 calibration did not pass: Isotonic held-out ECE improved only from
  `0.085267` to `0.078817` and worsened Brier/NLL; Platt worsened held-out ECE.
- Step 2 budget selection did not pass held-out precision protection: selected
  `isotonic_topk5_lambda1.00_local_score` had test precision `0.800000` and
  false-promotion rate `0.200000`, closer to `p0.60` than conservative
  `p0.80`.

Decision:

- Do not integrate budget top-k into `scripts/run_m3ot_reid_gated_fusion.py`
  yet.
- Keep conservative `p0.80` as the current learned-calibrator operating point.
- Existing `301-600` support-pair CSV lacks candidate labels, so future
  candidate-level validation needs labeled sample regeneration or a
  detection-level fusion run that emits labels.

Next exact command to inspect:

```bash
sed -n '1,240p' summary_md/experiments/2026-5-20/exp_20260520_001_calibrated_budget_gate_offline.md
cat outputs/m3ot_reid/exp_20260520_001_calibrated_budget_gate_offline/test_block_metrics.csv
```

## 2026-05-20 Labeled 301-600 Samples and Multi-block Budget Protocol

Implemented and ran the follow-up to the failed single-block budget experiment.

Changed files:

```text
scripts/train_m3ot_promotion_calibrator.py
scripts/run_m3ot_budget_calibration_experiment.py
summary_md/experiments/2026-5-20/exp_20260520_002_labeled_candidates_301_600.md
summary_md/experiments/2026-5-20/exp_20260520_003_multiblock_budget_protocol.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Behavior added:

- `train_m3ot_promotion_calibrator.py --samples-only` now writes labeled
  `calibrator_samples.csv` without training a logistic checkpoint.
- `run_m3ot_budget_calibration_experiment.py` now accepts multiple
  `--input-csv` paths, `--selection-blocks`, and
  `--selection-rule conservative_multiblock`.

Commands run:

```bash
python -m py_compile scripts/train_m3ot_promotion_calibrator.py scripts/run_m3ot_budget_calibration_experiment.py

env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_promotion_calibrator.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260520_002_smoke_labeled_candidates_301_310 \
  --frame-start 301 \
  --frame-end 310 \
  --layer 15 \
  --roi-size 8 \
  --samples-only \
  --device cpu

env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_promotion_calibrator.py \
  --source-a-id m3ot_1_rgb \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-id m3ot_2_rgb \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --head-checkpoint outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/gem_proj_head.pt \
  --output-dir outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda \
  --frame-start 301 \
  --frame-end 600 \
  --layer 15 \
  --roi-size 8 \
  --samples-only \
  --device cuda:0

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

Outputs:

```text
outputs/m3ot_reid/exp_20260520_002_smoke_labeled_candidates_301_310/
outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/
outputs/m3ot_reid/exp_20260520_003_multiblock_budget_protocol/
```

Key results:

- `301-600` labeled samples: `724` rows, `210` positives, `514` negatives.
- Platt and Isotonic both failed the multi-block calibration rule:
  selection-block mean ECE improvement was negative and Brier worsened.
- No budget candidate among `72` scanned policies satisfied precision/FPR
  guards on both validation blocks.
- The protocol correctly selected fallback `raw_fixed_p0.80` with
  `constraint_satisfied=false`.

Decision:

- Do not integrate budget top-k into `scripts/run_m3ot_reid_gated_fusion.py`.
- Keep `raw p0.80` as the conservative learned-calibrator operating point.
- Stop tuning simple `(k, lambda, local_score/support_score/reid_margin)`
  budget policies for now; budget needs a stronger precision-risk proxy or
  adaptive drift fallback.

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-20/exp_20260520_003_multiblock_budget_protocol.md
cat outputs/m3ot_reid/exp_20260520_003_multiblock_budget_protocol/selected_budget_policy.json
cat outputs/m3ot_reid/exp_20260520_003_multiblock_budget_protocol/test_block_metrics.csv
```

## 2026-05-20 P2 Calibrator Feature Diagnostics

Implemented and ran the P2 feature ablation diagnostic after the budget
protocol failed.

Changed files:

```text
scripts/analyze_m3ot_calibrator_features.py
summary_md/experiments/2026-5-20/exp_20260520_004_calibrator_feature_diagnostics.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Command run:

```bash
python -m py_compile scripts/analyze_m3ot_calibrator_features.py
python scripts/analyze_m3ot_calibrator_features.py \
  --input-csv \
    outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/calibrator_samples.csv \
    outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/calibrator_samples.csv \
  --output-dir outputs/m3ot_reid/exp_20260520_004_calibrator_feature_diagnostics \
  --blocks 1 200 201 250 251 300 301 400 401 500 501 600 \
  --corr-threshold 0.85
```

Output:

```text
outputs/m3ot_reid/exp_20260520_004_calibrator_feature_diagnostics/
```

Key result:

- Samples: `2464`, positives `1044`, negatives `1420`.
- Best overall feature: `temporal_count`, AUC `0.788695`.
- Second: `local_aspect`, AUC `0.726299`.
- `reid_similarity` is only medium: AUC `0.629772`, block best-AUC mean
  `0.640176`, std `0.107579`.
- `reid_margin`, `support_score`, and `mutual` are near-random for promotion
  labels.
- No Pearson collinearity pairs exceeded `|r| > 0.85`.

Decision:

- P2 is complete.
- Prioritize P1 pseudo-temporal/proposal-quality feature expansion before a
  full OSNet replacement.
- Do not use `reid_margin`, `support_score`, or `mutual` as primary precision
  risk proxies without redesign.

Next exact command to inspect:

```bash
sed -n '1,240p' summary_md/experiments/2026-5-20/exp_20260520_004_calibrator_feature_diagnostics.md
cat outputs/m3ot_reid/exp_20260520_004_calibrator_feature_diagnostics/feature_auc_overall.csv
cat outputs/m3ot_reid/exp_20260520_004_calibrator_feature_diagnostics/feature_auc_block_stability.csv
```

## 2026-05-20 P1 Temporal Feature Probe

Implemented and ran the upgraded pseudo-tracklet temporal feature probe.

Changed files:

```text
scripts/train_m3ot_promotion_calibrator.py
scripts/run_m3ot_temporal_feature_probe.py
summary_md/experiments/2026-5-20/exp_20260520_005_temporal_feature_probe.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Commands run:

```bash
python -m py_compile scripts/train_m3ot_promotion_calibrator.py scripts/run_m3ot_temporal_feature_probe.py

env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/train_m3ot_promotion_calibrator.py ... \
  --frame-start 1 --frame-end 600 \
  --samples-only \
  --include-pseudo-temporal-features \
  --device cuda:0 \
  --temporal-track-iou-thres {0.30,0.50,0.70}

python scripts/run_m3ot_temporal_feature_probe.py \
  --input-set iou0.30 outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --input-set iou0.50 outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou050_1_600_cuda/calibrator_samples.csv \
  --input-set iou0.70 outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou070_1_600_cuda/calibrator_samples.csv \
  --output-dir outputs/m3ot_reid/exp_20260520_005_temporal_feature_probe \
  --train-frames 1 200 \
  --threshold-blocks 201 250 251 300 \
  --validation-guard 301 400 \
  --test-blocks 401 500 501 600 \
  --thresholds 0.50 0.60 0.70 0.80 0.90 \
  --precision-guard 0.86
```

Outputs:

```text
outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/
outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou050_1_600_cuda/
outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou070_1_600_cuda/
outputs/m3ot_reid/exp_20260520_005_temporal_feature_probe/
```

Key result:

- Each IoU sample set has `2464` candidate rows, `1044` positives, and `1420`
  negatives.
- The label-shift concern remains real: positive rate is `0.671533` on
  `201-250`, `0.467532` on `251-300`, `0.379630` on `301-400`, `0.184211` on
  `401-500`, and `0.062500` on `501-600`.
- Best pseudo-temporal feature is `reid_similarity_window_mean`, but it fails
  the feature-level criterion: AUC `0.644787` at IoU `0.30`, below `0.65` and
  below `local_aspect=0.726299`.
- Window spans are short enough: validation/test p90 is at most `5` frames for
  IoU `0.30`, `3` for IoU `0.50`, and `1` for IoU `0.70`.
- Logistic C improves validation mean F1 over A for all IoUs, but all IoUs
  fall back to `p0.80` and threshold guard pass is `0`.

Decision:

- Do not promote these pseudo-temporal features as the final calibrator.
- Keep the implementation and outputs as diagnostics.
- Before another final fusion sweep, either treat C as a weak ensemble feature
  explicitly or design a stronger temporal-risk proxy.

Next exact command to inspect:

```bash
sed -n '1,320p' summary_md/experiments/2026-5-20/exp_20260520_005_temporal_feature_probe.md
cat outputs/m3ot_reid/exp_20260520_005_temporal_feature_probe/success_criteria.csv
cat outputs/m3ot_reid/exp_20260520_005_temporal_feature_probe/window_span_diagnostics.csv
```

## 2026-05-20 OSNet Embedding Promotion Probe Implementation

Implemented the single next experiment selected after P1/P2: replace only the
ReID embedding with lightweight OSNet-x0.25 and test candidate-level
promote-label AUC plus Jetson feature latency.

Changed files:

```text
src/detection/osnet_reid.py
scripts/evaluate_m3ot_osnet_promotion_probe.py
tests/test_osnet_reid_probe.py
Mermaid/2026-05-20_osnet_embedding_promotion_probe.mmd
summary_md/experiments/2026-5-20/exp_20260520_006_osnet_embedding_promotion_probe.md
summary_md/current_status.md
```

Implementation note:

- `torchreid` is not installed in this workspace.
- A dependency-free OSNet-x0.25 style model is implemented locally.
- Formal AUC conclusions require `--osnet-checkpoint`; without it,
  `run_metadata.json` records `random_init=true`.

Verification:

```bash
python -m py_compile src/detection/osnet_reid.py scripts/evaluate_m3ot_osnet_promotion_probe.py
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_osnet_reid_probe.py
```

Result:

```text
3 passed in 2.56s
```

CPU wiring smoke:

```bash
python scripts/evaluate_m3ot_osnet_promotion_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --output-dir outputs/m3ot_reid/exp_20260520_006_osnet_embedding_promotion_probe_smoke_cpu \
  --frame-start 301 \
  --frame-end 302 \
  --device cpu \
  --batch-size 4 \
  --latency-smoke \
  --latency-batch-sizes 1 2 \
  --latency-runs 2 \
  --latency-warmup 1 \
  --seed 0
```

Smoke output:

```text
outputs/m3ot_reid/exp_20260520_006_osnet_embedding_promotion_probe_smoke_cpu/
```

Smoke result:

- `random_init=true`, so AUC is not a formal OSNet result.
- Selected rows: `16`, positives: `4`.
- Random-init OSNet AUC: `0.416667`.
- Same-row gem_proj AUC: `0.916667`.

Next exact command for formal experiment:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/evaluate_m3ot_osnet_promotion_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --osnet-checkpoint weights/osnet_x0_25_msmt17.pt \
  --output-dir outputs/m3ot_reid/exp_20260520_006_osnet_embedding_promotion_probe \
  --frame-start 301 \
  --frame-end 330 \
  --device cuda:0 \
  --batch-size 64 \
  --latency-smoke \
  --latency-batch-sizes 1 8 16 \
  --latency-runs 30 \
  --latency-warmup 5
```

## 2026-05-20 OSNet Checkpoint Formal Probe

Implemented and ran the formal OSNet smoke with isolated dependencies.

Dependency handling:

- Installed `torchreid` and `gdown` into `/tmp/uav_osnet_deps/`.
- Did not install into global Python.
- `torchreid` downloaded ImageNet-pretrained OSNet-x0.25 to
  `/home/nvidia/.cache/torch/checkpoints/osnet_x0_25_imagenet.pth`.

Changed files:

```text
src/detection/osnet_reid.py
scripts/evaluate_m3ot_osnet_promotion_probe.py
Mermaid/2026-05-20_osnet_checkpoint_formal_probe.mmd
summary_md/experiments/2026-5-20/exp_20260520_007_osnet_checkpoint_formal_probe.md
summary_md/current_status.md
```

Command run:

```bash
env YOLO_CONFIG_DIR=/tmp/ultralytics/config MPLCONFIGDIR=/tmp/ultralytics/mpl \
python scripts/evaluate_m3ot_osnet_promotion_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --source-b-image-dir data/M3OT/2/rgb/val/2-08/img1 \
  --output-dir outputs/m3ot_reid/exp_20260520_007_osnet_checkpoint_formal_probe/smoke_301_330_cuda \
  --frame-start 301 \
  --frame-end 330 \
  --device cuda:0 \
  --backend torchreid \
  --torchreid-path /tmp/uav_osnet_deps \
  --batch-size 64 \
  --latency-smoke \
  --latency-batch-sizes 1 8 16 \
  --latency-runs 30 \
  --latency-warmup 5
```

Output:

```text
outputs/m3ot_reid/exp_20260520_007_osnet_checkpoint_formal_probe/smoke_301_330_cuda/
```

Key result:

- `random_init=false`
- `pretrained_source=torchreid_imagenet_pretrained`
- frames `301-330`: `178` samples, `62` positives
- OSNet AUC `0.609566`
- same-row gem_proj AUC `0.562013`
- delta `+0.047553`
- batch 1 p95 latency `35.238821 ms/ROI`
- batch 8 p95 latency `4.543550 ms/ROI`
- batch 16 p95 latency `2.276996 ms/ROI`

Decision:

- Experiment failed smoke criteria: AUC `<0.71`, delta `<+0.06`, and batch-1
  latency `>=5 ms/ROI`.
- Full `1-600` was not launched.
- Reject available ImageNet-pretrained OSNet-x0.25 as a drop-in replacement.
- This does not reject a domain-trained OSNet checkpoint, but it does reject
  the dependency-light off-the-shelf option tested here.

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-20/exp_20260520_007_osnet_checkpoint_formal_probe.md
cat outputs/m3ot_reid/exp_20260520_007_osnet_checkpoint_formal_probe/smoke_301_330_cuda/osnet_vs_gem_proj_auc_by_block.csv
cat outputs/m3ot_reid/exp_20260520_007_osnet_checkpoint_formal_probe/smoke_301_330_cuda/jetson_osnet_latency_smoke.csv
```

## 2026-05-21 GT Track-State Upper-Bound Probe

Implemented and ran the GT-track-state oracle diagnostic for M3OT promotion
candidates.

Changed files:

```text
scripts/run_m3ot_gt_track_state_probe.py
tests/test_m3ot_gt_track_state_probe.py
Mermaid/2026-05-21_gt_track_age_upper_bound.mmd
summary_md/experiments/2026-5-21/exp_20260521_001_gt_track_age_upper_bound.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Command run:

```bash
python scripts/run_m3ot_gt_track_state_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --source-a-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --source-b-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound \
  --frame-start 1 \
  --frame-end 600 \
  --gt-match-iou 0.50 \
  --precision-guard 0.86
```

Output:

```text
outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound/
```

Key result:

- A and B still fail the threshold guard and fall back to `p0.80`.
- C `old16 + temporal_count + age-only` selects threshold `0.50` and passes
  the multi-block precision guard.
- C validation mean F1 is `1.000000` versus B `0.366783`.
- C test `401-500` F1 is `1.000000` versus B `0.576271`.
- GT feature join latency is far below the deployment budget:
  p95 `0.105945 ms/candidate`.
- `gt_match_audit.csv` shows the decisive caveat:
  `label=1` has `1044/1044` local GT matches, and `label=0` has `0/1420`
  local GT matches.

Decision:

- Accept as an oracle diagnostic, not as a deployable feature.
- The pass means local proposal validity / track confirmation would solve the
  current promote/reject instability if approximated well enough.
- It does not mean GT age, GT visibility, or GT IoU can be integrated.
- The next deployable experiment should build a proposal-quality risk proxy
  that approximates local target validity under the `<5 ms` Jetson feature
  extraction guard.

Verification:

```bash
python -m py_compile scripts/run_m3ot_gt_track_state_probe.py tests/test_m3ot_gt_track_state_probe.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_gt_track_state_probe.py
```

Result:

```text
3 passed
```

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-21/exp_20260521_001_gt_track_age_upper_bound.md
cat outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound/gt_track_threshold_selection.csv
cat outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound/gt_match_audit.csv
```

## 2026-05-24 M3OT View-Relevance Audit

Implemented and ran the view-relevance audit to test whether synchronized
M3OT `2/rgb` support frames reliably provide relevant evidence for `1/rgb`
promotion candidates.

Changed files:

```text
scripts/run_m3ot_view_relevance_audit.py
tests/test_m3ot_view_relevance_audit.py
summary_md/experiments/2026-5-24/exp_20260524_001_m3ot_view_relevance_audit.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Command run:

```bash
python scripts/run_m3ot_view_relevance_audit.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --target-gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --support-gt data/M3OT/2/rgb/val/2-08/gt/gt.txt \
  --output-dir outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit \
  --frame-start 1 \
  --frame-end 600 \
  --gt-match-iou 0.50 \
  --support-high-conf 0.50
```

Output:

```text
outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/
```

Key result:

- Frame-level overlap exists: `551/600` frames have at least one shared track,
  and frame shared-track ratio mean is `0.708228`.
- Proposal-level same-track support is weak: only `311/1044` local-valid rows
  have selected same-track support, so `support_detected_same_track_rate` is
  `0.297893`.
- Held-out blocks are worse: same-track support rate is `0.030488` on
  `301-400`, `0.047619` on `401-500`, and `0` on `501-600`.
- High-confidence support rows are mostly noisy relative to the current local
  target: `support_noise_rate=0.866562` overall, `0.982533` on `301-400`,
  `0.987421` on `401-500`, and `1.000000` on `501-600`.

Decision:

- Reject the implicit assumption that synchronized source2 necessarily provides
  relevant evidence for source1 promotion candidates.
- Future cross-UAV promotion/fusion must add a view-relevance gate after local
  proposal validity and before ReID/fusion.

Verification:

```bash
python -m py_compile scripts/run_m3ot_view_relevance_audit.py tests/test_m3ot_view_relevance_audit.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_view_relevance_audit.py
```

Result:

```text
2 passed
```

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-24/exp_20260524_001_m3ot_view_relevance_audit.md
cat outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/view_relevance_by_block.csv
cat outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/support_noise_summary.csv
```

## 2026-05-24 M3OT View-Relevance Predictor Probe

Implemented and ran the follow-up predictor probe:

```text
exp_20260524_002_view_relevance_predictor_probe
```

Changed files:

```text
scripts/run_m3ot_view_relevance_predictor_probe.py
tests/test_m3ot_view_relevance_predictor_probe.py
summary_md/experiments/2026-5-24/exp_20260524_002_view_relevance_predictor_probe.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Command run:

```bash
python scripts/run_m3ot_view_relevance_predictor_probe.py \
  --candidate-csv outputs/m3ot_reid/exp_20260520_005_temporal_samples_iou030_1_600_cuda/calibrator_samples.csv \
  --audit-csv outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/proposal_support_relevance.csv \
  --output-dir outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe \
  --frame-start 1 \
  --frame-end 600 \
  --support-high-conf 0.50 \
  --precision-guard 0.86
```

Output:

```text
outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe/
```

Key result:

- Oracle `local_valid` makes promotion perfect: validation F1 `1.000000`, test
  mean F1 `1.000000`, threshold guard pass `1`.
- Oracle `target_visible_in_support` helps but is not sufficient:
  validation F1 `0.564103`, test mean F1 `0.750000`.
- Oracle same-track support alone is too sparse: validation F1 `0.219895`,
  test mean F1 `0.222222`, threshold guard pass `0`.
- Non-GT `local_validity_score` has useful AUC on held-out blocks
  (`0.768452` on `301-400`, `0.743472` on `401-500`), but fixed-threshold
  precision collapses as positives become rare.
- Non-GT `view_relevance_score` and `support_match_score` are not stable
  enough to integrate yet.

Decision:

- Treat this as a diagnostic, not an integration-ready model.
- Build a deployable local proposal-validity gate first.
- Use view relevance as a second-stage guard after local validity.
- Do not make same-track support the primary promotion target until held-out
  blocks contain enough positives.

Verification:

```bash
python -m py_compile scripts/run_m3ot_view_relevance_predictor_probe.py tests/test_m3ot_view_relevance_predictor_probe.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_view_relevance_predictor_probe.py
```

Result:

```text
2 passed
```

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-24/exp_20260524_002_view_relevance_predictor_probe.md
cat outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe/oracle_ablation_summary.csv
cat outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe/predictor_logistic_metrics.csv
```

## 2026-05-24 M3OT Local Proposal-Validity Gate

Implemented and ran:

```text
exp_20260525_001_local_proposal_validity_gate
```

Changed files:

```text
scripts/run_m3ot_local_proposal_validity_gate.py
tests/test_m3ot_local_proposal_validity_gate.py
summary_md/experiments/2026-5-24/exp_20260525_001_local_proposal_validity_gate.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Command run:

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

Output:

```text
outputs/m3ot_reid/exp_20260525_001_local_proposal_validity_gate/
```

Key result:

- Primary evaluation dedupes pair-level rows into `1232` local candidates.
- Selected gate: `local_temporal@0.73`.
- It passes both configured criteria:
  - validation `301-400` AUC `0.906443`, precision `0.875000`;
  - test `401-500` AUC `0.948285`, precision `1.000000`;
  - threshold guard pass `1`, AUC guard pass `1`.
- The gate is conservative:
  - validation pass rate `0.148148`, recall `0.341463`;
  - test `401-500` pass rate `0.070175`, recall `0.380952`.
- `501-600` has only two deduplicated positive candidates and the selected
  gate keeps none; treat this as sparse-positive stress evidence, not as
  full-recall coverage.

Decision:

- Accept `local_temporal@0.73` as the first-stage local proposal-validity gate.
- Future view relevance/support/ReID evidence should only be considered after
  this gate passes.

Verification:

```bash
python -m py_compile scripts/run_m3ot_local_proposal_validity_gate.py tests/test_m3ot_local_proposal_validity_gate.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_local_proposal_validity_gate.py tests/test_m3ot_view_relevance_predictor_probe.py
```

Result:

```text
4 passed
```

## Latest Handoff: 2026-05-24 Spatial Pooling Proposal-Quality Probe

Implemented and ran the stronger frozen-ROI adapter experiment using GeM,
projection, attention, and part-attention pooling for source1 proposal-quality
prediction.

Changed files:

```text
scripts/train_m3ot_proposal_quality_head.py
tests/test_m3ot_proposal_quality_head.py
summary_md/experiments/2026-5-24/exp_20260524_005_spatial_pooling_proposal_quality_probe.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Formal command:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/train_m3ot_proposal_quality_head.py \
  --label-csv outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260524_005_spatial_pooling_proposal_quality_probe \
  --device cuda:0 \
  --frame-start 1 \
  --frame-end 600 \
  --match-iou 0.50 \
  --persistence-window 3 \
  --layer 15 \
  --roi-size 8 \
  --quality-variants score_only roi_meanmax_logistic gem_quality gem_proj_quality attn_gem_proj_quality part_attn_gem_proj_quality \
  --seeds 7 11 19 \
  --epochs 20 \
  --train-frames 1 200 \
  --threshold-blocks 201 250 251 300 \
  --validation-block 301 400 \
  --test-blocks 401 500 501 600
```

Output:

```text
outputs/m3ot_reid/exp_20260524_005_spatial_pooling_proposal_quality_probe/
```

Key result:

- Formal run used Jetson `cuda:0`.
- All trainable spatial-pooling variants failed the `2/3` seed pass rule.
- `part_attn_gem_proj_quality` had the strongest mean reject gain versus
  `roi_meanmax_logistic`: `+0.410489`.
- But its mean `401-500` precision was only `0.814101`, below the `0.86`
  guard, and mean `501-600` precision was `0.346579`.
- `gem_proj_quality` and `attn_gem_proj_quality` also improved reject rate but
  failed the same precision/retention tradeoff.
- High-confidence FP reduction improved versus mean/max but stayed unstable;
  best seed-level `401-500` values were around `0.29-0.37`, while `501-600`
  stayed low.

Decision:

- Reject frozen GeM/projection/attention ROI adapters as deployable
  proposal-quality gates.
- Do not connect this head to fusion.
- Do not modify YOLO loss from this adapter result.
- Next work should consider true detector-head auxiliary training or explicit
  temporal supervision/features.

Verification:

```bash
python -m py_compile scripts/train_m3ot_proposal_quality_head.py tests/test_m3ot_proposal_quality_head.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_proposal_quality_head.py
```

Result:

```text
6 passed
```

## Latest Handoff: 2026-05-24 Track-Confirmed Proposal-Quality Head

Implemented and ran the first deployable source1-only proposal-quality head
probe trained from the track-confirmed oracle labels.

Changed files:

```text
scripts/train_m3ot_proposal_quality_head.py
tests/test_m3ot_proposal_quality_head.py
summary_md/experiments/2026-5-24/exp_20260524_004_track_confirmed_proposal_quality_head.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Formal command:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/train_m3ot_proposal_quality_head.py \
  --label-csv outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/proposal_track_labels.csv \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260524_004_track_confirmed_proposal_quality_head \
  --device cuda:0 \
  --frame-start 1 \
  --frame-end 600 \
  --match-iou 0.50 \
  --persistence-window 3 \
  --layer 15 \
  --roi-size 8 \
  --feature-sets score_only scalar roi_meanmax roi_scalar \
  --train-frames 1 200 \
  --threshold-blocks 201 250 251 300 \
  --validation-block 301 400 \
  --test-blocks 401 500 501 600
```

Output:

```text
outputs/m3ot_reid/exp_20260524_004_track_confirmed_proposal_quality_head/
```

Key result:

- Formal run used Jetson `cuda:0`.
- Selected label config: `match_iou=0.50`, `persistence_window=3`.
- Rows: `6664` proposals, `6390` binary train/eval rows, `274` ambiguous
  rows excluded from training/eval.
- `roi_scalar` improves mean negative reject rate over `score_only` by
  `+0.166227`, but fails the required precision guard.
- `roi_scalar` on `301-400`: AUC `0.626540`, precision `0.860922`, retention
  `0.974879`, reject rate `0.368217`.
- `roi_scalar` on `401-500`: AUC `0.813548`, precision `0.802617`, retention
  `0.990579`, reject rate `0.239496`.
- `roi_scalar` on `501-600`: AUC `0.517309`, precision `0.367925`, retention
  `0.957055`, reject rate `0.121311`.
- High-confidence unconfirmed FP reduction remains weak:
  `roi_scalar` rejects only `0.033784`, `0.073333`, and `0.058182` on
  `301-400`, `401-500`, and `501-600`.

Decision:

- Reject this frozen ROI/scalar probe as a deployable proposal-quality gate.
- Do not connect it to fusion.
- Do not modify YOLO loss from this result.
- The oracle label remains useful, but simple frozen ROI/scalar features are
  not enough. Next work should add stronger temporal/proposal features or
  design a true detector-head auxiliary training experiment with strict block
  validation.

Verification:

```bash
python -m py_compile scripts/train_m3ot_proposal_quality_head.py tests/test_m3ot_proposal_quality_head.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_proposal_quality_head.py
```

Result:

```text
4 passed
```

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-24/exp_20260525_001_local_proposal_validity_gate.md
cat outputs/m3ot_reid/exp_20260525_001_local_proposal_validity_gate/local_validity_gate_summary.csv
cat outputs/m3ot_reid/exp_20260525_001_local_proposal_validity_gate/local_validity_model_metrics.csv
```

## 2026-05-24 M3OT Strict Local-Validity Gate

Implemented and ran:

```text
exp_20260525_002_strict_local_validity_gate
```

Changed files:

```text
scripts/run_m3ot_local_proposal_validity_gate.py
tests/test_m3ot_local_proposal_validity_gate.py
summary_md/experiments/2026-5-24/exp_20260525_002_strict_local_validity_gate.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Also moved the previous local-validity card to its correct date/name:

```text
summary_md/experiments/2026-5-24/exp_20260525_001_local_proposal_validity_gate.md
```

Command run:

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

Output:

```text
outputs/m3ot_reid/exp_20260525_002_strict_local_validity_gate/
```

Key result:

- No strict source1-only gate passed.
- Strict source1-only features pass AUC guard but fail the multi-block
  precision threshold guard:
  - `strict_local_tracklet_iou010`: validation AUC `0.834365`, test `401-500`
    AUC `0.798771`, threshold guard `0`.
  - `strict_local_tracklet_iou030`: validation AUC `0.814252`, test `401-500`
    AUC `0.778290`, threshold guard `0`.
  - `strict_local_tracklet_iou050`: validation AUC `0.777576`, test `401-500`
    AUC `0.786994`, threshold guard `0`.
- The previous `leaky_reference_local_temporal@0.73` still passes, confirming
  it should be treated as a leakage/reference upper bound rather than a clean
  pre-support deployable gate.
- Strict feature extraction cost is low: `0.64-0.86 ms/frame`.

Decision:

- Reject strict source1-only local tracklets as the current first-stage gate.
- Do not integrate `local_temporal@0.73` before support matching.
- Next local-validity work should use detector/proposal-quality evidence
  available before support matching, or move earlier into detector/proposal
  generation.

Verification:

```bash
python -m py_compile scripts/run_m3ot_local_proposal_validity_gate.py tests/test_m3ot_local_proposal_validity_gate.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_local_proposal_validity_gate.py
```

Result:

```text
3 passed
```

Next exact command to inspect:

```bash
sed -n '1,260p' summary_md/experiments/2026-5-24/exp_20260525_002_strict_local_validity_gate.md
cat outputs/m3ot_reid/exp_20260525_002_strict_local_validity_gate/leakage_comparison_summary.csv
cat outputs/m3ot_reid/exp_20260525_002_strict_local_validity_gate/strict_local_feature_timing.csv
```

## Latest Handoff: 2026-05-24 Track-Aware Proposal-Quality Oracle

Implemented and ran the detector/proposal-level oracle probe after strict
source1-only local tracklets failed the threshold guard.

Changed files:

```text
scripts/run_m3ot_track_aware_proposal_quality_oracle.py
tests/test_m3ot_track_aware_proposal_quality_oracle.py
summary_md/experiments/2026-5-24/exp_20260524_003_track_aware_proposal_quality_oracle.md
summary_md/experiments/INDEX.md
summary_md/current_experiment_stage.md
summary_md/current_status.md
```

Formal command:

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_m3ot_track_aware_proposal_quality_oracle.py \
  --image-dir data/M3OT/1/rgb/val/1-08/img1 \
  --gt data/M3OT/1/rgb/val/1-08/gt/gt.txt \
  --weights outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/weights/best.pt \
  --output-dir outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle \
  --device cuda:0 \
  --frame-start 1 \
  --frame-end 600
```

Output:

```text
outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/
```

Key result:

- Formal run used Jetson `cuda:0`.
- Weight class map is single M3OT vehicle class `0`.
- Run produced `6664` base proposals and `39984` label rows over the
  `match_iou x persistence_window` scan.
- All scanned configs pass the required oracle headroom guard on both
  `301-400` and `401-500`.
- Representative strict config `match_iou=0.50`, `persistence_window=3`:
  - `301-400`: valid retention `0.986654`, invalid low-conf rejectable
    `1.000000`, ambiguous `0.059636`, high-conf unconfirmed FP `0.175151`.
  - `401-500`: valid retention `0.985411`, invalid low-conf rejectable
    `1.000000`, ambiguous `0.026786`, high-conf unconfirmed FP `0.191275`.
  - `501-600`: valid retention `0.970238`, invalid low-conf rejectable
    `1.000000`, ambiguous `0.010571`, high-conf unconfirmed FP `0.632653`.

Decision:

- Accept track-confirmed proposal labels as useful oracle headroom.
- Next experiment may design a proposal-quality head or detector auxiliary
  target.
- Do not modify YOLO loss from this oracle result alone; training is a separate
  experiment.
- The high-conf FP jump in `501-600` means the later learned head should not
  rely on score alone.

Verification:

```bash
python -m py_compile scripts/run_m3ot_track_aware_proposal_quality_oracle.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_m3ot_track_aware_proposal_quality_oracle.py
```

Result:

```text
4 passed
```
