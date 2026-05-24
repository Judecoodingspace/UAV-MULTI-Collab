# Experiment Index

This file is the short tracked index for experiment cards. Use it before
opening individual experiment notes. Keep each experiment to one row so future
sessions do not need to re-read the full history.

Experiment cards are grouped by experiment date under:

```text
summary_md/experiments/YYYY-M-D/
```

For example, `exp_20260520_004_*` lives under
`summary_md/experiments/2026-5-20/`.

Status labels:

- `mainline`: still part of the active paper/system story.
- `baseline`: useful comparison or primitive, not the main claim.
- `superseded`: replaced by a later experiment, but historically useful.
- `negative`: useful because it rejected an idea or exposed a failure mode.
- `external`: external-domain validation or calibration result.

| Exp ID | Date | Topic | Dataset | Method | Output | Status | Key Result | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exp_20260428_001_backend_fusion_stability_best_n100` | 2026-04-28 | Backend fusion stability | VisDrone val | Original `B0/B1/B2/B3`, n=100, seven degradation scenarios | `outputs/backend_review/20260419_visdrone_stability_best_n100/` | baseline | Proposal fusion produced stable recall gains but original `B3` caused too many false positives. | Keep as baseline; tune `B3` before making balanced-quality claims. |
| `exp_20260428_002_backend_fusion_visdrone_best_n100` | 2026-04-28 | Formal VisDrone backend fusion | VisDrone val | Metadata-only backend fusion, n=100 | `outputs/backend_review/20260419_visdrone_best_n100/` | baseline | Confirmed backend fusion opportunity, but default thresholds were too permissive. | Superseded by tuned formal run. |
| `exp_20260428_003_backend_fusion_b3_threshold_sweep` | 2026-04-28 | `B3` threshold tuning | VisDrone val | Offline sweep over B3 augmentation thresholds | `outputs/backend_review/20260419_visdrone_b3_threshold_sweep_high_score2/` | mainline | Tuned `B3` recovered precision while preserving recall gain; non-fog mean delta F1 `+0.011585`. | Use tuned `B3` setting for balanced semantic fusion. |
| `exp_20260428_004_backend_fusion_visdrone_tuned_formal_n100` | 2026-04-28 | Tuned formal backend fusion | VisDrone val | End-to-end `B3_TUNED`, n=100, seven scenarios | `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/` | mainline | Non-fog mean deltas vs `B0`: recall `+0.024123`, F1 `+0.011585`, small recall `+0.024242`, latency `+13.648764 ms`. | Current balanced semantic-fusion baseline. |
| `exp_20260429_001_communication_selector_bank` | 2026-04-29 | Communication representation bank | VisDrone tuned deltas | Convert `B3_TUNED - B0` deltas into selector-readable cost-quality records | `outputs/communication_selector/20260429_visdrone_b3_tuned/` | mainline | Under light-cost utility, `B3_TUNED` selected in `5/7` degradation scenarios. | Keep as first selector bank. |
| `exp_20260429_002_pair_level_communication_selector` | 2026-04-29 | Pair-level front/back selection | Synthetic fleet scenarios | Add A2A pair selection, queue delay, and back-UAV choice | pair-level selector outputs under `outputs/communication_selector/` | mainline | Selector preferred a farther idle back UAV over a closer busy one when queue delay dominated. | Good first pair-selection layer; still one-front greedy baseline. |
| `exp_20260429_003_communication_selector_matrix` | 2026-04-29 | Fleet x degradation matrix | VisDrone tuned deltas + fleet scenarios | Deterministic and Monte Carlo B3-only selector matrix | `outputs/communication_selector/matrix_20260429_b3_tuned/`, `..._mc500/` | mainline | Monte Carlo robust triggers: `downscale_0.25`, `occlusion`; robust rejects: `blur_heavy`, `fog`. | Keep as operating-region baseline, not final multi-agent algorithm. |
| `exp_20260429_005_b2_recall_multi_action_selector` | 2026-04-29 | Multi-action selector | VisDrone tuned deltas | Add `none`, `B3_TUNED`, `B2_RECALL` with precision penalty | `outputs/communication_selector/matrix_20260429_b3_b2_recall_penalty050/` | mainline | At precision penalty `0.5`, `B2_RECALL` selected for `downscale_0.25/mixed/occlusion`, `B3_TUNED` mainly for `clean`. | Keep `B2_RECALL` as guarded recall-first action, not always-on. |
| `exp_20260429_008_image_level_gain_prediction` | 2026-04-29 | Image-level gain predictor pilot | VisDrone tuned backend outputs | Ridge utility predictor from B0/B1 detection features | `outputs/communication_selector/exp_20260429_008_image_level_gain_prediction/` | baseline | Image-level oracle showed large headroom; detection-only ridge did not beat scenario lookup without scenario state. | Continue image-level selection, but do not rely on simple detection-only ridge. |
| `exp_20260506_001_action_specific_guard` | 2026-05-06 | Action-specific selector guards | VisDrone selector banks | Add per-action precision/recall/utility guards to matrix CLI | `outputs/communication_selector/action_guard_smoke_b2_precision010/` | mainline | `B2_RECALL` can be vetoed while `B3_TUNED` remains selectable; smoke distribution: `B2=4`, `B3=12`, `none=12`. | Keep mechanism; threshold still needs formal sweep. |
| `exp_20260507_001_dronevehicle_rgb_smoke_calibration` | 2026-05-07 | DroneVehicle smoke calibration | DroneVehicle RGB val | Compare all-vehicle vs car-only calibration smokes | `outputs/backend_review_smoke/dronevehicle_rgb_*` | external | Fair merged vehicle mapping improves recall; detector/domain mismatch remains. | Use all-vehicle mapping for DroneVehicle; smoke only. |
| `exp_20260507_002_dronevehicle_rgb_clean_all_vehicle_n100` | 2026-05-07 | DroneVehicle n100 raw RGB | DroneVehicle RGB val | Raw/no-added-degradation all-vehicle evaluation | `outputs/backend_review/20260507_dronevehicle_rgb_clean_all_vehicle_pred_best_n100/` | external | `B3` improved recall but could reduce F1 via extra false positives; `B2` too aggressive under default settings. | Superseded by tuned `B2_RECALL/B3_TUNED` run. |
| `exp_20260507_003_dronevehicle_rgb_b2recall_b3tuned_n100` | 2026-05-07 | DroneVehicle tuned n100 | DroneVehicle RGB val | Tuned `B2_RECALL` and `B3_TUNED`, n=100 | `outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n100_b2recall_b3tuned/` | external | `B2_RECALL` recall `0.808824`; `B3_TUNED` lower-FP balanced row. | Confirms action definitions on external data; still n=100. |
| `exp_20260508_001_dronevehicle_predictor_transfer_n300` | 2026-05-08 | Source-to-target predictor transfer | VisDrone source, DroneVehicle target | Zero-shot and target-calibrated transfer for image-level policies | `outputs/communication_selector/exp_20260508_001_dronevehicle_predictor_transfer_n300/` | external | DroneVehicle oracle trigger around `44%`, but VisDrone safe hybrid did not transfer well. | Treat as external-domain calibration problem, not solved predictor. |
| `exp_20260508_002_dronevehicle_calibration_curve_n300` | 2026-05-08 | Target calibration curve | DroneVehicle n300 | Calibration fractions `0.00..0.40`, five seeds | `outputs/communication_selector/exp_20260508_002_dronevehicle_calibration_curve_n300/` | external | Calibration improves utility, but high-utility policies still trigger too often; best strict criterion passes only `1/5` seeds. | Add trigger-budget or false-trigger constraints. |
| `exp_20260508_003_dronevehicle_budgeted_gain_prediction_n300` | 2026-05-08 | Budgeted gain prediction | DroneVehicle n300 | Ridge B2/B3 gain regression with trigger budgets | `outputs/communication_selector/exp_20260508_003_dronevehicle_budgeted_gain_prediction_n300/` | external | `ridge_V_budgeted` at 10% calibration, budget `0.60`: utility `0.0635`, capture `0.700`, false trigger `0.312`. | Budgeted thresholding is better than unrestricted calibration; feature story still unresolved. |
| `exp_20260509_001_dronevehicle_budgeted_feature_gate_n300` | 2026-05-09 | Budgeted feature gate n300 | DroneVehicle n300 | Richer `V/D/H/HC` features, hard-top-k and false-trigger-constrained policies | `outputs/communication_selector/exp_20260509_001_dronevehicle_budgeted_feature_gate_n300/` | external | Best stable row: `ridge_V_hard_topk`, 10% calibration, budget `0.70`; `V` still beats `D/H/HC`. | Do not claim latent/H is useless; current small-sample linear setup is inadequate. |
| `exp_20260509_002_dronevehicle_budgeted_feature_gate_full` | 2026-05-09 | Full DroneVehicle feature gate | DroneVehicle full RGB val | Full 1469-image backend + budgeted predictor | `outputs/backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned/`, `outputs/communication_selector/exp_20260509_002_dronevehicle_budgeted_feature_gate_full/` | external | Backend: `B3_TUNED` F1 `0.722269`, `B2_RECALL` recall `0.670510`; best predictor captures about `61%` oracle with false trigger `0.319410`. | Positive but conservative external result; use normalized oracle-capture and false-trigger reduction. |
| `exp_20260514_001_multi_front_assignment_greedy_failure` | 2026-05-14 | Multi-front assignment contention | VisDrone tuned deltas + synthetic fleet | Compare `independent_greedy`, `capacity_aware_greedy`, and `global_matching` under shared back capacity | `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/` | mainline | Deterministic: independent greedy had `3` capacity violations and regret `0.007652`; capacity-aware greedy matched global utility `0.052160`. MC500: independent mean regret `0.005289`, capacity-aware mean regret `0.000175`. | Use independent greedy only as failure baseline; keep capacity-aware greedy as first practical policy and global matching as oracle. |
| `exp_20260514_002_multi_front_assignment_stress_sweep` | 2026-05-14 | Multi-front assignment stress sweep | VisDrone tuned deltas + synthetic fleets | Sweep front/back count, back capacity, deadline, and payload budget for `independent_greedy`, `capacity_aware_greedy`, and `global_matching` | `outputs/communication_selector/exp_20260514_002_multi_front_assignment_stress_sweep/` | mainline | 216 configs: independent greedy failed in `97.22%`; capacity-aware greedy was within `0.001` of global in `95.37%`; mean valid regret `0.009794` vs `0.000148`. | Keep capacity-aware greedy as practical baseline; add min-cost flow or ILP before scaling beyond small global matching. |
| `exp_20260514_003_multi_front_assignment_min_cost_flow` | 2026-05-14 | Min-cost-flow assignment optimizer | VisDrone tuned deltas + synthetic fleets | Add back-slot `min_cost_flow`, align with exhaustive `global_matching` on small cases, and scale to 16 fronts / 6 backs | `outputs/communication_selector/exp_20260514_003_multi_front_assignment_min_cost_flow/` | mainline | 1215 configs: small-case exact-global rate `94.81%`; mean gap `0.000011`, max gap `0.000209`; medium-case max MCF runtime `7.49 ms`. | Accept `min_cost_flow` as scalable static assignment optimizer; keep exhaustive only for small alignment checks. |
| `exp_20260514_004_multi_front_rolling_horizon_scheduling` | 2026-05-14 | Rolling-horizon scheduling | VisDrone tuned deltas + synthetic arrival traces | Add time-varying arrivals and back-queue residuals; compare reset MCF, rolling capacity-aware greedy, and rolling MCF | `outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling_step10/` | mainline | 432 configs: reset MCF mean accepted `116.537` vs rolling MCF `76.708`; reset optimism gap `1.280656`; reset deadline-miss underestimation `0.174430`. | Accept rolling MCF as exact per-step baseline; reset MCF is only an optimism reference. Next add finite lookahead. |
| `exp_20260517_001_m3ot_real_source_image_space_fusion` | 2026-05-17 | M3OT true-source image-space fusion | M3OT RGB val | Treat synchronized `1/rgb` and `2/rgb` frames as real `source_id` values and reuse B2/B3 image-space association | `outputs/backend_review_smoke/m3ot_real_source_1_2_rgb_val_n100_best_vehicle_cuda/`, `.../m3ot_real_source_2_1_rgb_val_n100_best_vehicle_cuda/` | negative | Adapter works and `best.pt` detects M3OT vehicles, but direct image-space cross-source B2 explodes FP (`45 -> 1312` for source 1); B3_TUNED safely falls back to B0 with no gain. | Keep adapter; reject raw image-plane association for M3OT cross-source fusion until geometry alignment is added. |
| `exp_20260517_002_m3ot_source_gt_alignment` | 2026-05-17 | M3OT source GT alignment diagnosis | M3OT RGB val | Match same-frame same-track GT between `1/rgb` and `2/rgb`, then measure image-space IoU/center offset | `outputs/m3ot_alignment/exp_20260517_002_1_2_rgb_gt_alignment/` | mainline | `4530` same-target GT pairs exist, but IoU p50/p90 are `0`, normalized center-distance p50 is `11.35`, and current B2/B3 image-space rule pass rate is `0.0`. | Accept `1/rgb` and `2/rgb` as true cross-source same-target data; require geometry-aware association before fusion. |
| `exp_20260517_003_m3ot_rgb_ir_alignment_and_fusion` | 2026-05-17 | M3OT RGB/IR alignment and fusion | M3OT RGB/IR val | Diagnose same-source RGB/IR image-space alignment, then run B2/B3 RGB-base IR-proposal fusion smokes | `outputs/m3ot_alignment/exp_20260517_003_*_rgb_ir_gt_alignment/`, `outputs/backend_review_smoke/m3ot_real_source_*_rgb_ir_val_n100_best_vehicle_cuda/` | negative | RGB/IR is better aligned than cross-UAV RGB/RGB (`1/rgb`-`1/ir` rule pass `0.394669`), but current B2 adds many FP and B3 gives no useful gain. | Keep RGB/IR as promising real-data direction; current B2/B3 needs modality-aware calibration or alignment-aware association. |
| `exp_20260517_004_m3ot_ir_only_detection` | 2026-05-17 | M3OT IR-only detection quality | M3OT IR val | Evaluate `weights/best.pt` on `1/ir` and `2/ir` before RGB/IR fusion sweep | `outputs/backend_review_smoke/m3ot_1_ir_val_n100_best_vehicle_cuda/`, `outputs/backend_review_smoke/m3ot_2_ir_val_n100_best_vehicle_cuda/` | negative | `1/ir` B0/B1 have zero TP; `2/ir` B0 F1 is only `0.356543`; B2 recall gains are overwhelmed by FP. | Do not run broad RGB/IR fusion sweep with current checkpoint; first calibrate or fine-tune IR detection. |
| `exp_20260517_005_m3ot_ir_gt_visual_check` | 2026-05-17 | M3OT IR GT visual sanity check | M3OT `1/ir` val | Draw MOT GT boxes on selected IR frames to check image/GT pairing after zero-TP detection | `outputs/m3ot_visual_check/exp_20260517_005_1_ir_gt_visual_check/` | baseline | Selected overlays show GT boxes placed on visible vehicles, with no out-of-bounds boxes in sampled frames. | Treat `1/ir` detection failure as model/domain mismatch, not obvious label-path mismatch. |
| `exp_20260517_006_m3ot_yolo_conversion` | 2026-05-17 | M3OT YOLO conversion | M3OT RGB/IR train+val | Convert per-sequence MOT `gt.txt` to YOLO labels and symlink images for detector fine-tuning | `data/m3ot_yolo_vehicle_mot/` | mainline | Generated `17261` train and `2400` val images, `249826` boxes, and `0` bad labels. COCO-derived conversion exposed a `1/ir` path mismatch, so MOT-derived conversion is accepted. | Use `data/m3ot_yolo_vehicle_mot/m3ot_vehicle.yaml` for fine-tuning. |
| `exp_20260517_007_m3ot_detector_finetune_smoke` | 2026-05-17 | M3OT detector fine-tune smoke | M3OT RGB/IR YOLO subset | One-epoch YOLO train on a balanced 256 train / 128 val subset from `data/m3ot_yolo_vehicle_mot` | `outputs/train_m3ot/exp_20260517_007_m3ot_detector_finetune_smoke/` | mainline | Training and validation completed on `cuda:0`; saved `best.pt` and `last.pt`; val subset metrics: P `0.64958`, R `0.73750`, mAP50 `0.68183`, mAP50-95 `0.34960`. | Training chain accepted; run longer fine-tune before using the checkpoint for fusion claims. |
| `exp_20260518_001_m3ot_balanced_finetune_eval` | 2026-05-18 | M3OT balanced fine-tune and per-source eval | M3OT RGB/IR YOLO subset + four val streams | Train 3 epochs on 4096 balanced images, then evaluate B0/B1 on `1/rgb`, `2/rgb`, `1/ir`, `2/ir` n100 | `outputs/train_m3ot/exp_20260518_001_m3ot_balanced_finetune_eval/`, `outputs/backend_review_smoke/exp_20260518_001_m3ot_*_balanced_ft_cuda/` | mainline | Balanced val improved to P `0.821`, R `0.793`, mAP50 `0.804`; initial `1/ir` zero-TP row was later traced to stale COCO GT. | Fine-tuning helps; M3OT IR evaluation must use verified sequence-local GT. |
| `exp_20260518_002_m3ot_1ir_failure_diagnosis` | 2026-05-18 | M3OT `1/ir` failure diagnosis | M3OT `1/ir` val | Compare stale COCO GT, MOT-derived GT, low-threshold predictions, overlays, and `2/ir` control | `outputs/m3ot_diagnosis/exp_20260518_002_*`, `outputs/backend_review_smoke/exp_20260518_002_m3ot_1_ir_val_n600_balanced_ft_motgt_cuda/` | mainline | Original `1/ir` COCO val points to `1-09T`, while evaluated images are `1-08T`; corrected MOT-derived B0 gives P `0.806674`, R `0.750803`, F1 `0.777737`. | Correct previous zero-TP conclusion; use MOT-derived/verified GT before fusion. |
| `exp_20260518_003_m3ot_cross_uav_mapping_association` | 2026-05-18 | M3OT cross-UAV mapped association | M3OT `1/rgb` + `2/rgb` | Fit `2/rgb -> 1/rgb` identity/affine/poly2 mappings from calibration GT track pairs, then add mapped B2/B3 smoke hooks | `outputs/m3ot_alignment/exp_20260518_003_1_2_rgb_mapping_calib300_test300/`, `outputs/backend_review_smoke/exp_20260518_003_m3ot_1_2_rgb_mapped_cli_smoke_cpu_n1/` | negative | Global mapping fails on test split: pass rate `0.0` for identity/affine/poly2; median normalized center distance remains about `9.94-11.08`. | Keep mapped-association harness, but reject one global image-plane mapping; next try rolling/windowed, appearance-aware, or track-aware association. |
| `exp_20260518_004_m3ot_cross_uav_appearance_association` | 2026-05-18 | M3OT cross-UAV appearance association | M3OT `1/rgb` + `2/rgb` | Construct positive/negative cross-source GT crop pairs and compare RGB/HSV/edge histogram cosine similarity | `outputs/m3ot_appearance/exp_20260518_004_1_2_rgb_appearance_n600/` | mainline | Full n600 combined feature AUC `0.694796`, top-1 `0.413245`; n100 was much stronger with AUC `0.885366`, top-1 `0.789474`. | Appearance has real signal and is more promising than image-space/global mapping, but simple histograms are not final; next test top-k and stronger ROI features. |
| `exp_20260518_005_m3ot_appearance_topk_shortlist` | 2026-05-18 | M3OT appearance Top-k shortlist | M3OT `1/rgb` + `2/rgb` | Extend appearance diagnostic to all same-frame negatives and Top-k/MRR metrics | `outputs/m3ot_appearance/exp_20260518_005_1_2_rgb_appearance_topk_n600/` | negative | n600 combined Top-3 `0.441943`, Top-5 `0.553863`, MRR `0.427682`; below planned Top-k threshold despite n100 Top-5 `0.917895`. | Reject handcrafted RGB/HSV/edge histogram association as final; next test YOLO ROI/ReID embeddings. |
| `exp_20260518_006_m3ot_yolo_roi_embedding_association` | 2026-05-18 | M3OT YOLO ROI embedding association | M3OT `1/rgb` + `2/rgb` | ROI pool YOLO layers `15/18/21` from GT boxes and evaluate cross-source Top-k matching | `outputs/m3ot_appearance/exp_20260518_006_1_2_rgb_yolo_roi_n600/` | negative | Best n600 row is `l15`: AUC `0.629867`, Top-3 `0.395806`, Top-5 `0.520751`; deeper layers and concat are weaker. | Reject simple YOLO ROI mean/max pooling; next try ReID embedding or short-window track-aware association. |
| `exp_20260519_001_m3ot_yolo_reid_head` | 2026-05-19 | M3OT YOLO ReID head | M3OT `1/rgb` + `2/rgb` | Freeze YOLO layer `15`, train lightweight GeM/projection/attention ReID heads on frames `1-300`, evaluate retrieval on `301-600` | `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/` | mainline | `gem_proj` improves over resized-ROI `meanmax_l2`: AUC `0.790948` vs `0.692201`, Rank-1 `0.376959` vs `0.260188`, Rank-5 `0.832288` vs `0.771160`, mAP `0.568072` vs `0.465448`. | Accept `gem_proj` as current lightweight ReID association baseline; next test split stability and detector-proposal association before B2/B3 integration. |
| `exp_20260519_002_m3ot_reid_stability_and_proposal_probe` | 2026-05-19 | M3OT ReID stability and proposal probe | M3OT `1/rgb` + `2/rgb` | Repeat `gem_proj` with seed 11, then evaluate loaded `gem_proj` on YOLO B0/B1 detector proposals matched to MOT GT | `outputs/m3ot_reid/exp_20260519_002_m3ot_reid_stability_and_proposal_probe/` | mainline | Stability repeat passes: Rank-1 `0.389498`, Rank-5 `0.840125`, mAP `0.575345`. Proposal probe remains positive: B0 `gem_proj` Rank-5 `0.822397`, mAP `0.536469`; B1 Rank-5 `0.772016`, mAP `0.499424`. | Accept `gem_proj` for first ReID-gated cross-UAV B2/B3 association experiment; start conservatively with B0/high-quality proposals. |
| `exp_20260519_003_m3ot_reid_gated_fusion` | 2026-05-19 | M3OT ReID-gated fusion | M3OT `1/rgb` + `2/rgb` | Use `2/rgb` ReID support to promote only base `1/rgb` low-confidence proposals, then evaluate detection quality on `1/rgb` GT | `outputs/m3ot_reid/exp_20260519_003_m3ot_reid_gated_fusion_301_600_cuda/` | baseline | ReID gate is safer than image-space B2 but not a strong fusion result: best balanced `REID_B3@0.75` gives F1 `0.795571` vs B0 `0.795396`; recall-first `REID_B2@0.55` gives recall `0.858963` vs B0 `0.848954` but lower F1 `0.792944`. | Do not claim final fusion success; next train ReID on detector proposals / hard negatives and add proposal-quality or temporal gates. |
| `exp_20260519_004_m3ot_proposal_reid_hard_negative` | 2026-05-19 | M3OT proposal ReID hard negatives | M3OT `1/rgb` + `2/rgb` | Train `gem_proj` on B1 detector proposals from frames `1-300`, with matched-only and background-negative variants, then evaluate proposal retrieval on `301-600` | `outputs/m3ot_reid/exp_20260519_004_m3ot_proposal_reid_hard_negative_cuda/` | negative | Proposal training did not beat old GT-ROI `gem_proj`: B1 matched-only mAP was tied (`0.499543` vs `0.499424`) but Rank-5 dropped `-0.053497`; background-negative B1 mAP dropped `-0.013211`. | Do not run fusion with these heads; next try temporal/track-aware gate or stronger proposal-quality calibration. |
| `exp_20260519_005_m3ot_temporal_quality_gate` | 2026-05-19 | M3OT temporal/quality ReID gate | M3OT `1/rgb` + `2/rgb` | Add proposal-quality, mutual-nearest-neighbor, and temporal-persistence gates to ReID-gated fusion | `outputs/m3ot_reid/exp_20260519_005_m3ot_temporal_quality_gate_301_600_cuda/` | baseline | Quality gate improves best F1 only slightly: `REID_B3_Q@0.65` F1 `0.796005` vs B0 `0.795396`; hard temporal gate is too strict and mostly collapses back to B0. | Keep quality gate as weak improvement; replace hard temporal count with softer tracklet support before more embedding/backbone work. |
| `exp_20260519_006_m3ot_soft_tracklet_support_gate` | 2026-05-19 | M3OT soft tracklet support gate | M3OT `1/rgb` + `2/rgb` | Replace hard temporal count with decayed local-tracklet ReID support score on top of Q/M gates | `outputs/m3ot_reid/exp_20260519_006_m3ot_soft_tracklet_support_gate_301_600_cuda/` | negative | Best B3 QMS `@0.65_s1.60` reaches F1 `0.795827`, precision `0.747899`, recall `0.850318`; below previous Q/QM F1 `0.796005`. | Do not replace Q/QM with hand-tuned QMS; temporal support needs learned calibration or a very narrow one-time threshold check. |
| `exp_20260519_007_m3ot_learned_promotion_calibrator` | 2026-05-19 | M3OT learned promotion calibrator | M3OT `1/rgb` + `2/rgb` | Train NumPy logistic calibrator on frames `1-300`, then use learned promotion probability on frames `301-600` | `outputs/m3ot_reid/exp_20260519_007_m3ot_learned_promotion_calibrator_301_600_cuda/` | mainline | Best row `REID_B2_RECALL_CAL_LOGREG@p0.70`: precision `0.745476`, recall `0.862147`, F1 `0.799578`; F1 `+0.004182` vs B0 and `+0.003573` vs Q/QM. | Accept learned promotion calibration as next M3OT fusion baseline; validate split/seed stability before OSNet ablation. |
| `exp_20260519_008_m3ot_calibrator_stability_threshold_protocol` | 2026-05-19 | M3OT calibrator threshold protocol | M3OT `1/rgb` + `2/rgb` | Train logreg on frames `1-200`, select threshold on `201-300`, test selected threshold on `301-600` | `outputs/m3ot_reid/exp_20260519_008_calibrator_test_301_600_cuda/` | negative | Validation selected `p0.50`; test best selected row was `REID_B2_RECALL_CAL_LOGREG@p0.50` with precision `0.723684`, recall `0.875796`, F1 `0.792507`, below B0 and Q/QM. | Current validation threshold rule is not stable; improve calibration/threshold selection before OSNet or larger models. |
| `exp_20260519_009_m3ot_conservative_threshold_selection` | 2026-05-19 | M3OT conservative calibrator threshold | M3OT `1/rgb` + `2/rgb` | Reuse exp_008 calibrator and compare conservative threshold-selection rules on validation/test | `outputs/m3ot_reid/exp_20260519_009_conservative_threshold_test_301_600_cuda/` | mainline | Conservative `p0.80` passes: best B3 CAL precision `0.745067`, recall `0.858963`, F1 `0.797971`; `p0.60` still fails. | Keep `p0.80` as current conservative learned-calibrator operating point, but validate a stricter rule that selects it directly before OSNet. |
| `exp_20260520_001_calibrated_budget_gate_offline` | 2026-05-20 | M3OT offline calibrated budget gate | M3OT `1/rgb` + `2/rgb` | Candidate-level Platt/Isotonic calibration plus per-frame budget top-k sweep on labeled frames `1-300` | `outputs/m3ot_reid/exp_20260520_001_calibrated_budget_gate_offline/` | negative | Isotonic held-out ECE improves only `7.6%` vs raw and worsens Brier/NLL; selected budget policy transfers like `p0.60` with test precision `0.800000` and FPR `0.200000`, not like conservative `p0.80`. | Do not integrate budget top-k into fusion yet; keep `p0.80` until labeled `301-600` or stricter multi-block validation passes. |
| `exp_20260520_002_labeled_candidates_301_600` | 2026-05-20 | M3OT held-out candidate labels | M3OT `1/rgb` + `2/rgb` | Add `--samples-only` and generate labeled candidate samples for frames `301-600` | `outputs/m3ot_reid/exp_20260520_002_labeled_candidates_301_600_cuda/` | baseline | Generated `724` held-out candidate rows with `210` positives and `514` negatives on Jetson `cuda:0`. | Accept as input for multi-block budget protocol. |
| `exp_20260520_003_multiblock_budget_protocol` | 2026-05-20 | M3OT multi-block budget protocol | M3OT `1/rgb` + `2/rgb` | Merge labeled frames `1-600`; require calibration and budget policies to satisfy multi-block precision/FPR guards | `outputs/m3ot_reid/exp_20260520_003_multiblock_budget_protocol/` | negative | Platt/Isotonic failed selection-block calibration rules; no budget candidate among `72` policies satisfied both validation blocks, so protocol fell back to `raw p0.80`. | Do not integrate budget top-k; keep `p0.80` until stronger risk proxy/adaptive fallback is designed. |
| `exp_20260520_004_calibrator_feature_diagnostics` | 2026-05-20 | M3OT calibrator feature diagnostics | M3OT `1/rgb` + `2/rgb` | Single-feature AUC and collinearity scan over 16 calibrator features on labeled frames `1-600` | `outputs/m3ot_reid/exp_20260520_004_calibrator_feature_diagnostics/` | mainline | Best overall features are `temporal_count` AUC `0.788695`, `local_aspect` AUC `0.726299`, and `reid_similarity` AUC `0.629772`; `reid_margin`, `support_score`, and `mutual` are near-random; no `|corr|>0.85` pairs. | Prioritize pseudo-temporal/proposal-quality feature engineering before full OSNet replacement. |
| `exp_20260520_005_temporal_feature_probe` | 2026-05-20 | M3OT pseudo-tracklet temporal feature probe | M3OT `1/rgb` + `2/rgb` | Add pseudo-tracklet features, IoU sensitivity, window span diagnostics, and Logistic A/B/C controls with multi-block threshold guards | `outputs/m3ot_reid/exp_20260520_005_temporal_feature_probe/` | mainline | Best pseudo-temporal AUC stays below pass floor (`0.644787` at IoU `0.30`), all IoUs fall back to `p0.80`, and threshold guard pass is `0`, though Logistic C improves validation mean F1. | Do not promote these features as final yet; use as diagnostic or redesign temporal-risk proxy. |
| `exp_20260521_001_gt_track_age_upper_bound` | 2026-05-21 | M3OT GT-track-state upper bound | M3OT `1/rgb` + `2/rgb` | Add oracle GT track state to promotion calibrator | `outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound/` | baseline | Oracle local GT match makes promotion perfect; promote label equals local proposal validity in this sample set. | Do not integrate GT features; prioritize deployable local-validity proxy. |
| `exp_20260524_001_m3ot_view_relevance_audit` | 2026-05-24 | M3OT view relevance audit | M3OT `1/rgb` + `2/rgb` | Audit frame overlap, target visibility, proposal same-track support, and support noise | `outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/` | mainline | Frame overlap exists, but only `311/1044` local-valid rows have same-track support and support noise is `0.866562`. | Reject synchronized-source2-as-guaranteed-evidence; require view relevance gate. |
| `exp_20260524_002_view_relevance_predictor_probe` | 2026-05-24 | View relevance predictor probe | M3OT `1/rgb` + `2/rgb` | Train lightweight non-GT predictors for local validity, view relevance, and support match; run oracle ablation | `outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe/` | baseline | Oracle `local_valid` makes promotion perfect; non-GT local-valid AUC is usable on `301-500`, but view/same-track predictors are unstable under held-out prevalence shift. | Diagnostic accepted; build local proposal-validity gate first, then view relevance guard. |
| `exp_20260524_003_track_aware_proposal_quality_oracle` | 2026-05-24 | Track-aware proposal-quality oracle | M3OT `1/rgb` source1 | Label detector proposals using MOT track-confirmed local validity across IoU/window grid | `outputs/m3ot_reid/exp_20260524_003_track_aware_proposal_quality_oracle/` | mainline | All scanned configs passed the validation/test oracle headroom guard; strict IoU `0.50`, window `3` keeps valid retention `0.986654/0.985411` on `301-400/401-500` with low-conf rejectable rate `1.0`. | Accept track-confirmed proposal labels; next design a proposal-quality head or detector auxiliary target, without changing YOLO loss yet. |
| `exp_20260524_004_track_confirmed_proposal_quality_head` | 2026-05-24 | Track-confirmed proposal-quality head | M3OT `1/rgb` source1 | Train source1-only score/scalar/frozen ROI logistic probes on track-confirmed proposal labels | `outputs/m3ot_reid/exp_20260524_004_track_confirmed_proposal_quality_head/` | negative | ROI features improve reject rate vs score, but `roi_scalar` fails precision on `401-500` (`0.802617`) and collapses on `501-600` (`0.367925`). | Do not integrate this head or change YOLO loss; frozen ROI/scalar features are not enough for a deployable gate. |
| `exp_20260524_005_spatial_pooling_proposal_quality_probe` | 2026-05-24 | Spatial pooling proposal-quality probe | M3OT `1/rgb` source1 | Train GeM/projection/attention/part-attention quality heads on frozen ROI tensors | `outputs/m3ot_reid/exp_20260524_005_spatial_pooling_proposal_quality_probe/` | negative | Trainable spatial pooling improves reject signal, but no variant has passing seeds; best mean `401-500` precision is `0.814101` and stress precision remains about `0.35`. | Reject frozen ROI adapter direction as deployable; next consider true detector-head auxiliary training or explicit temporal supervision/features. |
| `exp_20260524_006_temporal_proposal_quality_gate` | 2026-05-24 | Temporal proposal-quality gate | M3OT `1/rgb` source1 | Add past-only pseudo-tracklet features and train L2/Elastic-Net logistic gates on track-confirmed proposal labels | `outputs/m3ot_reid/exp_20260524_006_temporal_proposal_quality_gate/` | negative | Temporal features improve reject rate and AUC; `temporal_elastic` reaches test AUC `0.848298` and reject `0.424370`, but precision is `0.842348 < 0.86` and stress precision remains about `0.36`. | Keep as strongest source1-only diagnostic so far; do not integrate before drift/precision risk is solved. |
| `exp_20260525_001_local_proposal_validity_gate` | 2026-05-24 | Local proposal validity gate | M3OT `1/rgb` + `2/rgb` | Train a local-first gate on deduplicated local candidates with multi-block precision guard | `outputs/m3ot_reid/exp_20260525_001_local_proposal_validity_gate/` | baseline | Selected `local_temporal@0.73` passes, but later strict audit shows it is a leaky reference rather than clean pre-support gate. | Keep as diagnostic upper reference only; superseded by strict audit. |
| `exp_20260525_002_strict_local_validity_gate` | 2026-05-24 | Strict local validity gate | M3OT `1/rgb` + `2/rgb` | Recompute source1-only local tracklet features and compare against leaky temporal reference | `outputs/m3ot_reid/exp_20260525_002_strict_local_validity_gate/` | negative | Strict source1-only features pass AUC guard but fail threshold guard; old `local_temporal` still passes only as leaky reference. | Do not integrate current local-temporal gate before support; redesign local validity. |
| `exp_20260517_001_finite_lookahead_rolling_scheduler` | 2026-05-17 | Finite-lookahead rolling scheduler | VisDrone tuned deltas + synthetic arrival traces | Add `rolling_lookahead_min_cost_flow` with deterministic future back-pressure forecast; sweep lookahead length and pressure weight | `outputs/communication_selector/exp_20260517_001_finite_lookahead_rolling_scheduler_narrow/` | mainline | Best setting `lookahead_steps=5`, weight `0.020`: relative utility gain `+6.14%` vs myopic rolling MCF with deadline miss gap `+0.016167`. Low-load `0.25` is negative. | Accept lookahead as congested-regime scheduler baseline; keep myopic MCF for low-load/simple regimes. |

## Current Mainline Chain

1. `exp_20260428_003` tuned the balanced B3 operating point.
2. `exp_20260428_004` validated `B3_TUNED` on VisDrone synthetic degradations.
3. `exp_20260429_001/002/003/005` moved from representation quality into communication-aware selection.
4. `exp_20260506_001` added action-specific safety guards.
5. `exp_20260509_002` is the latest external full-split DroneVehicle validation.
6. `exp_20260514_001` moves the selector into multi-front / multi-back
   assignment under shared capacity.
7. `exp_20260514_002` maps the first assignment stress boundary over fleet size
   and resource budgets.
8. `exp_20260514_003` upgrades the small exhaustive oracle into a scalable
   back-slot min-cost-flow optimizer.
9. `exp_20260514_004` moves static assignment into rolling-horizon scheduling
   with time-varying arrivals and back-queue residuals.
10. `exp_20260517_001` adds the first M3OT true-source adapter and shows that
    real cross-source fusion needs geometry-aware association rather than raw
    image-plane IoU.
11. `exp_20260517_002` confirms that M3OT `1/rgb` and `2/rgb` share target IDs,
    but their boxes are far apart in image space, explaining the B2 FP failure.
12. `exp_20260517_003` checks same-source RGB/IR. It is more aligned than
    cross-UAV RGB/RGB, but current B2/B3 still does not yield a usable fusion
    gain without modality-specific calibration.
13. `exp_20260517_004` shows why: the current VisDrone-style `best.pt` is not
    a reliable M3OT IR detector, especially on `1/ir`.
14. `exp_20260517_005` verifies that sampled `1/ir` GT overlays look correctly
    paired, so detector fine-tuning is the next step.
15. `exp_20260517_006` creates the YOLO-format M3OT RGB/IR vehicle dataset for
    fine-tuning, using MOT `gt.txt` rather than stale COCO paths.
16. `exp_20260517_007` verifies that the M3OT YOLO dataset can run a one-epoch
    YOLO fine-tuning smoke on Jetson CUDA and save detector checkpoints.
17. `exp_20260518_001` runs a 3-epoch balanced M3OT fine-tune and shows that
    aggregate detector quality improves; its initial `1/ir` zero-TP row was
    later superseded by `exp_20260518_002`.
18. `exp_20260518_002` diagnoses `1/ir` and finds a stale COCO GT mismatch:
    the detector is usable when evaluated against sequence-local MOT-derived GT.
19. `exp_20260518_003` adds a cross-UAV mapping-association harness and rejects
    a single global `2/rgb -> 1/rgb` image-plane mapping; true cross-UAV fusion
    needs rolling/windowed, appearance-aware, track-aware, or dataset-geometry
    association.
20. `exp_20260518_004` tests simple appearance-aware association. It finds real
    signal on full n600 (`combined` AUC `0.694796`) but not enough reliability
    for final B2/B3 fusion without stronger ROI features or top-k filtering.
21. `exp_20260518_005` tests whether simple appearance can work as a Top-k
    shortlist. Full n600 still fails the threshold (`combined` Top-5
    `0.553863`), so the next association step should use YOLO ROI/ReID
    embeddings.
22. `exp_20260518_006` tests YOLO ROI pooled embeddings. Simple mean/max pooling
    from detector features does not improve full-sequence association; best
    n600 `l15` Top-5 is only `0.520751`.
23. `exp_20260519_001` trains lightweight ReID heads on frozen YOLO `l15` ROI
    features. The `gem_proj` head gives the first positive cross-UAV association
    evidence from YOLO latent features, improving test Rank-1 by `+0.116771`
    and mAP by `+0.102624` over the resized-ROI mean/max baseline.
24. `exp_20260519_002` validates `gem_proj` beyond GT ROI diagnostics. The
    seed-11 repeat remains positive, and proposal-level association passes on
    B0/B1 detector outputs; B0 `gem_proj` reaches Rank-5 `0.822397` and mAP
    `0.536469`.
25. `exp_20260519_003` converts ReID association into a conservative fusion
    gate. It avoids image-space FP collapse but produces only tiny balanced F1
    gain; proposal calibration or temporal support is needed before a strong
    true-fusion claim.
26. `exp_20260519_004` tests whether proposal-level hard-negative ReID training
    fixes that bottleneck. It does not beat the old GT-ROI `gem_proj` on B1
    Rank-5 or mAP, so do not run another fusion sweep with these heads.
27. `exp_20260519_005` adds quality, mutual-nearest-neighbor, and temporal
    gates to the existing ReID fusion. Quality helps slightly, mutual adds no
    extra filter after quality, and hard temporal persistence is too strict.
28. `exp_20260519_006` replaces hard temporal support with soft local-tracklet
    accumulation. It behaves as a conservative precision filter but stays below
    the previous Q/QM best F1, so hand-tuned QMS is not the next baseline.
29. `exp_20260519_007` trains a lightweight learned promotion calibrator on the
    same YOLO `gem_proj` ReID signals. Best B2 CAL reaches F1 `0.799578`,
    beating both B0 and Q/QM, so learned calibration becomes the next M3OT
    fusion baseline.
30. `exp_20260519_008` tests whether validation-selected calibrator thresholds
    transfer. The selected `p0.50` over-promotes on test and falls below B0/Q,
    so threshold protocol is not stable yet.
31. `exp_20260519_009` compares conservative threshold rules. `p0.60` remains
    too permissive, while `p0.80` passes test F1/recall/precision and becomes
    the current conservative learned-calibrator operating point.
32. `exp_20260520_001` tests the proposed calibrated budget top-k gate offline
    at candidate level. It does not pass: calibration gains do not transfer
    strongly, and the selected budget policy loses the precision protection of
    `p0.80` on the held-out block.
33. `exp_20260520_002` generates labeled candidate samples for frames
    `301-600`, closing the data gap that prevented candidate-level held-out
    validation.
34. `exp_20260520_003` reruns the budget idea with multi-block conservative
    selection. It falls back to `raw p0.80`: Platt/Isotonic fail calibration
    transfer, and no simple budget policy passes both validation blocks.
35. `exp_20260520_004` diagnoses the 16 calibrator features directly. The
    strongest signal is temporal/proposal-like (`temporal_count`,
    `local_aspect`), while `reid_similarity` is only medium and `reid_margin`
    is near-random for promotion labels.
36. `exp_20260520_005` tests pseudo-tracklet temporal features with IoU
    sensitivity. The best new feature reaches only AUC `0.644787`, and all
    logistic variants fail the multi-block threshold guard, so pseudo-temporal
    smoothing is not promoted.
37. `exp_20260520_006` implements a lightweight OSNet promotion-probe harness;
    without an external checkpoint it is only a random-init wiring/latency
    smoke.
38. `exp_20260520_007` runs the available ImageNet-pretrained torchreid
    OSNet-x0.25 smoke. It fails the AUC/delta and batch-1 Jetson latency
    guards, so it is rejected as a drop-in replacement.
39. `exp_20260521_001` runs a GT-track-state upper-bound diagnostic. The oracle
    C model passes perfectly, but `gt_match_audit.csv` shows the label is
    exactly equivalent to local GT match; the actionable conclusion is to build
    a deployable local proposal-validity proxy.
40. `exp_20260524_001` audits the missing M3OT view-relevance assumption. Frame
    overlap exists, but only `311/1044` local-valid rows have selected
    same-track support and high-confidence support noise is `0.866562`, so
    synchronized source2 cannot be treated as guaranteed useful evidence.
41. `exp_20260524_002` probes deployable non-GT predictors and oracle layers.
    Oracle `local_valid` makes promotion perfect, while lightweight
    `target_visible_in_support` and same-track support predictors are unstable
    on held-out blocks. Build local proposal validity first, then view
    relevance gating.
42. `exp_20260525_001` implements the conservative local proposal-validity
    first-stage gate. `local_temporal@0.73` passes the multi-block precision
    guard and held-out AUC guard on deduplicated local candidates; support
    matching should only run after a clean local gate.
43. `exp_20260525_002` checks whether that gate is truly pre-support. Strict
    source1-only tracklet features pass AUC but fail the precision threshold
    guard, while the previous `local_temporal` pass remains a leaky reference.
    Do not integrate it before support matching.
44. `exp_20260517_001` adds finite lookahead and shows a positive utility trade
    under congestion, while low-load cases still favor myopic rolling MCF.

## Ideas Not Yet Settled

- Independent greedy front/back choice is only a baseline; it should be extended to multi-front/multi-back capacity-aware assignment.
- Ridge is only a baseline predictor; its poor `H/HC` behavior does not reject YOLO latent features.
- DroneVehicle predictor transfer is positive but not paper-grade as a zero-shot trigger.
- Strong synthetic fog is a detector-domain failure mode under `weights/best.pt`, not a reliable collaboration opportunity.
