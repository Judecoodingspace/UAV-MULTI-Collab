# Migration Log — 2026-05-11

## Migration Summary

- Source: `/home/nvidia/jetson_split/` (untouched)
- Destination: `/home/nvidia/uav-multi-collab/`
- Date: 2026-05-11
- Method: `cp` (copy only, no files moved or deleted from source)

## Files Migrated (by category)

### Root-level files (7)
- README.md, AGENTS.md, EXPERIMENT_CONCEPTS.md
- SETUP.md, USAGE.md, RESULTS.md, .gitignore

### summary_md/ (24 .md files)
- current_status.md, multi_uav_backend_fusion_summary.md
- paper_main_thread.md, swarm_selection_skeleton.md
- phase2_execution_mode_runbook.md
- codex_notes/20260428_semantic_fusion_selector_handoff.md
- experiments/ (18 selected cards from exp_20260428_001 to exp_20260509_002)

### scripts/ (15 .py files)
- run_dronevehicle_budgeted_gain_prediction.py
- predict_v_trigger.py
- run_backend_review_experiment.py
- run_communication_selection_matrix.py
- run_communication_selection_scenario.py
- run_image_level_gain_prediction.py
- run_swarm_selection_scenario.py
- build_swarm_performance_bank.py
- build_communication_representation_bank.py
- build_task_aware_representation_report.py
- eval_phase2_scale_aware_gt.py
- run_transfer_calibration_curve.py
- convert_dronevehicle_to_yolo.py
- convert_visdrone_det_to_yolo.py
- sweep_backend_b3_thresholds.py

### src/ (23 .py files, all source modules)
- jetson_split_executor.py
- compression/ (full)
- detection/ (full)
- phase2_execution/ (full)
- swarm_selection/ (full)

### tests/ (11 test files)
- All test_*.py files

### configs/ (3 files)
- device_profiles/orin_nx_maxn.json
- fleet_scenarios/semantic_comm_three_uav_back_queue_tradeoff.json
- fleet_scenarios/three_uav_near_idle_vs_far_busy.json

### literature_insights/ (5 files)
- paper3-conditional-collaboration/ (full directory)

### weights/ (1 file)
- best.pt

### data/ (VisDrone only)
- visdrone_det_yolo/ (YOLO-formatted labels + symlinks to images)
- VisDrone2019-DET-val/ (raw images, 81MB)

### outputs/ (key stable outputs)
- backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned/
- backend_review/20260419_visdrone_b3_tuned_formal_n100/
- communication_selector/exp_20260509_002_dronevehicle_budgeted_feature_gate_full/
- communication_selector/exp_20260509_001_dronevehicle_budgeted_feature_gate_n300/
- communication_selector/exp_20260429_008_image_level_gain_prediction/
- communication_selector/matrix_20260429_b3_tuned_mc500/
- swarm_selection/performance_bank.csv

---

## Files Excluded from Migration

### Phase-1 split/codec profiling scripts (archived, not current mainline)
- scripts/benchmark_bbox_representations_jetson.py
- scripts/benchmark_full_local_jetson.py
- scripts/benchmark_split_codec_roundtrip_jetson.py
- scripts/benchmark_split_detection_consistency_jetson.py
- scripts/benchmark_split_prefix_batch_jetson.py
- scripts/benchmark_split_prefix_jetson.py
- scripts/benchmark_split_suffix_jetson.py
- scripts/benchmark_split_suffix_jetson_v2.py
- scripts/export_split_payload_jetson.py

### Phase-2 execution scripts (archived, not current mainline)
- scripts/apply_phase2_netem.py
- scripts/build_car_pseudo_labels_from_phase2.py
- scripts/build_device_winner_map.py
- scripts/build_phase1_winner_map.py
- scripts/build_phase2_execution_report.py
- scripts/build_split_scale_consistency.py
- scripts/device_profile_ctl.py
- scripts/eval_phase2_car_with_gt.py
- scripts/eval_roi_changed_subset.py
- scripts/eval_roi_triggered_subset.py
- scripts/phase2_background_load.py
- scripts/phase2_link_proxy.py
- scripts/phase2_receiver.py
- scripts/run_device_phase1_suite.py
- scripts/run_phase2_execution_suite.py
- scripts/run_phase2_nvpmodel_study.sh
- scripts/run_phase2_proxy_matrix.sh

### summary_md experiment cards excluded (intermediate/obsolete)
- exp_20260428_005_roi_fallback_pilot.md (ROI fallback — negative results)
- exp_20260428_006_roi_triggered_subset_eval.md (ROI fallback)
- exp_20260428_007_roi_changed_subset_and_v2_pilot.md (ROI fallback)
- exp_20260429_004_monte_carlo_occupancy_sampling.md (intermediate)
- exp_20260429_006_multi_action_selector_sensitivity.md (intermediate)
- exp_20260429_007_cost_sensitivity.md (intermediate)
- exp_20260429_009_visual_state_features.md (intermediate)
- exp_20260429_010_loso_state_threshold_tree.md (intermediate)
- exp_20260429_011_learned_state_guard_plots.md (intermediate)
- exp_20260430_001_action_specific_calibration.md (replaced by budgeted version)
- exp_20260430_002_uncertainty_guard_hybrid.md (replaced)
- exp_20260430_003_direct_regret_policy.md (replaced)
- exp_20260506_002_yolo_latent_image_predictor.md (replaced by budgeted gate)
- exp_20260506_003_latent_guard_safety_sweep.md (replaced)
- exp_20260506_004_visual_latent_hybrid_guard.md (replaced)
- exp_20260506_005_hybrid_action_guard_sweep.md (replaced)
- exp_20260506_006_continuous_blur_fog_guard_validation.md (replaced)

### summary_md other files excluded
- device_winner_map_experiment_plan.md (Phase-1, not current)
- github_submission_checklist.md (non-experiment)
- jetson_codec_phase1_one_page_conclusion.md (Phase-1)
- jetson_codec_phase1_winner_map_summary.md (Phase-1)
- jetson_split_handoff_summary.md (superseded by current_status.md)

### Root-level files excluded
- 1357202.png (untracked temp image)
- 2026-4-15.md (stale notes)
- AISO.tex (abandoned LaTeX draft)
- jetson_migration_guide.md (migration guide — consumed)
- Deng 等 - 2024 - ...pdf (raw PDF, insights in literature_insights/)

### Configs excluded (Phase-1 device/scenario configs)
- configs/device_profiles/cpu_fallback.json
- configs/device_profiles/orin_nx_10w.json
- configs/device_profiles/orin_nx_15w.json
- configs/device_profiles/orin_nx_20w.json
- configs/device_profiles/orin_nx_40w.json
- configs/device_profiles/server_remote.json
- configs/fleet_scenarios/energy_near_weak_front_far_strong_back_no_a4.json
- configs/fleet_scenarios/three_uav_far_medium_link.json
- configs/fleet_scenarios/three_uav_far_medium_link_no_a4.json
- configs/fleet_scenarios/three_uav_far_poor_link.json
- configs/fleet_scenarios/three_uav_far_poor_link_no_a4.json
- configs/fleet_scenarios/three_uav_near_idle_vs_far_busy_no_a4.json
- configs/fleet_scenarios/two_uav_near_weak_front_far_strong_back_collab_no_a4.json
- configs/fleet_scenarios/verify_near_front_good_vs_far_full_medium_no_a4.json

### Data excluded
- data/dronevehicle_car_yolo/ (not VisDrone)
- data/DroneVehicle_raw/ (not VisDrone)
- data/dronevehicle_yolo/ (not VisDrone)
- data/eval21/ (unknown purpose)
- data/task_3_dataset_2026_04_14_13_03_27_ultralytics yolo detection 1.0/ (old task set)

### Weights excluded
- weights/yolov8n.pt (not current primary)

### Outputs excluded (intermediate/obsolete runs)
- Majority of outputs/backend_review/ (all but 20260509_full and 20260419_visdrone)
- Majority of outputs/communication_selector/ (all but the 4 selected)
- All outputs/swarm_selection/ (except performance_bank.csv)

---

## Pending Re-evaluation (not migrated, not abandoned)

These ideas had negative or underwhelming results in the current linear-Ridge
framework but may succeed with different models (PCA + Ridge, nonlinear
regressors, etc.):

| Idea | Reason for Holding | Re-evaluation Condition |
|---|---|---|
| H features (~1870-dim YOLO latent) | Severe overfitting (n << p) | Try PCA reduction to 50-200 dims + Ridge, or tree-based model |
| HC features (top-32 latent) | Safer than H but still < V | Try different latent selection strategies |
| D features (detection state) | Consistently < V on utility | Try with nonlinear models (GBDT, small MLP) |
| ROI fallback | Negative utility in all tests | Try with nonlinear utility function |
| Split-feature S0/S1/S2 | Not tested in current framework | Try in new multi-UAV scenario contexts |

---

## Migration Notes

- Source project `/home/nvidia/jetson_split/` is completely untouched
- VisDrone image symlinks use relative paths (`../../VisDrone2019-DET-val/images/...`)
- `__pycache__` directories were stripped from `src/`
- No `data.yaml` path editing needed — the file uses `path: .` relative convention
- The `predict_v_trigger.py` embedded coefficients are from `exp_20260509_002, seed=37, fraction=0.40`
