# Current Experiment Stage

This is the short day-to-day handoff for the migrated project. Keep the long
history in `summary_md/current_status.md`; use this file for quick bootstrap.

## Current Mainline

- The repository is now a migrated multi-UAV collaborative perception project.
- Old split-YOLO work is a system baseline, not the central paper claim.
- `B0/B1/B2/B3` backend fusion is also now a baseline layer.
- The next research stage is multi-agent collaboration under contention.
- The target setting is no longer one front UAV choosing one best back UAV.
- The target setting is multiple front UAVs, multiple back UAVs or backends,
  shared links, shared queues, and limited compute capacity.
- Current pair-level selection is useful but idealized.
- Current pair-level selection is still independent greedy over candidates.
- Greedy choice should be reported as a baseline, not as the final algorithm.
- The stronger system question is joint assignment and scheduling.
- The joint decision should choose whether to collaborate.
- The joint decision should choose which semantic representation to transmit.
- The joint decision should choose which back UAV or backend receives it.
- The joint decision should respect link, queue, deadline, and compute
  capacity constraints.
- The current representation actions remain useful:
- `none / local_only`
- `B0 bbox_only_post_nms`
- `B1 proposal_rich_low_conf`
- `B2_RECALL`
- `B3_TUNED`
- optional split-feature references `S0/S1/S2`
- `B3_TUNED` is the balanced semantic-fusion baseline.
- `B2_RECALL` is the recall-first action and should be guarded.
- `B2_RECALL` should not be treated as an always-on policy.
- `proposal_rich` metadata remains the practical representation mainline.
- Split features are high-payload references rather than the main contribution.
- Image-level prediction should target collaboration gain, not only degradation
  class labels.
- Current ridge predictors are baselines.
- YOLO latent or `H/HC` features are not rejected.
- The previous `H/HC` failures most likely reflect small data, high dimension,
  and linear-model limitations.
- Future predictor work should include dimensionality reduction and nonlinear
  models before judging semantic latent features.
- Future multi-agent work should include capacity-aware assignment,
  min-cost flow, auction/CBBA, or rolling-horizon scheduling.
- MARL is a later option, not the next minimal step.

## Current Effective Conclusions

- Fine-tuned `weights/best.pt` is the active checkpoint.
- `weights/best.pt` uses a VisDrone-style class map.
- VisDrone `car` prediction class is `3`.
- VisDrone GT `car` class is `3`.
- Converted DroneVehicle all-vehicle GT uses class `0`.
- DroneVehicle vehicle prediction should merge VisDrone classes `3`, `4`, `5`,
  and `8` when evaluating all vehicles.
- Current visible data in this checkout includes `data/VisDrone2019-DET-val/`.
- Current visible data in this checkout includes `data/visdrone_det_yolo/`.
- `weights/best.pt` is present.
- The DroneVehicle dataset directory is not visible in the current checkout.
- DroneVehicle output CSVs are still present and documented.
- CUDA works on the Jetson outside the restricted Codex sandbox.
- GPU formal runs should use `--device cuda:0`.
- CPU runs are only wiring/debug baselines unless explicitly labeled.
- The formal VisDrone tuned result supports `B3_TUNED` as balanced fusion.
- Non-fog VisDrone `B3_TUNED - B0` mean deltas:
- precision `-0.003590`
- recall `+0.024123`
- F1 `+0.011585`
- small recall `+0.024242`
- latency `+13.648764 ms`
- payload `+4683.956667 bytes`
- `B3_TUNED` keeps precision close to `B0` while improving recall.
- Original/default `B3` is too permissive and should not be used for balanced
  claims.
- `B2_RECALL` is useful in recall-critical regimes but has precision risk.
- Action-specific guards are implemented and tested.
- A single global precision guard is too blunt.
- Per-action guards allow `B2_RECALL` to be vetoed while `B3_TUNED` remains
  selectable.
- Communication selector results identify operating regions.
- `downscale_0.25` and `occlusion` are robust collaboration-trigger regimes.
- `blur_heavy` and synthetic `fog` are stable reject regimes in the current
  selector setting.
- `mixed`, `clean`, and `dark_heavy` are cost- and queue-sensitive regimes.
- Strong synthetic fog is a detector-domain failure mode under current weights.
- Do not claim real fog robustness from the current synthetic fog results.
- DroneVehicle external validation confirms semantic-fusion opportunity.
- On full DroneVehicle RGB val, `B3_TUNED` improves F1 over `B0`.
- On full DroneVehicle RGB val, `B2_RECALL` improves recall over `B0`.
- DroneVehicle predictor transfer is not solved.
- Target calibration helps but still over-triggers.
- Budgeted selection reduces false triggers compared with always triggering
  `B2_RECALL`.
- Visual proxy features currently beat detection/proposal-state features on the
  DroneVehicle budgeted predictor.
- This does not prove detection/proposal features are useless.
- This does not prove YOLO latent features are useless.
- The next predictor step should test compact or nonlinear latent use.
- Current `ridge_V_hard_topk` is a batch-budget ranking probe.
- A hard top-k batch policy is not automatically a streaming online trigger.
- The first multi-front / multi-back assignment experiment is now complete.
- In `exp_20260514_001`, independent greedy overbooked the shared fast back
  UAV: deterministic capacity violations `3`, deadline misses `1`, regret
  versus global `0.007652`.
- In the same deterministic run, `capacity_aware_greedy` matched
  `global_matching` with realized utility `0.052160` and zero violations.
- In the 500-sample occupancy Monte Carlo, independent greedy mean regret was
  `0.005289`; capacity-aware greedy mean regret was `0.000175`.
- Use independent greedy only as a failure baseline. Use capacity-aware greedy
  as the first practical assignment policy and global matching as the
  small-scenario oracle.
- The first assignment stress sweep is complete.
- In `exp_20260514_002`, independent greedy failed in `97.22%` of `216`
  front/back/capacity/deadline/payload configurations.
- In the same sweep, `capacity_aware_greedy` stayed within absolute regret
  `0.001` of `global_matching` in `95.37%` of configurations.
- Mean valid regret was `0.009794` for independent greedy versus `0.000148`
  for capacity-aware greedy.
- Independent greedy only had no hard violation in `6 / 216` configurations:
  two fronts, per-back capacity `2`, payload budget `10000 bytes`, and deadline
  at least `60 ms`.
- The min-cost-flow assignment optimizer is now implemented and validated.
- In `exp_20260514_003`, `min_cost_flow` matched exhaustive
  `global_matching` in `512 / 540` small cases (`94.81%` exact rate).
- Mean `min_cost_flow` gap versus exhaustive global was `0.000011`; max gap was
  `0.000209`.
- Medium cases up to `16` fronts and `6` backs ran without exhaustive search;
  max `min_cost_flow` runtime was `7.491648 ms`.
- Use `min_cost_flow` as the scalable static assignment optimizer. Keep
  exhaustive `global_matching` only for small alignment checks.
- The finite-lookahead rolling scheduler is now implemented and validated.
- In `exp_20260517_001`, the best tested setting
  `lookahead_steps=5`, `lookahead_pressure_weight=0.020` improved mean utility
  by `+6.14%` versus myopic `rolling_min_cost_flow`, with deadline miss gap
  `+0.016167`.
- Use finite lookahead as a congested-regime scheduler baseline, not as an
  unconditional replacement for myopic rolling MCF.
- At offered load `0.25`, lookahead was slightly negative and increased
  deadline miss; add a load/residual guard before treating it as a deployable
  online policy.
- M3OT `1/rgb` + `2/rgb` true cross-UAV fusion now has a mapped-association
  harness, but `exp_20260518_003` rejects a single global `2/rgb -> 1/rgb`
  image-plane mapping: identity/affine/poly2 all have test pass rate `0.0` on
  frames `301-600`.
- `exp_20260518_004` shows simple appearance-aware association is more
  promising than image-space/global mapping but not yet enough: full n600
  combined RGB/HSV/edge histogram AUC `0.694796`, top-1 `0.413245`.
- `exp_20260518_005` tested Top-k matching for those simple appearance features;
  full n600 still fails the shortlist threshold: combined Top-3 `0.441943`,
  Top-5 `0.553863`, MRR `0.427682`.
- `exp_20260518_006` tested YOLO ROI mean/max pooled embeddings from layers
  `15/18/21`; full n600 still fails, with best `l15` Top-5 `0.520751`.
- `exp_20260519_001` trains a lightweight ReID head on frozen YOLO `l15` ROI
  features. This is the first positive YOLO-latent association result:
  `gem_proj` on held-out frames `301-600` improves over resized-ROI
  `meanmax_l2` by Rank-1 `+0.116771`, Rank-5 `+0.061128`, mAP `+0.102624`, and
  AUC `+0.098747`.
- GeM alone is not enough; the useful gain comes from supervised projection
  into a ReID-style embedding space.
- `exp_20260519_002` validates `gem_proj` stability and detector-proposal
  association. Seed-11 repeat remains positive, and proposal-level B0/B1
  association also passes. B0 `gem_proj` reaches Rank-5 `0.822397` and mAP
  `0.536469`; B1 `gem_proj` reaches Rank-5 `0.772016` and mAP `0.499424`.
- Do not claim final true cross-UAV fusion yet, because the latest result is
  still association quality, not fused detection F1. The next step should
  implement ReID-gated B3/B2 association and evaluate detection quality versus
  B0.
- `exp_20260519_003` implements that ReID-gated B3/B2 association. It confirms
  ReID support is safer than image-space B2, but final detection quality gains
  are too small for a strong fusion claim: best balanced `REID_B3_TUNED@0.75`
  F1 is `0.795571` versus B0 `0.795396`; recall-first `REID_B2_RECALL@0.55`
  raises recall to `0.858963` but lowers F1 to `0.792944`.
- `exp_20260519_004` tests detector-proposal ReID training with hard
  negatives. This does not solve the bottleneck: B1 `proposal_matched_gem_proj`
  ties old GT-ROI mAP (`0.499543` vs `0.499424`) but drops Rank-5 by
  `-0.053497`; B1 `proposal_bgneg_gem_proj` drops mAP by `-0.013211`.
- Do not run another final fusion sweep with the proposal-trained heads from
  `exp_20260519_004`.
- The current bottleneck is now more specifically temporal/proposal-quality
  filtering, not simply GT-ROI versus detector-proposal ReID training. The next
  step should add temporal/track-aware support or stronger proposal-quality
  calibration before another final fusion sweep.
- `exp_20260519_005` implements the first minimal temporal/proposal-quality
  gate on top of the old GT-ROI `gem_proj` head. Quality gating improves best
  F1 slightly: `REID_B3_TUNED_Q@0.65` reaches F1 `0.796005` versus B0
  `0.795396`.
- In the same run, mutual nearest-neighbor adds no extra filtering after the
  quality gate, and hard temporal persistence is too strict: B3 `QMT` promotes
  nothing and collapses to B0.
- `exp_20260519_006` replaces the hard temporal count with a soft local
  tracklet support score. Best B3 QMS is
  `REID_B3_TUNED_QMS@0.65_s1.60`: precision `0.747899`, recall `0.850318`,
  F1 `0.795827`.
- Soft QMS is more conservative than Q/QM and improves precision versus the
  previous best Q/QM row, but loses recall and does not beat Q/QM F1
  `0.796005`.
- Do not replace Q/QM with the current hand-tuned QMS gate. If temporal support
  is revisited, prefer a learned calibrator or one narrow threshold check
  before adding heavier OSNet/ResNet18 embeddings.
- `exp_20260519_007` implements that learned calibrator with a NumPy logistic
  model trained on frames `1-300`. It is the first clear M3OT learned-promotion
  fusion improvement.
- Best learned row is `REID_B2_RECALL_CAL_LOGREG@p0.70`: precision `0.745476`,
  recall `0.862147`, F1 `0.799578`.
- This beats B0 by F1 `+0.004182` and previous Q/QM by F1 `+0.003573`, while
  satisfying the planned precision/recall/F1 pass rule.
- Treat learned promotion calibration as the next M3OT fusion baseline. Before
  OSNet/ResNet18, validate threshold selection and split/seed stability.
- `exp_20260519_008` performs that threshold-protocol validation. It trains on
  frames `1-200`, selects `p0.50` on validation frames `201-300`, then tests
  only that threshold on frames `301-600`.
- The selected threshold fails on test: best selected row
  `REID_B2_RECALL_CAL_LOGREG@p0.50` has precision `0.723684`, recall
  `0.875796`, F1 `0.792507`, below B0 and Q/QM.
- Current learned calibration remains promising, but the threshold-selection
  protocol is not stable. Do not freeze `p0.70` or `p0.50` as final; improve
  precision-constrained calibration before OSNet/ResNet18.
- `exp_20260519_009` tests conservative threshold rules using the same
  `exp_008` calibrator. Validation precision floor `0.86` selects `p0.60`,
  but `p0.60` remains too permissive on test.
- Conservative `p0.80` passes on frames `301-600`: best B3 CAL precision
  `0.745067`, recall `0.858963`, F1 `0.797971`; best B2 CAL F1 is
  `0.797886`.
- Keep `p0.80` as the current conservative learned-calibrator operating point
  for this split. Do not call threshold generalization fully solved until a
  stricter validation rule selects `p0.80` directly on another split.
- `exp_20260520_001` tested the proposed calibrated budget top-k gate offline
  at candidate level before changing the fusion script.
- The offline budget experiment is negative: Isotonic held-out ECE improves
  only from `0.085267` to `0.078817` and worsens Brier/NLL; the selected
  `isotonic_topk5_lambda1.00_local_score` policy transfers to held-out
  precision `0.800000` and false-promotion rate `0.200000`.
- Do not integrate budget top-k into `run_m3ot_reid_gated_fusion.py` yet.
- Keep conservative `p0.80` until labeled `301-600` candidate samples or a
  stricter multi-block validation rule shows budget can protect precision.
- `exp_20260520_002` generated held-out labeled candidate samples for
  `301-600`: `724` rows, `210` positives, `514` negatives, formal run on
  Jetson `cuda:0`.
- `exp_20260520_003` reran budget selection with multi-block guards over
  validation blocks `251-300` and `301-400`.
- The stricter protocol fell back to `raw_fixed_p0.80`: Platt/Isotonic both
  failed selection-block calibration rules, and no budget candidate among `72`
  scanned policies satisfied precision/FPR guards on both validation blocks.
- Current decision is stronger: stop tuning simple `(k, lambda,
  local_score/support_score/reid_margin)` budget policies for now. Keep
  `p0.80` until a stronger precision-risk proxy or adaptive drift fallback is
  designed.
- `exp_20260520_004` completed the P2 feature diagnostic over labeled
  candidate frames `1-600`.
- Best overall single-feature AUCs are `temporal_count=0.788695`,
  `local_aspect=0.726299`, and `reid_similarity=0.629772`.
- `reid_margin=0.508759`, `support_score` best-AUC `0.504084`, and
  `mutual=0.504754` are near-random for promotion labels, explaining why
  simple margin/support risk proxies failed.
- No feature pairs exceeded `|corr| > 0.85`; the issue is weak/unstable signal,
  not obvious linear collinearity.
- Next feature step should prioritize pseudo-temporal/proposal-quality features
  before full OSNet replacement. OSNet remains a possible ablation if temporal
  feature engineering does not improve validation/test behavior.
- `exp_20260520_005` implements and runs the P1 pseudo-tracklet feature probe.
- Candidate samples include actual window span, local/support continuity,
  windowed ReID statistics, and relative deltas.
- Formal CUDA generation completed for pseudo-track IoU `0.30/0.50/0.70`,
  each with `2464` rows, `1044` positives, and `1420` negatives.
- The best pseudo-temporal feature is `reid_similarity_window_mean`, but it
  does not pass the feature criterion: best AUC is `0.644787` at IoU `0.30`,
  below the `0.65` floor and below `local_aspect=0.726299`.
- The Logistic C model improves validation mean F1 over A, but every IoU falls
  back to `p0.80` and threshold guard pass is `0`, so do not promote these
  pseudo-temporal features as the final calibrator.
- `exp_20260520_006` is implemented under `summary_md/experiments/2026-5-20/` as
  the next single experiment: replace only the ReID embedding with lightweight
  OSNet-x0.25 and test promote-label AUC plus Jetson latency.
- `torchreid` is not installed, so the repo now has a local dependency-free
  OSNet-x0.25 style wrapper. Formal AUC claims require an external
  `--osnet-checkpoint`; random-init smoke is only a wiring/latency-path check.
- `exp_20260520_007` installs `torchreid`/`gdown` only into isolated
  `/tmp/uav_osnet_deps/` and runs the available ImageNet-pretrained
  torchreid OSNet-x0.25 on Jetson `cuda:0`.
- The OSNet smoke fails: frames `301-330` AUC `0.609566`, delta over same-row
  gem_proj `+0.047553`, batch-1 p95 latency `35.238821 ms/ROI`.
- Batch `8` and `16` amortized latency are below `5 ms/ROI`, but the planned
  strict latency guard fails because batch `1` does not pass.
- Do not run the full `1-600` OSNet sweep with this ImageNet checkpoint; it is
  rejected as a drop-in replacement.
- `exp_20260521_001` implements the GT-track-state upper-bound diagnostic for
  M3OT promotion candidates.
- It passes the oracle feature criterion: C
  `old16 + temporal_count + age-only` selects threshold `0.50`, has
  `threshold_guard_pass=1`, validation mean F1 `1.000000`, and test `401-500`
  F1 `1.000000`.
- The result is intentionally not deployable: `gt_match_audit.csv` shows that
  the promote label is exactly equivalent to local GT match in this candidate
  file (`label=1`: `1044/1044` local matched; `label=0`: `0/1420` local
  matched).
- Interpret the pass as evidence that local proposal validity / track
  confirmation is the missing risk signal, not as evidence to integrate GT age.
- The next deployable experiment should approximate local target validity with
  proposal-quality or tracker-confirmation features under the `<5 ms` Jetson
  feature-extraction budget.
- `exp_20260524_001` audits the missing view-relevance assumption for M3OT
  `1/rgb` target and `2/rgb` support.
- Frame-level overlap exists, with overall target-side shared-track ratio mean
  `0.708228` and `551/600` frames having at least one shared GT track.
- Proposal-level support is weak: only `311/1044` local-valid rows have
  selected same-track support, so `support_detected_same_track_rate=0.297893`.
- Held-out blocks are much worse: same-track support rate is `0.030488` on
  `301-400`, `0.047619` on `401-500`, and `0` on `501-600`.
- High-confidence support is mostly noisy relative to the current local target:
  `support_noise_rate=0.866562` overall and above `0.98` on `301-600`.
- Reject the implicit assumption that synchronized source2 necessarily
  provides useful evidence for source1. Future promotion/fusion must include a
  view-relevance gate after local proposal validity and before ReID/fusion.
- `exp_20260524_002` implements the follow-up view-relevance predictor probe.
- It separates deployable scores into `local_validity_score`,
  `view_relevance_score`, `support_match_score`, and `support_relevant_score`
  using only non-GT candidate/proposal proxy features.
- The oracle ablation confirms that promotion is dominated by local proposal
  validity: `C_plus_oracle_local_valid` gets validation F1 `1.000000`, test
  mean F1 `1.000000`, and threshold guard pass `1`.
- Oracle `target_visible_in_support` helps but cannot replace local validity:
  validation F1 `0.564103`, test mean F1 `0.750000`, and guard pass `1`.
- Oracle same-track support alone is too sparse and fails the threshold guard:
  validation F1 `0.219895`, test mean F1 `0.222222`.
- Lightweight non-GT local-valid prediction has useful ranking signal
  (`local_valid` AUC `0.768452` on `301-400`, `0.743472` on `401-500`), but
  fixed-threshold precision collapses under prevalence shift.
- Non-GT `target_visible_in_support` and `support_detected_same_track`
  predictors are not stable enough to integrate; same-track positives nearly
  vanish after frame `300`.
- Next deployable direction: build a local proposal-validity gate first, then
  add view relevance as a second-stage guard. Do not train same-track support
  as the primary gate until held-out positives are sufficient.
- `exp_20260525_001` implements that local proposal-validity gate on
  deduplicated local candidates, so each source1 proposal is counted once
  before any source2 support matching.
- The accepted gate is `local_temporal@0.73`: validation `301-400` AUC
  `0.906443`, precision `0.875000`; test `401-500` AUC `0.948285`, precision
  `1.000000`.
- The gate passes the configured AUC guard and multi-block precision guard.
  It is conservative: pass rate is `0.148148` on `301-400` and `0.070175` on
  `401-500`.
- `501-600` remains a sparse-positive stress block with only two deduplicated
  positive local candidates; the accepted threshold keeps none there, so do
  not claim full recall coverage from this gate.
- Future promotion/fusion simulation should enforce this order:
  local-validity gate first, then view relevance/support matching.
- `exp_20260525_002` audits whether `local_temporal@0.73` is truly usable as a
  pre-support gate by recomputing strict source1-only local tracklet features.
- The strict source1-only variants pass the AUC guard but fail the multi-block
  precision threshold guard:
  `strict_local_tracklet_iou010` validation AUC `0.834365`, test `401-500` AUC
  `0.798771`; `iou030` validation AUC `0.814252`, test `0.778290`; `iou050`
  validation AUC `0.777576`, test `0.786994`.
- The previous `local_temporal@0.73` still passes only as a leaky reference.
  Do not integrate it before support matching.
- Current decision: source1-only local tracklet features are cheap
  (`0.64-0.86 ms/frame`) but not sufficient for the required high-precision
  pre-support gate. Redesign local validity around detector/proposal quality or
  move the problem earlier into detector/proposal generation.
- `exp_20260524_003` moves that validity signal earlier with a track-aware
  proposal-quality oracle over source1 detector proposals.
- All scanned MOT-track-confirmed label configs pass the required headroom
  guard on `301-400` and `401-500`. A representative strict config
  (`match_iou=0.50`, `persistence_window=3`) has valid proposal retention
  `0.986654/0.985411`, invalid low-conf rejectable rate `1.0/1.0`, and
  ambiguous rate `0.059636/0.026786` on those two blocks.
- Diagnostic caveat: high-conf unconfirmed FP rises to `0.632653` on
  `501-600`, so a later learned head should not rely on score alone.
- Decision: accept track-confirmed proposal labels as enough oracle headroom
  to design a later proposal-quality head or detector auxiliary target. Do not
  modify YOLO loss until that training experiment is explicitly designed.
- `exp_20260524_004` trains that first source1-only proposal-quality probe
  using score, scalar proposal features, frozen YOLO layer-15 ROI mean/max, and
  ROI+scalar logistic heads.
- The probe is negative as a deployable gate. `roi_scalar` improves mean
  negative reject rate over `score_only` by `+0.166227`, but fails the required
  kept-precision guard on `401-500`: precision `0.802617`, retention
  `0.990579`, reject rate `0.239496`.
- `501-600` remains the stress failure: `roi_scalar` AUC `0.517309` and kept
  precision `0.367925`.
- Decision: do not connect this head to fusion and do not modify YOLO loss from
  this result. The oracle label is useful, but frozen ROI/scalar features are
  not enough; next work needs stronger temporal/proposal features or a true
  detector-head auxiliary training design with strict block validation.
- `exp_20260524_005` tests that first stronger-feature direction by reusing
  GeM, projection, attention, and part-attention pooling heads on frozen YOLO
  ROI tensors.
- The result is also negative as a deployable source1 proposal-quality gate.
  Trainable spatial pooling improves negative rejection over mean/max logistic
  (`part_attn_gem_proj_quality` reject gain `+0.410489`), but no seed passes
  the required precision/retention/reject guard on both `301-400` and
  `401-500`.
- Best mean `401-500` precision is still only `0.814101`, and all variants
  remain near `0.35` precision on the `501-600` stress block.
- Decision: frozen ROI adapter heads are now negative twice. Do not connect
  them to fusion and do not change YOLO loss from this adapter result alone.
  Next work should move to true detector-head auxiliary training or explicit
  temporal supervision/features.
- `exp_20260524_006` implements the explicit temporal supervision/features
  branch using past-only source1 pseudo-tracklet features and L2/Elastic-Net
  logistic gates on the track-confirmed proposal labels.
- Temporal features are the strongest source1-only diagnostic so far:
  `temporal_elastic` improves required-block mean negative reject rate over
  score by `+0.276106` and reaches test `401-500` AUC `0.848298`.
- The strict deployment guard still fails because test `401-500` kept
  precision is `0.842348`, below the `0.86` floor; stress `501-600` precision
  remains about `0.36`.
- Decision: temporal consistency is useful evidence but not yet a deployable
  pre-support gate. Do not integrate it into fusion until precision drift or
  the `501-600` failure mode is addressed.

## Latest Effective Outputs

- Main VisDrone tuned backend fusion:
- `outputs/backend_review/20260419_visdrone_b3_tuned_formal_n100/`
- Key files:
- `cost_quality_summary.csv`
- `scale_aware_gt.csv`
- `_analysis/delta_vs_b0.csv`
- `_analysis/summary_by_scenario_action.csv`
- Main B3 threshold sweep:
- `outputs/backend_review/20260419_visdrone_b3_threshold_sweep_high_score2/`
- Key files:
- `_analysis/aggregate_metrics.csv`
- `_analysis/scenario_metrics.csv`
- Communication B3 selector bank:
- `outputs/communication_selector/20260429_visdrone_b3_tuned/`
- Communication matrix output:
- `outputs/communication_selector/matrix_20260429_b3_tuned/`
- Monte Carlo communication matrix:
- `outputs/communication_selector/matrix_20260429_b3_tuned_mc500/`
- Current visible Monte Carlo trigger behavior:
- `downscale_0.25`: trigger rate `1.0`
- `occlusion`: trigger rate `1.0`
- `mixed`: trigger rate `0.6925`
- `clean`: trigger rate `0.59`
- `dark_heavy`: trigger rate `0.131`
- `blur_heavy`: trigger rate `0.0`
- `fog`: trigger rate `0.0`
- Action-guard smoke:
- `outputs/communication_selector/action_guard_smoke_b2_precision010/`
- Full DroneVehicle backend output:
- `outputs/backend_review/20260509_dronevehicle_rgb_raw_all_vehicle_pred_best_full_b2recall_b3tuned/`
- Full DroneVehicle predictor output:
- `outputs/communication_selector/exp_20260509_002_dronevehicle_budgeted_feature_gate_full/`
- First multi-front assignment output:
- `outputs/communication_selector/exp_20260514_001_multi_front_assignment_greedy_failure/`
- Min-cost-flow assignment output:
- `outputs/communication_selector/exp_20260514_003_multi_front_assignment_min_cost_flow/`
- Key optimizer files:
- `optimizer_small_alignment.csv`
- `optimizer_medium_scaling.csv`
- `optimizer_gap_by_constraint.csv`
- Experiment card:
- `summary_md/experiments/2026-5-14/exp_20260514_003_multi_front_assignment_min_cost_flow.md`
- Rolling-horizon scheduling output:
- `outputs/communication_selector/exp_20260514_004_multi_front_rolling_horizon_scheduling_step10/`
- Key rolling files:
- `rolling_algorithm_summary.csv`
- `rolling_queue_summary.csv`
- `rolling_comparison_summary.csv`
- `rolling_load_summary.csv`
- Experiment card:
- `summary_md/experiments/2026-5-14/exp_20260514_004_multi_front_rolling_horizon_scheduling.md`
- Finite-lookahead rolling output:
- `outputs/communication_selector/exp_20260517_001_finite_lookahead_rolling_scheduler_narrow/`
- Key files:
- `rolling_algorithm_summary.csv`
- `rolling_queue_summary.csv`
- `rolling_comparison_summary.csv`
- `rolling_load_summary.csv`
- Experiment card:
- `summary_md/experiments/2026-5-17/exp_20260517_001_finite_lookahead_rolling_scheduler.md`
- M3OT YOLO ReID-head output:
- `outputs/m3ot_reid/exp_20260519_001_m3ot_yolo_reid_head_l15_train300_test300_cuda/`
- Key files:
- `reid_variant_summary.csv`
- `reid_training_history.csv`
- `reid_rank_detail.csv`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_001_m3ot_yolo_reid_head.md`
- M3OT ReID stability/proposal output:
- `outputs/m3ot_reid/exp_20260519_002_m3ot_reid_stability_and_proposal_probe/`
- Key files:
- `stability_seed11_train300_test300/reid_variant_summary.csv`
- `proposal_probe_301_600/proposal_reid_summary.csv`
- `proposal_probe_301_600/proposal_detection_match_summary.csv`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_002_m3ot_reid_stability_and_proposal_probe.md`
- M3OT ReID-gated fusion output:
- `outputs/m3ot_reid/exp_20260519_003_m3ot_reid_gated_fusion_301_600_cuda/`
- Key files:
- `reid_gated_fusion_summary.csv`
- `reid_gated_fusion_detail.csv`
- M3OT proposal ReID hard-negative output:
- `outputs/m3ot_reid/exp_20260519_004_m3ot_proposal_reid_hard_negative_cuda/`
- Key files:
- `proposal_reid_variant_summary.csv`
- `proposal_reid_training_history.csv`
- `proposal_reid_training_sample_summary.csv`
- `trained_head_checkpoints/proposal_matched_gem_proj_head.pt`
- `trained_head_checkpoints/proposal_bgneg_gem_proj_head.pt`
- M3OT temporal/quality gate output:
- `outputs/m3ot_reid/exp_20260519_005_m3ot_temporal_quality_gate_301_600_cuda/`
- Key files:
- `reid_gated_fusion_summary.csv`
- `reid_gated_fusion_detail.csv`
- `reid_support_pairs.csv`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_005_m3ot_temporal_quality_gate.md`
- M3OT soft tracklet support gate output:
- `outputs/m3ot_reid/exp_20260519_006_m3ot_soft_tracklet_support_gate_301_600_cuda/`
- Key files:
- `reid_gated_fusion_summary.csv`
- `reid_gated_fusion_detail.csv`
- `reid_support_pairs.csv`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_006_m3ot_soft_tracklet_support_gate.md`
- M3OT GT-track upper-bound output:
- `outputs/m3ot_reid/exp_20260521_001_gt_track_age_upper_bound/`
- Key files:
- `gt_track_feature_auc.csv`
- `gt_track_logistic_metrics.csv`
- `gt_track_threshold_selection.csv`
- `gt_match_audit.csv`
- `run_metadata.json`
- Experiment card:
- `summary_md/experiments/2026-5-21/exp_20260521_001_gt_track_age_upper_bound.md`
- M3OT view-relevance audit output:
- `outputs/m3ot_reid/exp_20260524_001_m3ot_view_relevance_audit/`
- Key files:
- `frame_relevance_summary.csv`
- `target_relevance_summary.csv`
- `proposal_support_relevance.csv`
- `view_relevance_by_block.csv`
- `support_noise_summary.csv`
- Experiment card:
- `summary_md/experiments/2026-5-24/exp_20260524_001_m3ot_view_relevance_audit.md`
- M3OT view-relevance predictor probe output:
- `outputs/m3ot_reid/exp_20260524_002_view_relevance_predictor_probe/`
- Key files:
- `predictor_target_auc.csv`
- `predictor_logistic_metrics.csv`
- `predictor_scores.csv`
- `oracle_ablation_summary.csv`
- `oracle_ablation_logistic_metrics.csv`
- `sample_split_summary.csv`
- Experiment card:
- `summary_md/experiments/2026-5-24/exp_20260524_002_view_relevance_predictor_probe.md`
- M3OT temporal proposal-quality gate output:
- `outputs/m3ot_reid/exp_20260524_006_temporal_proposal_quality_gate/`
- Key files:
- `proposal_quality_model_metrics.csv`
- `proposal_quality_filter_summary.csv`
- `proposal_quality_feature_weights.csv`
- `proposal_quality_samples.csv`
- Experiment card:
- `summary_md/experiments/2026-5-24/exp_20260524_006_temporal_proposal_quality_gate.md`
- M3OT local proposal-validity gate output:
- `outputs/m3ot_reid/exp_20260525_001_local_proposal_validity_gate/`
- Key files:
- `local_validity_gate_summary.csv`
- `local_validity_model_metrics.csv`
- `local_validity_scores.csv`
- `local_validity_threshold_audit.csv`
- `selected_gate_summary.csv`
- Experiment card:
- `summary_md/experiments/2026-5-24/exp_20260525_001_local_proposal_validity_gate.md`
- M3OT strict local-validity gate output:
- `outputs/m3ot_reid/exp_20260525_002_strict_local_validity_gate/`
- Key files:
- `strict_local_gate_summary.csv`
- `leakage_comparison_summary.csv`
- `strict_local_model_metrics.csv`
- `strict_local_candidate_features.csv`
- `strict_local_feature_timing.csv`
- Experiment card:
- `summary_md/experiments/2026-5-24/exp_20260525_002_strict_local_validity_gate.md`
- M3OT learned promotion calibrator output:
- `outputs/m3ot_reid/exp_20260519_007_m3ot_learned_promotion_calibrator_301_600_cuda/`
- Calibrator training output:
- `outputs/m3ot_reid/exp_20260519_007_m3ot_promotion_calibrator_train_1_300_cuda/`
- Key files:
- `calibrator_best.json`
- `calibrator_samples.csv`
- `calibrator_training_summary.csv`
- `reid_gated_fusion_summary.csv`
- `reid_support_pairs.csv`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_007_m3ot_learned_promotion_calibrator.md`
- M3OT calibrator threshold protocol output:
- `outputs/m3ot_reid/exp_20260519_008_calibrator_train_1_200_cuda/`
- `outputs/m3ot_reid/exp_20260519_008_calibrator_val_201_300_cuda/`
- `outputs/m3ot_reid/exp_20260519_008_calibrator_test_301_600_cuda/`
- Key files:
- `selected_calibrator_threshold.json`
- `reid_gated_fusion_summary.csv`
- `reid_support_pairs.csv`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_008_m3ot_calibrator_stability_threshold_protocol.md`
- M3OT conservative threshold selection output:
- `outputs/m3ot_reid/exp_20260519_009_conservative_threshold_test_301_600_cuda/`
- Selection outputs:
- `outputs/m3ot_reid/exp_20260519_009_threshold_precision_floor086/`
- `outputs/m3ot_reid/exp_20260519_009_threshold_promoted_budget020/`
- `outputs/m3ot_reid/exp_20260519_009_threshold_match_q_precision/`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_009_m3ot_conservative_threshold_selection.md`
- `reid_support_pairs.csv`
- Experiment card:
- `summary_md/experiments/2026-5-19/exp_20260519_003_m3ot_reid_gated_fusion.md`
- Key files:
- `assignment_summary.csv`
- `assignment_selection_detail.csv`
- `monte_carlo_algorithm_summary.csv`
- Experiment card:
- `summary_md/experiments/2026-5-14/exp_20260514_001_multi_front_assignment_greedy_failure.md`
- First multi-front stress sweep output:
- `outputs/communication_selector/exp_20260514_002_multi_front_assignment_stress_sweep/`
- Key files:
- `stress_sweep_comparison.csv`
- `stress_sweep_front_back_summary.csv`
- `stress_sweep_load_ratio_summary.csv`
- `stress_sweep_load_ratio_plot.svg`
- Experiment card:
- `summary_md/experiments/2026-5-14/exp_20260514_002_multi_front_assignment_stress_sweep.md`
- Full DroneVehicle backend metrics:
- `B0`: F1 `0.716549`, recall `0.613080`, small recall `0.624816`,
  latency `43.597331 ms`, payload `1425.698434 bytes`.
- `B2_RECALL`: F1 `0.716934`, recall `0.670510`, small recall `0.683944`,
  latency `51.680981 ms`, payload `5518.807352 bytes`.
- `B3_TUNED`: F1 `0.722269`, recall `0.632669`, small recall `0.644431`,
  latency `51.920540 ms`, payload `5518.807352 bytes`.
- Full DroneVehicle best predictor row:
- fraction `0.40`
- budget `0.60`
- policy `ridge_V_budgeted`
- utility `0.035154`
- oracle capture `0.610380`
- trigger rate `0.598184`
- false trigger rate `0.319410`
- Always-B2 reference on the same full split:
- utility `0.023132`
- oracle capture `0.401163`
- trigger rate `1.000000`
- false trigger rate `0.652667`
- Experiment index:
- `summary_md/experiments/INDEX.md`
- Long historical status:
- `summary_md/current_status.md`
- Do not delete or overwrite historical outputs unless explicitly requested.

## Rejected Or Demoted Routes

- Original/default `B3` thresholds:
- demoted because recall gain came with excessive false positives.
- Use tuned `B3_TUNED` for balanced claims.
- ROI fallback pilot and triggered subsets:
- negative or demoted; useful for changed-subset analysis only.
- See `summary_md/current_status.md` and related ROI experiment cards if
  restored from the previous project.
- Scenario lookup as final selector:
- demoted because image-level oracle shows large headroom.
- Detection-only ridge as replacement for degradation state:
- not sufficient in the VisDrone pilot.
- Hand-crafted visual features alone:
- useful but not a complete no-scenario solution.
- Direct action classifier without guard:
- demoted because it over-triggered in held-out blur-like regimes.
- Learned state as primary predictor:
- demoted; more useful as a guard or auxiliary feature.
- Strong synthetic fog collaboration:
- rejected as a reliable opportunity under current detector/domain setup.
- Always-on `B2_RECALL`:
- rejected because false-trigger and precision risks are too high.
- Hard top-k as deployable streaming policy:
- not accepted; it is a batch-budget probe unless adapted.
- Claiming `H/HC` or YOLO latent features are useless:
- rejected as an overclaim.
- Current evidence only says high-dimensional latent plus small-data ridge
  overfits or underperforms.
- Claiming current greedy front/back selection is realistic:
- rejected.
- Independent greedy is a baseline and likely fails under multi-front resource
  contention.

## Next Commands

- Assignment direction:
- add finite-lookahead scheduling over time-varying arrivals and back queues.
- Current reusable assignment entry point:
- `scripts/run_multi_front_assignment_scenario.py`
- Current reusable assignment stress-sweep entry point:
- `scripts/run_multi_front_assignment_stress_sweep.py`
- Current assignment module:
- `src/swarm_selection/communication_assignment.py`
- Current scenario:
- `configs/fleet_scenarios/semantic_comm_multi_front_contention.json`
- Current scalable optimizer:
- `min_cost_flow_assignment`
- Current rolling scheduler:
- `scripts/run_multi_front_rolling_horizon_scenario.py`
- Current rolling module:
- `src/swarm_selection/rolling_assignment.py`
- Keep `independent_greedy` as a baseline only; compare practical policies
  against `global_matching` while the scenario is still small enough.
- For larger static scenarios, use `min_cost_flow`.
- Add ILP only if future constraints require exact cumulative payload,
  cross-link conflicts, or multi-step coupling.
- For rolling scenarios, use `rolling_min_cost_flow` as the exact per-step
  baseline and `reset_min_cost_flow` only as an optimism reference.
- Suggested next assignment experiment:
- add a load/residual guard for `rolling_lookahead_min_cost_flow`, then inspect
  one selected detailed run without skipped step/request detail.
- Next scheduling robustness step:
- add aging/priority to avoid starving old low-value requests.
- Predictor direction:
- add compact latent baselines before judging YOLO latent features.
- Suggested predictor baselines:
- PCA or random projection over latent cache.
- layer-wise pooled latent statistics.
- gradient boosting or shallow MLP with validation-selected regularization.
- utility prediction for `B2_RECALL` and `B3_TUNED`, not just degradation
  classification.
- Documentation direction:
- keep this file short.
- Put full details in experiment cards.
- Put one-line summaries in `summary_md/experiments/INDEX.md`.
- Only read `outputs/` when a specific output directory is named.
