# exp_20260507_003_dronevehicle_rgb_b2recall_b3tuned_n100

## Purpose

Re-run DroneVehicle RGB `n=100` with the latest documented semantic-fusion
actions:

```text
B2_RECALL  recall-first proposal-rich backend review
B3_TUNED   balanced proposal-rich backend augment
```

This corrects the earlier `exp_20260507_002` run, which used the original
backend `B2/B3` action names and default backend thresholds.

## Setup

- Script: `scripts/run_backend_review_experiment.py`
- Device: Jetson Orin NX
- Runtime device: `cuda:0`
- Weights: `weights/best.pt`
- Dataset: `data/dronevehicle_yolo/`
- Split: `val`
- Raw source: `data/DroneVehicle_raw/val/val/valimg` and `vallabel`
- Scenario argument: `clean`
- Scenario meaning here: raw DroneVehicle RGB, no added synthetic degradation
- Max images: `100`
- Runs: `1`
- GT class: `0=vehicle`
- Pred / target classes: `3 4 5 8` merged as vehicle
- Split-feature actions: skipped with `--skip-split`

## Documented Action Definitions

From `exp_20260428_003` and `exp_20260428_004`, the balanced `B3_TUNED`
backend setting is:

```text
cluster_iou_thres=0.30
center_dist_diag_factor=0.30
review_multi_source_score_thres=0.80
augment_conflict_iou_thres=0.40
review_min_support_sources=2
support_bonus_per_extra_source=0.05
```

From `exp_20260429_005`, `B2_RECALL` is a selector-facing recall-first action:

```text
source action = B2 proposal_rich_backend_review
predicted quality = 0.5 * delta_recall + 0.5 * delta_small_recall
precision_penalty_weight = 0.5
```

Important caveat:

- `B2_RECALL` does not introduce a separate B2-specific backend threshold
  tuning. It uses the B2 rows from the tuned backend run and is interpreted with
  recall-first utility.
- In this experiment the output row is explicitly named `B2_RECALL`, and the
  backend parameters match the tuned formal matrix.

## Command

```bash
env YOLO_CONFIG_DIR=/tmp python scripts/run_backend_review_experiment.py \
  --image-dir data/dronevehicle_yolo/images/val \
  --weights weights/best.pt \
  --output-dir outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n100_b2recall_b3tuned \
  --device cuda:0 \
  --degradation-scenario clean \
  --gt-yolo-dir data/dronevehicle_yolo \
  --gt-split val \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-ids 3 4 5 8 \
  --max-images 100 \
  --runs 1 \
  --skip-split \
  --cluster-iou-thres 0.30 \
  --center-dist-diag-factor 0.30 \
  --review-multi-source-score-thres 0.80 \
  --review-min-support-sources 2 \
  --support-bonus-per-extra-source 0.05 \
  --augment-conflict-iou-thres 0.40 \
  --use-b2-recall-action-id \
  --use-b3-tuned-action-id
```

## Output

```text
outputs/backend_review/20260507_dronevehicle_rgb_raw_all_vehicle_pred_best_n100_b2recall_b3tuned/
```

Generated files:

```text
candidate_detail.csv
backend_review_detail.csv
scale_aware_gt.csv
cost_quality_summary.csv
task_winner_map.csv
```

Run summary:

- candidate rows: `600`
- backend review rows: `400`
- scale eval rows: `4`
- skipped missing GT: `0`

## Key Metrics

| Action | F1 | Precision | Recall | Small Recall | Small AP50 | Latency ms | Payload Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 0.736879 | 43.713828 | 1088.270000 |
| B1 | 0.802721 | 0.871921 | 0.743697 | 0.750540 | 0.775586 | 43.406054 | 1296.290000 |
| B2_RECALL | 0.782123 | 0.757129 | 0.808824 | 0.815335 | 0.784207 | 48.986321 | 4156.990000 |
| B3_TUNED | 0.797342 | 0.843091 | 0.756303 | 0.761339 | 0.729340 | 49.131879 | 4156.990000 |

Count metrics:

| Action | GT | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: |
| B0 | 952 | 708 | 104 | 244 |
| B1 | 952 | 708 | 104 | 244 |
| B2_RECALL | 952 | 770 | 247 | 182 |
| B3_TUNED | 952 | 720 | 134 | 232 |

Task winner map:

| Preference | Winner |
| --- | --- |
| latency-first | B1 |
| small-object-first | B0 |
| balanced-detection | B0 |

## Comparison With Original `B2/B3` Run

Original run:

```text
outputs/backend_review/20260507_dronevehicle_rgb_clean_all_vehicle_pred_best_n100/
```

| Action | F1 | Recall | Small Recall | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 original | 0.711809 | 0.690126 | 0.696544 | 237 | 295 |
| B2_RECALL tuned-row | 0.782123 | 0.808824 | 0.815335 | 247 | 182 |
| B3 original | 0.781011 | 0.803571 | 0.809935 | 242 | 187 |
| B3_TUNED | 0.797342 | 0.756303 | 0.761339 | 134 | 232 |

## Interpretation

The corrected run resolves the inconsistency noted after `exp_20260507_002`.

Confirmed:

- `B2_RECALL` is now the most recall-oriented row, as expected:
  - recall `0.808824`
  - small recall `0.815335`
  - false negatives `182`
- `B3_TUNED` behaves like the balanced version from the VisDrone sweep:
  - it reduces FP from original B3's `242` to `134`
  - it keeps recall slightly above B0: `0.756303` vs `0.743697`
  - F1 is close to B0 but still slightly lower: `0.797342` vs `0.802721`
- The earlier statement that "B2 is too aggressive but has lower recall than
  B3" was about original/default `B2/B3`, not the documented
  `B2_RECALL/B3_TUNED` operating points.

Current conclusion:

> On raw DroneVehicle RGB with no added synthetic degradation, `B2_RECALL` is
> the recall-first semantic fusion action, while `B3_TUNED` is the lower-FP
> balanced augmentation action. The base detector remains the F1 winner on this
> `n=100` raw subset, but the semantic actions define useful operating points
> for different task preferences.

## Failed Attempts / Caveats

- The script's scenario argument is still `clean` because that is the internal
  code name for "do not add synthetic degradation." In paper-facing text this
  should be called raw/no-added-degradation DroneVehicle RGB, not clean weather.
- DroneVehicle itself may contain day/night/dark conditions; this run does not
  separate them.
- The `B2_RECALL` precision penalty is part of selector utility, not the
  detection metric table. The table reports raw detection quality.
- This uses the first sorted `100` validation images, so a full split or fixed
  randomized subset is still needed for final claims.

## Code / Test Changes

Extended `scripts/run_backend_review_experiment.py` with:

```text
--b2-action-id
--b2-action-name
--use-b2-recall-action-id
```

Validation:

```bash
python -m py_compile \
  scripts/run_backend_review_experiment.py \
  scripts/eval_phase2_scale_aware_gt.py \
  scripts/convert_dronevehicle_to_yolo.py

env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/test_backend_review.py \
  tests/test_dronevehicle_converter.py \
  tests/test_scale_aware_eval.py
```

Result:

```text
12 passed
```

## Decision

For DroneVehicle semantic-fusion reporting, use these names and settings:

```text
B2_RECALL = proposal_rich_backend_review_recall_first
B3_TUNED = proposal_rich_backend_augment_tuned
```

Use raw detection metrics to compare quality, and use recall-first / balanced
utility only when discussing selector decisions.

## Next Actions

- [x] Re-run DroneVehicle RGB `n=100` with documented `B2_RECALL/B3_TUNED`.
- [ ] Correct older notes that casually call raw DroneVehicle "clean" without
  explaining that it means no added synthetic degradation.
- [ ] Run confidence-threshold sweep for `B2_RECALL` and `B3_TUNED`.
- [ ] Run lighting-subset or randomized full-split validation before final
  external-data claims.
- • 是的，需要验证当前 predictor 在 DroneVehicle 上是否还能起作用。而且这应该成为引入
  DroneVehicle 后的核心主线之一。

  但验证目标要重新表述一下：
  不是简单问“它能不能识别退化”，而是问：

  在真实外部 UAV 数据上，predictor 能不能判断什么时候语义融合值得触发？

  因为我们的 predictor 最终不是图像质量分类器，而是 action/gain predictor。

  目前主线可以这样整理

  第一层：检测器外部泛化
  回答：

  weights/best.pt 在 DroneVehicle 上还能不能检测 vehicle？

  我们已经开始做了：

  - DroneVehicle RGB 已转 YOLO
  - all-vehicle mapping 已校正
  - raw/no-added-degradation n=100 已跑
  - 结论：B0 在 raw subset 上不算崩，F1 0.8027，recall 0.7437

  这一层是基础。如果 detector 完全失效，predictor 和融合策略都很难解释。

  第二层：语义融合动作本身是否有收益
  回答：

  B2_RECALL / B3_TUNED 在 DroneVehicle 上相对 B0 是否仍有意义？

  当前结果是：

  | Action | F1 | Precision | Recall | Small Recall |
  | --- | ---: | ---: | ---: | ---: |
  | B0 | 0.8027 | 0.8719 | 0.7437 | 0.7505 |
  | B2_RECALL | 0.7821 | 0.7571 | 0.8088 | 0.8153 |
  | B3_TUNED | 0.7973 | 0.8431 | 0.7563 | 0.7613 |

  说明：

  - B2_RECALL 确实更 recall-first
  - B3_TUNED 更保守
  - 但 raw subset 上 B0 仍是 F1 最好
  - 所以不是所有 DroneVehicle 图都值得触发融合

  这正好引出第三层。

  第三层：predictor 是否能在真实外部数据上选择触发
  这就是你说的主线：

  之前基于图像退化特征 / YOLO 中间特征 / 可学习方法的 hybrid predictor，
  在 DroneVehicle 上还能不能判断哪些图像应该触发 B2_RECALL 或 B3_TUNED？

  这个问题非常重要，因为 DroneVehicle 比 VisDrone 更真实、更难、更有域差异。它可以验证
  predictor 是否只是学会了我们合成 blur/fog 的规律，还是学到了一些更通用的图像状态和检测
  收益关系。

  但这里要注意一个关键点

  当前 predictor 不应该只被评价为：

  能不能判断图片退化

  而应该评价为：

  能不能预测 semantic fusion gain

  例如一张图可能很暗，但 B0 已经检测得很好，那么不需要触发。
  另一张图看起来不算严重退化，但小车很多、B0 漏检，B2_RECALL 能补回来，那 predictor 应该
  触发。

  所以 DroneVehicle 上 predictor 的正确验证指标应该是：

  - oracle trigger rate：真实有收益的图片比例
  - predictor trigger rate：predictor 触发比例
  - oracle capture：捕获了多少真实可获收益
  - false trigger rate：触发但实际没收益的比例
  - mean utility：触发策略相对 always-none / always-B2 / always-B3 是否更好
  - per-action confusion：是否把 B2_RECALL / B3_TUNED / none 分对

  建议现在的实验主线

  1. 先扩展 DroneVehicle backend 数据
     不只是 n=100 raw，而是生成 predictor 所需的 per-image action outcome：

  B0
  B1
  B2_RECALL
  B3_TUNED

  最好先跑：

  raw/no-added-degradation n=300 或 full val

  2. 构造 DroneVehicle image-level gain table
     类似之前 VisDrone predictor 的输入，把每张图的：

  B0 quality
  B2_RECALL gain
  B3_TUNED gain
  visual features
  YOLO latent features
  image degradation proxies

  整理出来。

     直接测 DroneVehicle。

  这一步回答：

  旧 predictor 能否迁移到真实 DroneVehicle？

  4. 再做 lightweight calibration
     如果 zero-shot 很差，再允许用 DroneVehicle 一小部分数据做校准：

  train/calibration split
  test split

  看是否少量真实数据就能修正 predictor。

  5. 最后再考虑 fine-tune detector

  验证当前 hybrid image-level action predictor 是否能 zero-shot 迁移到 DroneVehicle raw
  RGB。

  先跑：

  DroneVehicle raw RGB n=300
  B0 / B1 / B2_RECALL / B3_TUNED
  all-vehicle mapping
  cuda:0

  然后用现有 scripts/run_image_level_gain_prediction.py 对这个 backend root 做 predictor
  evaluation。

  预期结果有三种：
  | predictor 有正 utility | 之前的图像/latent 特征有真实外部泛化能力 |
  | predictor 接近 always-none | 它太保守，可能只适合合成退化 |
  | predictor false trigger 很高 | 它把真实域差异误判成值得融合，需要 DroneVehicle 校准
  |

  所以结论是：
  需要验证，而且这是 DroneVehicle 引入后比“继续人为加退化”更重要的一步。
• 我会把这一步落成一个新的实验：先生成 DroneVehicle raw/no-added-degradation n=300 的
  backend outcome 表，动作使用 B2_RECALL/B3_TUNED；然后用现有 image-level predictor 脚本
  做 zero-shot/transfer 评估。先确认 predictor 脚本对 backend root 和动作命名的要求。

• Updated Plan
  └ □ 确认 image-level predictor 脚本输入和动作命名要求
    □ 运行 DroneVehicle raw RGB n300 backend outcome
    □ 运行 DroneVehicle predictor transfer 评估
    □ 读取关键指标并解释结果
    □ 记录实验卡和 current_status
