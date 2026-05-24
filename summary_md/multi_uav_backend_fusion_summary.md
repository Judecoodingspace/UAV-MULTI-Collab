# Multi-UAV Backend Semantic Fusion Summary

## 当前研究重心

项目主线已经从比较 `split YOLO / full_local / full_offload` 谁更省时延或能耗，转为：

> 在多机协同感知场景中，前侧 UAV 只传最终 `bbox`，还是传更丰富的 `proposal_all` 元数据，后侧 UAV / backend 再做语义融合，是否能在各种环境退化下提升检测性能。

旧的 phase-1 / phase-2 结果仍然有价值，但角色变了：

- phase-1 给出 split payload、codec、prefix/suffix 的成本画像。
- phase-2 给出 `A0/A1/A2/A3/A4` 的真实系统时延、payload、能耗基线。
- 新实验把这些结果作为 cost baseline，而不是继续把“split 是否最快”作为核心论文问题。

## 新实验要回答的问题

核心问题：

1. `bbox_only` 在退化环境下漏检时，`proposal_all/proposal_rich` 是否能保留更多可融合信息。
2. 多 UAV 视角下，后端语义融合能否利用多源支持恢复低置信度目标。
3. 这种质量提升需要多少额外 payload、latency 和后端 review 开销。
4. 在 blur、dark、downscale、fog、occlusion、mixed 等退化下，哪些场景最适合传 proposal。

## 当前策略定义

主线策略在 `scripts/run_backend_review_experiment.py` 中实现：

| 策略 | 含义 | 研究解释 |
| --- | --- | --- |
| `B0 bbox_only_post_nms` | 单 UAV 正常置信度最终检测框 | 最低 payload baseline |
| `B1 proposal_rich_low_conf` | 单 UAV 低阈值 proposal 元数据 | `proposal_all` / rich metadata baseline |
| `B2 proposal_rich_backend_review` | 多个虚拟 UAV proposal 统一送后端 review | 后端直接语义融合 |
| `B3 proposal_rich_backend_augment` | 保留基础 bbox，只追加多源支持的新目标 | 更保守的融合策略 |
| `S0 split_*_original_head` | split feature + 原 YOLO head | 高 payload split reference |
| `S1 split_*_backend_fusion` | split 候选做后端融合 | 对比 feature-rich 信息收益 |
| `S2 split_*_backend_augment` | split 候选用于 augment | split 版保守融合 |

当前建议主线优先跑 `B0/B1/B2/B3`。`S0/S1/S2` 可以作为补充，不应喧宾夺主。

## 多机环境如何模拟

当前第一阶段不是使用真实同步多 UAV 数据，而是用同一张图生成确定性的伪多视角：

- `uav_identity`：原始视角。
- `uav_center_crop_090`：中心裁剪后 resize。
- `uav_shifted_crop_090`：平移裁剪后 resize。

每个视角会把检测框映射回同一个 base image 坐标系，再进入后端融合。这个设置的目标不是替代真实多机数据，而是快速验证：

- 多视角下 proposal 是否互补。
- 某个视角退化时，其他视角是否能补上。
- 多源支持能否把低置信度候选提升到可用检测。

## 环境退化设置

退化模块在 `src/detection/degradation.py`：

- `clean`
- `blur_light`
- `blur_heavy`
- `dark_light`
- `dark_heavy`
- `downscale_0.5`
- `downscale_0.25`
- `fog`
- `occlusion`
- `mixed`

`mixed` 会给不同虚拟 UAV 分配不同退化，用来模拟多机异质观测条件：

- `uav_identity -> blur_light`
- `uav_center_crop_090 -> dark_light`
- `uav_shifted_crop_090 -> occlusion`

## 后端融合机制

后端逻辑在 `src/detection/backend_review.py`：

- 先把不同 UAV 的候选框统一映射到 base image 坐标。
- 按类别、IoU、中心距离聚类。
- 对同一 cluster 内的多源候选进行 score fusion。
- `B2` 直接输出 review 后的融合结果。
- `B3` 保留 base bbox，只追加多源支持、且不与 base 高重叠的新目标。

这使实验可以区分两类问题：

- proposal 是否带来了更多候选信息。
- backend fusion 是否能把这些候选变成更好的最终检测。

## 推荐实验矩阵

第一轮建议只跑 metadata 主线：

```bash
python scripts/run_backend_review_experiment.py \
  --image-dir "data/task_3_dataset_2026_04_14_13_03_27_ultralytics yolo detection 1.0/images/train" \
  --weights weights/best.pt \
  --output-dir outputs/backend_review/mixed \
  --device cuda:0 \
  --degradation-scenario mixed \
  --gt-yolo-dir "data/task_3_dataset_2026_04_14_13_03_27_ultralytics yolo detection 1.0" \
  --gt-split train \
  --gt-category-id 0 \
  --pred-class-id 3 \
  --target-class-id 3 \
  --max-images 100 \
  --runs 1 \
  --skip-split
```

注意：当前后端融合实验应使用 fine-tuned `weights/best.pt`，不要沿用 COCO `yolov8n.pt`。当前 workspace 中的 `weights/best.pt` 使用 VisDrone 类别表，`car` 的预测类别是 `3`；task_3 标签里 `car` 是 GT 类别 `0`，因此 smoke 命令使用 `--gt-category-id 0 --pred-class-id 3 --target-class-id 3`。

建议按以下退化场景成组运行：

- `clean`
- `blur_heavy`
- `dark_heavy`
- `downscale_0.25`
- `fog`
- `occlusion`
- `mixed`

第二轮再去掉 `--skip-split`，补 `S0/S1/S2`，把 split feature 当作高 payload reference。

## 输出与指标

`run_backend_review_experiment.py` 会生成：

- `candidate_detail.csv`：每个虚拟 UAV 的候选输出、payload 和耗时。
- `backend_review_detail.csv`：`B0/B1/B2/B3/S*` 的最终输出。
- `scale_aware_gt.csv`：overall、small、medium、large 的 GT 指标。
- `cost_quality_summary.csv`：每个策略的平均 latency、payload、检测数量和质量。
- `task_winner_map.csv`：按偏好选择 winner。

论文或汇报中优先看：

- overall F1 / recall
- small-object recall / AP50
- transmitted bytes
- e2e latency
- backend review latency
- `B3` 相对 `B0` 增加了多少新目标，以及这些新目标是否带来 recall 提升

## 当前叙事口径

推荐写法：

> 我们不再把 split YOLO 是否比 full-local 或 full-offload 更快作为主线，而是把它们作为系统成本基线。新的核心问题是，在多 UAV 退化感知场景中，传输最终 bbox 还是传输 proposal-rich metadata，会如何影响后端语义融合后的检测质量与通信成本。

更具体的 hypothesis：

> 在单视角退化导致最终 bbox 漏检时，低阈值 proposal 会保留更多弱目标证据；后端通过多源几何一致性和置信度融合，可以在有限 payload 增量下提升 degraded scenes 的 recall，尤其是 small-object recall。

## 与 swarm selection 的关系

`summary_md/swarm_selection_skeleton.md` 仍然描述多 UAV 几何、A2A/A2G 链路、负载和动作选择。它现在应该被看作上层 scenario selector：

- backend fusion 实验回答“传什么表示、后端怎么融合”。
- swarm selection 回答“由哪架 UAV 发、传给哪架 UAV / backend、走什么链路”。

下一步可以把 `B0/B1/B2/B3` 的 cost-quality 表接入 swarm selection 的 performance bank，让 selector 不只选择 `A0/A2/A3`，也能选择 `bbox_only` 或 `proposal_all + backend_fusion`。
