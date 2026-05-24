# 实验概念词典

> 整理自 2026-05-09 对话，配套 `exp_20260508_003` → `exp_20260509_001/002` 实验计划。

---

## 一、基础概念

### B0 / B1 / B2 / B3（四种后端融合策略）

| 策略 | 名称 | 含义 |
|---|---|---|
| B0 | `bbox_only_post_nms` | 前端只发送最终 NMS 后的检测框，最小通信量，后端不做融合 |
| B1 | `proposal_rich_low_conf` | 前端发送所有低置信度 proposal，包含更多原始检测信息 |
| B2 | `proposal_rich_backend_review` | 后端对多源 proposal 语义复核，召回率优先 |
| B3 | `proposal_rich_backend_augment` | 后端保留 B0 结果 + 多源 proposal 增强追加新目标，平衡精确率和召回率 |

### B2_RECALL vs B3_TUNED

- **B2_RECALL**：B2 经阈值调优后以召回率为第一优先级，牺牲精确率换取不遗漏目标
- **B3_TUNED**：B3 经阈值调优后平衡召回与精确率，折中方案

### Action Guard / Action-specific Guard（动作门控）

`action_guard` 是通信选择器里的**安全门槛**，不是检测器，也不是新的融合算法。它的作用是：当系统在 `none / B2_RECALL / B3_TUNED` 等动作之间选择时，对某些高风险动作单独设置准入条件。

生活化理解：它像不同车辆的上路条件。普通车只要满足基本检查就能上路，但大货车因为风险更高，需要更严格的刹车、载重和限速检查。对应到本项目里，`B2_RECALL` 更激进、召回更高但可能带来更多误检，所以它需要更严格的 precision guard；`B3_TUNED` 更保守，可以作为 fallback 保留下来。

典型例子：

```text
B2_RECALL 只有在 delta_precision >= -0.10 时才允许被选择
B3_TUNED 不受这个 B2 专属 precision guard 限制
```

如果某个场景下 `B2_RECALL` 的预测收益很高，但 precision 下降过大，选择器会 veto 掉它，并继续比较 `B3_TUNED` 和 `none`。因此 action-specific guard 解决的是：

```text
高召回动作不能无条件触发；
但也不能因为 B2 太危险，就把更稳的 B3 一起禁掉。
```

精确定义上，一个动作 `a` 只有同时满足自身门控条件才是可选动作：

```text
allowed(a) =
  delta_precision(a) >= min_delta_precision(a)
  and delta_recall(a) >= min_delta_recall(a)
  and predicted_quality(a) >= min_predicted_delta_quality(a)
  and utility(a) >= min_utility(a)
```

其中每一项都可以按动作单独设置。例如 `B2_RECALL` 可以设置严格的 precision 下限，而 `B3_TUNED` 可以设置较宽松的下限或不设置。

### Cross-source Association（跨源目标关联）

`association` 指的是判断两个来源里的候选框是否指向同一个真实目标。对多 UAV 协同感知来说，它回答的问题是：

```text
1/rgb 里的这个车框
和
2/rgb 里的那个车框
是不是同一辆车？
```

旧版 B2/B3 使用的是 **image-space association**：

```text
如果两个框 IoU 足够大，或中心点距离足够近，就认为是同一目标。
```

这个规则只适合图像平面基本对齐的情况。M3OT `1/rgb` 与 `2/rgb` 已经证明，真实跨 UAV 视角下同一目标在两个图像里的位置可能完全不同，所以不能直接用 raw image-space IoU / center distance。

#### Appearance-aware Association（外观感知关联）

外观感知关联用目标的视觉外观来判断是否同一目标，而不是只看框的位置。

做法是：从每个 bbox 对应的图像区域提取一个 appearance embedding，例如颜色直方图、CNN/YOLO ROI 特征、ReID 特征等，然后比较两个候选框的特征相似度。

```text
association_score =
  cosine_similarity(appearance_feature_a, appearance_feature_b)
```

生活化理解：不是看两个人站在照片的哪个位置，而是看衣服颜色、形状、纹理是否像同一个人。对车辆来说，就是看车身亮度、轮廓、热红外响应或局部特征是否相似。

优点：

```text
不要求两个 UAV 的图像坐标对齐；
适合跨视角、跨模态时辅助匹配。
```

风险：

```text
小目标外观特征很弱；
同类车辆外观相似，容易误匹配；
RGB 与 IR 的外观差异大，需要专门特征或跨模态训练。
```

在本项目里的定位：它适合作为跨 UAV B2/B3 的下一代 association 模块之一，用来过滤或确认来自另一个 UAV 的 proposal 是否真的补充了 base UAV 的漏检目标。

#### ReID / Re-identification（重识别）

ReID 是 re-identification 的缩写，中文通常叫“重识别”。它要解决的问题不是“这个框里有没有车”，而是“不同摄像头、不同时间、不同视角下看到的这辆车是不是同一辆车”。

检测和 ReID 的目标不同：

```text
目标检测：image -> bbox + class + confidence
ReID：bbox crop -> identity embedding
```

生活化理解：目标检测像门卫判断“这里有一辆车”；ReID 像停车场系统判断“这是不是刚才从另一个入口出现的同一辆车”。

ReID 模型通常会被训练成：同一个目标的 embedding 距离更近，不同目标的 embedding 距离更远。常见训练目标包括 identity classification、contrastive loss、triplet loss 等。跨 UAV 或跨相机 association 中，ReID embedding 比普通检测特征更匹配任务本身，因为它从训练目标上就要求跨视角保持身份一致。

本项目里说“YOLO 中间层不一定天然适合 ReID”，意思是 YOLO 学到的是利于检测的特征，不一定学到了利于跨视角身份匹配的特征。检测模型会关心“像不像车、车在哪里”，但 ReID 更关心“这辆车和那辆车是不是同一辆”。

#### 纯图像空间融合 vs ReID 语义门控融合

二者的最大区别是：纯图像空间融合相信“两个 UAV 的框可以直接在同一张图纸上比位置”，而 ReID 语义门控融合相信“另一个 UAV 只能提供语义支持，最终框仍然必须来自 base UAV 自己的图像平面”。

生活化理解：纯图像空间融合像把两个人从不同角度拍的照片直接叠在一起，看到两辆车位置接近就说是同一辆；ReID 语义门控融合像先看照片里车辆的外观身份证，确认另一个视角也支持这个目标后，才允许 base 视角里一个低置信框升级为输出。

纯图像空间融合的判断形式是：

```text
match(a, b) =
  IoU(box_a, box_b) >= threshold
  or center_distance(box_a, box_b) <= threshold
```

这个规则隐含假设两个来源的 bbox 已经在同一图像坐标系里，或能被一个可靠映射对齐。M3OT `1/rgb` 与 `2/rgb` 已经证明这个假设不成立：同一辆车在两个 UAV 图像里的位置可能相差很大，所以直接用 image-space IoU / center distance 会产生大量误关联。

ReID 语义门控融合的判断形式更接近：

```text
support(a_local_proposal, b_support_proposal) =
  cosine_similarity(reid_embedding_a, reid_embedding_b) >= threshold
```

其中 `b_support_proposal` 不直接变成输出框，也不被强行搬到 source A 的坐标系。它只作为“另一个 UAV 也看到了相似目标”的证据，帮助 source A 的本地低置信 proposal 通过门控：

```text
final_boxes =
  B0_base_boxes
  + local_low_conf_boxes_that_have_reid_support
```

因此当前 ReID-gated B3/B2 的融合是语义支持，不是几何定位融合。它更安全，因为输出框仍然来自 base 图像；但它也受限于 base 侧 proposal 质量。如果 base UAV 根本没有产生对应低置信 proposal，ReID 支持也无法凭空生成正确位置。

#### RGB Color Histogram（RGB 颜色直方图）

RGB color histogram 是一种简单的外观特征。它不直接记住图像里每个像素的位置，而是统计 bbox crop 里面红、绿、蓝三个通道的颜色分布。

例如把每个颜色通道分成若干个 bins：

```text
R 通道：暗红/中红/亮红 各占多少
G 通道：暗绿/中绿/亮绿 各占多少
B 通道：暗蓝/中蓝/亮蓝 各占多少
```

最后把这些统计量拼成一个向量：

```text
rgb_hist = [R_bin1, R_bin2, ..., G_bin1, ..., B_bin1, ...]
```

生活化理解：它像是在描述一辆车“整体偏白、偏黑、偏蓝，还是偏红”，但不关心车在框里的具体位置。

用于 association 时，可以比较两个 bbox crop 的 RGB histogram 是否相似：

```text
similarity = cosine_similarity(rgb_hist_a, rgb_hist_b)
```

优点是实现简单、可解释、计算便宜；缺点是容易受光照、阴影、曝光和视角变化影响。

#### HSV Histogram（HSV 颜色直方图）

HSV 是另一种颜色表示方式：

```text
H = Hue，色相，比如红、黄、蓝
S = Saturation，饱和度，颜色鲜艳还是发灰
V = Value，明度，亮还是暗
```

HSV histogram 统计的是 bbox crop 里的色相、饱和度和明度分布。相比 RGB，HSV 往往更接近人对颜色的直观感受。

生活化理解：RGB 像是在问“红绿蓝三个灯各开多亮”，HSV 像是在问“这是什么颜色、颜色有多鲜艳、整体有多亮”。

用于跨 UAV association 时，HSV 可能比 RGB 更稳一点，因为它能把“颜色类型”和“亮度变化”部分拆开。但它仍然会受强光照变化、阴影和相机色彩差异影响。

典型特征：

```text
h_hist = 色相分布
s_hist = 饱和度分布
v_hist = 明度分布
hsv_hist = concat(h_hist, s_hist, v_hist)
```

#### Texture / Edge Histogram（纹理 / 边缘直方图）

Texture / edge histogram 用来描述 bbox crop 里的纹理和边缘结构，而不是颜色。

常见做法包括：

```text
Canny edge：检测边缘像素
Sobel gradient：计算水平/垂直梯度
gradient orientation histogram：统计边缘方向分布
edge density：边缘像素占 crop 面积的比例
```

生活化理解：颜色直方图是在看“这辆车是什么颜色”，边缘/纹理直方图是在看“它的轮廓、窗户、车顶、车身线条是否相似”。

用于 association 时，它可以补充颜色特征。例如两辆车都是白色，RGB/HSV 可能很像，但车身形状、边缘密度、局部纹理可能不同。

优点：

```text
比纯颜色更关注形状和局部结构；
对灰度图或低饱和图也有用；
可以辅助 RGB/HSV 减少误匹配。
```

风险：

```text
小目标 crop 太小，边缘特征不稳定；
模糊、低分辨率、运动抖动会破坏边缘；
背景被 bbox 包进去时，纹理统计会被污染。
```

在下一步 appearance-aware association 诊断中，可以先把三类简单特征拼接：

```text
appearance_feature =
  concat(rgb_hist, hsv_hist, edge_or_texture_hist)
```

再比较正样本 pair（同 frame 同 track_id）和负样本 pair（同 frame 不同 track_id）的相似度分布。如果正样本相似度显著更高，说明单帧 appearance association 有继续接入 B2/B3 fusion 的价值。

#### Top-k Matching 与 MRR

在跨源 association 中，Top-k matching 不要求模型一次就把正确目标排到第 1 名，而是检查正确目标是否出现在相似度最高的前 `k` 个候选里。

例如对 `1/rgb` 中某个目标，在同一帧的 `2/rgb` 中有 15 个候选目标：

```text
Top-1：相似度最高的那个是不是正确 track_id
Top-3：相似度前三名里有没有正确 track_id
Top-5：相似度前五名里有没有正确 track_id
```

生活化理解：Top-1 像考试只允许填一个答案；Top-5 像先给出五个候选，再交给后续规则复核。对后端融合来说，Top-k 有意义，因为后端可以先保留几个可疑匹配，再用 guard、时序或更强特征继续筛。

MRR 是 mean reciprocal rank，中文可理解为“平均倒数排名”。如果正确目标排第 1，得分是 `1/1=1`；排第 2，得分是 `1/2=0.5`；排第 5，得分是 `1/5=0.2`。

公式：

```text
MRR = mean(1 / rank_of_correct_match)
```

MRR 越高，说明正确目标整体排得越靠前。它比 Top-1 更细，因为第 2 名和第 20 名都算 Top-1 失败，但 MRR 会区分它们。

#### CMC Rank-1 / Rank-3 / Rank-5（ReID 检索排名）

在 ReID 检索里，Rank-k 通常也叫 CMC Rank-k。它回答的问题是：对一个查询目标，正确匹配是否出现在相似度最高的前 `k` 个候选里。

在 `exp_20260519_001` 中，查询方式是：

```text
query = source A，也就是 1/rgb 中某一帧的某个目标
gallery = 同一帧 source B，也就是 2/rgb 中的所有候选目标
score = cosine_similarity(query_embedding, gallery_embedding)
正确匹配 = gallery 中 track_id 与 query track_id 相同的目标
```

例如 `1/rgb` 第 350 帧里有一个 `track_id=12` 的车辆，`2/rgb` 同一帧里有 11 个候选车辆。模型会计算这个 query 和 11 个候选的相似度，然后从高到低排序：

```text
Rank-1：排第 1 的候选是不是 track_id=12
Rank-3：前 3 个候选里有没有 track_id=12
Rank-5：前 5 个候选里有没有 track_id=12
```

因此，`Rank-1 = 0.376959` 表示在所有查询目标中，大约 `37.7%` 的目标可以一次就从同帧另一个 UAV 的候选里找对同一目标。`Rank-5 = 0.832288` 表示大约 `83.2%` 的目标，正确匹配能出现在前 5 个候选里。

生活化理解：Rank-1 像只允许系统给一个答案；Rank-5 像系统先给五个最像的候选，再交给后续几何、时序或 guard 继续筛。

#### AUC（正负样本相似度可分性）

AUC 在这里不是检测 AP，也不是 ReID mAP。它衡量的是正样本 pair 的相似度是否整体高于负样本 pair。

在本项目的 appearance association 里：

```text
正样本 pair = 同一帧、跨源、相同 track_id
负样本 pair = 同一帧、跨源、不同 track_id
score = cosine similarity
```

AUC 可以理解成：

```text
随机抽一个正样本 pair 和一个负样本 pair，
正样本相似度高于负样本相似度的概率。
```

所以 `AUC = 0.790948` 表示随机比较一对正负样本时，约 `79.1%` 的情况下，同目标 pair 的相似度高于不同目标 pair。

AUC 更关注整体正负分布是否可分；Rank-k 更关注实际检索时正确目标能否排到前面。二者都重要，但 Rank-k 更接近后续 association 使用方式。

#### ReID mAP（检索平均精度）

ReID mAP 是 retrieval mean average precision。它和目标检测 mAP 不是同一个东西。

对每个 query，把 gallery 候选按相似度从高到低排序，计算该 query 的 AP；再对所有 query 取平均：

```text
mAP = mean(AP(query_i))
```

在 `exp_20260519_001` 当前 same-frame 设置中，每个 query 通常只有一个正确跨源匹配，因此 mAP 和 MRR 数值会非常接近，甚至相同。后续如果 gallery 扩展到多帧、多源、多正样本，mAP 会比 MRR 更能反映整体排序质量。

#### YOLO ROI Pooled Feature（YOLO 区域池化特征）

YOLO ROI pooled feature 是从 YOLO 中间层特征图里，为某个 bbox 提取的一段区域特征。它不是直接看原图像素，而是看 YOLO 网络在该区域内部已经计算出的语义/纹理响应。

基本流程：

```text
原图 -> YOLO backbone/neck 中间层 feature map
bbox 坐标映射到 feature map 坐标
截取 bbox 对应的 feature map 区域
对区域做 mean/max pooling
得到一个 ROI embedding
```

生活化理解：RGB/HSV histogram 像是看车的表面颜色；YOLO ROI feature 像是看检测模型自己在这个区域里“理解到的形状、纹理和局部结构”。理论上它应该比手工颜色特征更语义化。

在跨源 association 中，可以比较两个 ROI embedding 的余弦相似度：

```text
association_score =
  cosine_similarity(yolo_roi_feature_a, yolo_roi_feature_b)
```

在 `exp_20260518_006` 中，具体实现更直接：

```text
feature = concat(channel_mean(roi), channel_max(roi))
feature = feature / ||feature||_2
score(a, b) = dot(feature_a, feature_b) / (||feature_a||_2 * ||feature_b||_2)
```

因为每个 ROI feature 已经做过 L2 归一化，所以余弦相似度基本等价于两个归一化向量的点积。分数越接近 `1`，表示两个 bbox 对应区域的 YOLO 中间层响应越相似；分数越低，表示越不像同一个目标。

评估时，对 source A 中的一个 GT 目标，拿它的 ROI feature 去和同一帧 source B 里的所有候选 GT 目标逐个算余弦相似度。`candidate_track_id == anchor_track_id` 的那一对是正样本，其余同帧不同 `track_id` 是负样本。然后按相似度从高到低排序，看真正同一目标能否排进 Top-1、Top-3 或 Top-5。

风险是：检测模型的中间层不一定天然适合 ReID。YOLO 训练目标是检测，不是跨视角身份匹配；简单 mean/max pooling 也可能丢掉精细结构。因此如果 YOLO ROI feature 不稳定，下一步通常需要专门的 ReID embedding 或时序轨迹约束。

#### Pooling（池化）

池化是把一块区域里的很多特征值压缩成少量统计值。它的作用是把大小不固定的 ROI 区域变成长度固定的向量，方便后续比较相似度。

例如一个 bbox 映射到 YOLO feature map 后，可能覆盖一个 `C x H x W` 的区域，其中 `C` 是通道数，`H/W` 是区域高度和宽度。mean pooling 和 max pooling 分别做：

```text
mean_pool[c] = average(roi[c, :, :])
max_pool[c] = max(roi[c, :, :])
feature = concat(mean_pool, max_pool)
```

生活化理解：如果 ROI 是一张小表格，池化不是逐格记住所有数字，而是每一列只记一个“平均表现”和一个“最强响应”。这样信息更短、更容易传输和比较，但也会丢掉具体空间结构。

池化的代价是：它会弱化目标内部的精细位置关系。例如车头、车窗、车尾在 crop 里的相对位置可能有身份信息，但简单 mean/max pooling 只保留每个通道整体强不强，不保留这些局部结构。因此它适合做快速诊断，不等价于一个专门训练过的 ReID 表征。

#### L2 Normalization（L2 归一化）

L2 归一化不是特征提取模型。它只是把一个已经提取好的向量缩放到单位长度：

```text
normalized_feature = feature / ||feature||_2
```

这样做的目的，是让相似度比较更关注“方向是否相似”，而不是“向量整体数值大不大”。在余弦相似度里，L2 归一化后的两个向量可以直接用点积比较：

```text
cosine_similarity(a, b) = dot(normalize(a), normalize(b))
```

生活化理解：L2 归一化像把两个人说话音量调到一样大，再比较他们说话内容像不像。它能消除“谁声音更大”的影响，但不能保证“内容本身有区分度”。

因此，对 YOLO latent 高维特征来说，L2 归一化本身是合理的相似度预处理，但它不解决核心问题：YOLO latent 是否本来就适合跨视角身份匹配。如果原始特征里混入大量与身份无关的检测响应、背景响应或视角响应，L2 归一化只会把这些响应一起标准化，并不会自动变成 ReID embedding。

#### GeM Pooling（广义平均池化）

GeM 是 Generalized Mean Pooling，中文可以叫“广义平均池化”。它是 mean pooling 和 max pooling 之间的一个可调版本：

```text
GeM(x) = (1 / |Ω| * sum(x_i^p)) ^ (1 / p)
```

其中 `p` 是参数：

```text
p = 1      -> 等价于 mean pooling
p 越大    -> 越接近 max pooling
p -> ∞    -> 近似 max pooling
```

生活化理解：mean pooling 像看全班平均分，max pooling 像只看最高分，GeM 像一个可调旋钮，可以决定更偏向“整体平均”还是更偏向“强响应位置”。

在 ReID 里，GeM 常用于把 CNN/YOLO 的 ROI feature map 压缩成一个向量。它比 mean 更重视显著响应，但通常比 max 稳定。注意 GeM 公式里有 `x_i^p`，因此输入通常要是非负特征；实际实现中会对特征做 `clamp(x, min=eps)` 或使用 ReLU 后的特征。

在 `exp_20260519_001` 中，`gem_l2` 只学习 GeM 的 `p`，没有 projection head；结果基本没有超过 mean/max baseline。这说明单独换池化方式不是核心，真正有效的是后面的监督式 ReID 映射。

#### Projection Head（投影头）

Projection head 是接在池化特征后面的小型神经网络，用来把原始检测特征映射到更适合 ReID 的 embedding 空间。

本项目的轻量版本是：

```text
pooled_feature
-> Linear(C, 512)
-> BatchNorm
-> ReLU
-> Linear(512, 256)
-> BatchNorm
-> L2 normalize
```

生活化理解：YOLO latent 像检测模型自己的“工作笔记”，projection head 像翻译器，把这份笔记翻译成“适合判断是不是同一辆车”的语言。

Projection head 本身需要监督训练。训练时用 `track_id` 形成正负样本，让同一目标的 embedding 更近，不同目标的 embedding 更远。推理时不使用 `track_id`，只保留输出 embedding 和 cosine similarity。

#### Batch-hard Triplet Loss（三元组损失）

Triplet loss 用三元组训练 ReID embedding：

```text
anchor: 当前目标
positive: 同一目标的另一个样本
negative: 不同目标的样本
```

目标是：

```text
distance(anchor, positive) + margin < distance(anchor, negative)
```

常见公式：

```text
loss = max(0, d(anchor, positive) - d(anchor, negative) + margin)
```

batch-hard triplet loss 会在一个 batch 内，为每个 anchor 选择最难的正样本和最难的负样本：

```text
hardest positive = 同 ID 里距离最远的样本
hardest negative = 不同 ID 里距离最近的样本
```

生活化理解：普通 triplet 像随机出练习题；batch-hard 像专门挑最容易做错的题训练。它更能逼迫 embedding 学到细粒度区分能力。

#### Track-aware Association（轨迹感知关联）

轨迹感知关联利用时间连续性，而不是只看单帧。

核心思想是：真实目标在连续帧中运动是相对平滑的。如果两个来源的候选框在多帧中持续呈现相似的运动趋势、出现/消失时间一致、速度变化合理，那么它们更可能是同一目标。

可以用的线索包括：

```text
frame t, t+1, t+2 的 bbox 中心移动方向
目标出现和消失的时间窗口
速度/尺度变化趋势
短轨迹 embedding
Kalman filter / Hungarian matching 的轨迹匹配结果
```

生活化理解：单张照片里两辆白车很难区分，但看一段视频，如果两边画面里的某辆车都在同一时间开始转弯、减速、消失，就更像同一个目标。

优点：

```text
比单帧 association 稳定；
可以减少偶然外观相似导致的误匹配；
适合视频数据集 M3OT，因为它有连续帧和 track_id 可做离线诊断。
```

风险：

```text
需要维护轨迹状态；
遮挡、漏检、ID switch 会影响匹配；
在线部署时不能使用 GT track_id，只能使用预测轨迹。
```

在本项目里的定位：下一步可以先用 GT track_id 做离线上限诊断，再实现不依赖 GT 的预测轨迹关联，比较它是否比单帧 image-space / global mapping 更稳定。

#### Camera Geometry / Calibration（相机几何与标定）

相机几何或标定方法利用相机参数和空间几何，把不同 UAV 的观测转换到同一个坐标系，再做关联。

常见信息包括：

```text
camera intrinsic：焦距、主点、畸变参数
camera extrinsic：相机在世界坐标中的位置和朝向
homography：两个平面之间的投影变换
ground plane / BEV / world coordinate：统一的地面或世界坐标系
```

如果这些信息可用，可以把两个 UAV 的 bbox 底部中心或目标中心投影到同一个空间：

```text
source 1 bbox -> ground plane / BEV / world coordinate
source 2 bbox -> ground plane / BEV / world coordinate
再在统一空间里比较距离
```

生活化理解：两个人在不同楼上拍同一个停车场，照片里的车位置不同；但如果知道每台相机的位置、角度和镜头参数，就可以把照片里的车都投到停车场地图上，再判断是不是同一辆车。

优点：

```text
物理意义强；
最符合真实多 UAV 协同感知；
比直接 image-space IoU 更有说服力。
```

风险：

```text
需要相机参数、位姿、同步信息或可估计的场景平面；
如果目标不在同一地面平面，homography 会失效；
M3OT 论文和数据文件中未必直接提供完整 calibration。
```

在本项目里的定位：如果 M3OT 能找到 camera pose / calibration / homography，这是最优先的真实跨 UAV association 方向；如果找不到，则先做 rolling/windowed mapping、appearance-aware 或 track-aware baseline。

---

## 二、数据集

### VisDrone
无人机视角城市交通数据集，多类别（车=3、人、自行车等），早期实验主验证集。

### DroneVehicle
无人机+车载视角车辆数据集，本项目转为单类 vehicle=0，当前目标域迁移实验。

---

## 三、实验流程概念

### Image-Level Gain Predictor（图像级增益预测器）
一个决策模型，根据单张图像特征预测触发 B2/B3 后端融合能获得多少质量增益。

```
特征（图像质量 / 检测统计 / YOLO latent）→ 回归模型 → 预测增益 → 决定是否触发
```

### Utility（效用）
实验核心评估指标，综合三维度：

```
Utility = 预测质量增益 − λ_latency × 额外延迟 − λ_payload × 额外通信量
```

负 Utility = 触发后端融合得不偿失。

### Oracle（神谕策略）
对每张图都知道真实最佳动作（B0/B2/B3）的理论上界，不可部署，仅用于衡量其他策略离最优多远。

### Seed（随机种子）
控制数据如何分成 calibration 集和 test 集的随机种子。实验中用 5 个 seed（11, 23, 37, 51, 73），同一实验跑 5 次不同划分，取平均验证稳定性。成功标准通常要求 ≥ 3/5 seeds 达标。

### LOSO（Leave-One-Scenario-Out）
每次留一个退化场景作为测试集，其余 N−1 个场景作为训练/校准集，重复 N 次。用于验证选择器泛化能力。

---

## 四、Calibration Set（校准集）

### 定义
校准集是**用来选择阈值/超参数的数据子集**，与 test set 分离。

### 在本实验中的工作方式
对于每个 seed，数据被分成两部分：

```
全部数据 ─┬─ calibration set（校准集）：用于选阈值、拟合 ridge 回归
           └─ test set（测试集）：用于评估最终效果，不参与任何参数选择
```

校准集上做的事情：
1. 用 ridge 回归拟合 utility 预测模型
2. 在 calibration 集上搜索满足 budget 约束的最佳触发阈值
3. 把阈值固定，拿到 test 集上评估

**为什么不直接在 test 集上调参**：会导致过拟合——模型记住了 test 集的特性，无法真实反映泛化能力。

---

## 五、YOLO 置信度（Score）与分位数

### Score 是什么
YOLO 对每个检测框输出一个 **置信度分数（confidence score）**，范围 0~1。值越高说明模型越确定这个框包含目标。

### 分位数（Quantiles）
把一张图所有检测框的置信度排序后取分位点：

```
score_p10 = 0.23 → 10% 的框置信度低于 0.23（最不确定的 10%）
score_p50 = 0.61 → 中位数置信度
score_p90 = 0.88 → 90% 的框置信度低于 0.88
```

如果 `score_p50` 很低（如 0.35），说明大量框 YOLO 自己都不确定，这类图很可能从 B2/B3 获益。

### 分档计数（Bands）
把 [0,1] 分成几档，统计每档有多少个框：

```
[0.0-0.3]: 12 框 → 大量极低置信框，图很难
[0.3-0.5]:  8 框 → 中等不确定
[0.5-0.7]:  5 框
[0.7-0.9]:  3 框
[0.9-1.0]:  1 框
```

---

## 六、D 特征组扩展（exp_20260509 新增）

### small-box count（小目标计数）
统计一张图中小目标检测框数量。无人机视角下小目标（远处车辆）最容易漏检，多→困难场景，B2/B3 可能更有价值。

### grid density（网格密度）
图像分成 4×4=16 格，统计：
- `grid_occupied_cells`：有框的格子数（空间分散度）
- `grid_max_density`：单格最多框数（是否存在密集区域）
- `grid_entropy`：框在格子间的分布熵（均匀散布 vs 集中）

### B1-B0 delta
B1 和 B0 在同一张图上的检测统计差异：
- `delta_box_count`：B1 比 B0 多出多少低置信提案
- `delta_small_box_count`：多出的小框数
- `delta_avg_score`：B1 提案平均置信度比 B0 低多少

delta 很大 → 图有大量边界情况 → B2 复核可能有收获；delta≈0 → B0 已很有把握 → 触发可能是浪费。

---

## 七、特征组 V / D / H / HC

| 特征组 | 来源 | 说明 |
|---|---|---|
| V | 图像质量代理 | laplacian 方差（清晰度）、亮度均值、雾度代理等 |
| D | B0/B1 检测状态 | 置信度分布、proposal 密度、B1-B0 delta 等 |
| H | V + D + full YOLO latent | ~1870 维，易过拟合 |
| HC | V + D + top-32 latent | 降维后保留最相关 latent 特征，避免过拟合 |

### YOLO Latent 特征
从 YOLO 中间层（第 15/18/21 层）提取特征图的统计量，包含比最终 bbox 更丰富的语义信息（纹理、形状、上下文），但维度很高（上千维）。

---

## 八、Budget（预算）与 Trigger 约束

### Budget 是什么
**允许触发后端融合的图像比例上限**，模拟真实多 UAV 场景的通信带宽限制：

```
budget = 0.50 → 最多对 50% 的图像触发 B2/B3
budget = 0.30 → 最多对 30% 的图像触发
```

### Trigger Rate（触发率）
实际触发后端融合的图像比例。

### False Trigger（错误触发）
触发 B2/B3 但 utility 增益 ≤ 0 的图像——花了通信成本但质量没提升。

### False Trigger Rate（错误触发率）
false trigger 数量 / 触发总数。约束 ≤ 0.35 表示每触发 100 张最多允许 35 张白花钱。

### soft budget（软预算） vs hard top-k（硬截断）

| | 软 budget（阈值方式） | hard top-k（排序截断） |
|---|---|---|
| 触发数量 | 不固定，取决于多少图过阈值 | **精确等于** floor(budget × n) |
| 依赖 | 阈值泛化质量 | 仅依赖模型排序质量 |
| 回答的问题 | 阈值选对了吗 | 模型能把好图排在前面吗 |

### 软预算阈值漂移
calibration 集上调好的阈值，应用到 test 集时 trigger_rate 偏离了原始 budget：

```
calibration 上 trigger_rate = 0.50（刚好满足 budget）
test 上 trigger_rate = 0.67（超预算 17%）← 漂移
```

原因：calibration 和 test 的分布不同，阈值无法泛化。

### false-trigger-constrained（新策略）
在 calibration 集上搜索同时满足两个约束的阈值：

```
trigger_rate ≤ budget  AND  false_trigger_rate ≤ 0.35
```

找不到同时满足的阈值时 → **fallback** 到只满足 budget 的老方案（budget_only），输出标注 `constraint_fallback: true`。

### hard top-k（新策略）
不设阈值，直接对 test batch 所有图按预测 utility 排序，取前 `floor(budget × n)` 张触发。用于分离「排序能力」和「阈值漂移」两个问题。

---

## 九、实验设计闭环

```
上一轮问题诊断 → 针对性改动 → smoke 验证路径 → n300 验证稳定性 → full 产出结论
                                                         ↓ 不达标
                                                    回退分析/补充特征
```

### 成功标准（n300）
- mean utility ≥ 0.062
- oracle capture ≥ 0.65
- false trigger rate ≤ 0.35
- predictor trigger rate ≤ 0.70
- ≥ 3/5 seeds 满足以上条件

---

## 十、YOLO 推理阶段 vs 评估阶段

### 一句话区分

**推理阶段**是模型看图并给出预测；**评估阶段**是拿预测结果和 GT 标准答案对比，计算 precision、recall、mAP 等指标。

可以类比成考试：

```text
推理阶段 = 学生答题，写出答案
评估阶段 = 老师拿标准答案批改，算分数
```

YOLO 在推理阶段不会知道 GT，也不会直接产生 recall 或 mAP。recall、precision、F1、AP、mAP 都是评估阶段的产物。

### 推理阶段产生什么

YOLO 推理阶段输入一张图：

```text
image -> model -> predicted boxes
```

典型输出是：

```text
boxes_xyxy: 预测框坐标 [x1, y1, x2, y2]
scores:     每个框的置信度 confidence score
classes:    每个框的预测类别
```

例如：

```text
box=[388,46,399,60], score=0.82, class=car
box=[120,90,145,118], score=0.31, class=car
```

这些是模型自己的判断。它们还不是“对”或“错”，因为还没有和 GT 比较。

### 评估阶段产生什么

评估阶段输入两类东西：

```text
预测结果 predictions
真实标注 ground truth, GT
```

然后按类别和 IoU 阈值匹配。例如常见 AP50 / recall@IoU0.5 使用：

```text
如果预测框和某个 GT 框的 IoU >= 0.50，且类别匹配
  -> 这个预测可以算 TP
否则
  -> 可能是 FP
没有被任何预测匹配到的 GT
  -> FN
```

基本计数：

```text
TP = true positive，预测到了真实目标
FP = false positive，预测了一个不存在或类别/位置不对的目标
FN = false negative，真实目标漏检
```

由这些计数得到：

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

所以 recall 不是推理阶段的输出，而是评估阶段算出来的：

```text
recall = 模型找到了多少真实目标
```

没有 GT，就无法严格计算 recall。

### mAP 是什么阶段的产物

mAP 也是评估阶段产物。

AP 可以理解成：把不同置信度阈值下的 precision-recall 曲线综合成一个面积分数。

```text
AP = precision-recall curve 下的面积
mAP = 多个类别或多个 IoU 阈值的 AP 平均
```

常见写法：

```text
AP50      = IoU 阈值为 0.50 时的 AP
mAP50     = 所有类别 AP50 的平均
mAP50-95  = IoU 从 0.50 到 0.95 多个阈值下 AP 的平均
```

因此：

```text
YOLO 推理输出: boxes + scores + classes
评估脚本输出: precision + recall + F1 + AP/mAP
```

### 为什么 IR 没转 YOLO 不影响推理

推理阶段只需要：

```text
图像文件
模型权重
```

不需要 YOLO label。

所以 M3OT IR 没有转换成 YOLO 格式，不会导致 `weights/best.pt` 推理失败或检测差。检测差主要说明：

```text
模型权重没有适应 IR 图像域
```

但是训练或评估需要标注：

```text
训练阶段: image + label
评估阶段: prediction + GT label
```

如果要用 Ultralytics YOLO 微调 M3OT IR/RGB 检测器，才需要把 COCO/MOT 标注转换成 YOLO label 格式，或者使用能读取 COCO 的训练流程。

---

## 十、Ridge 回归详解

### 数学模型
Ridge 回归最小化以下目标函数：

$$\min_w \quad \underbrace{\|y - Xw\|_2^2}_{\text{拟合误差}} + \underbrace{\alpha}_{\text{正则化强度}} \cdot \underbrace{\|w\|_2^2}_{\text{系数惩罚}}$$

**α（正则化强度）**：控制「拟合数据」与「保持系数小」之间的平衡。
- α → 0：趋近普通最小二乘（OLS），完全信任数据，但 n < p 时无唯一解
- α → ∞：所有权重被压向 0，模型退化为常数预测（y_mean）
- α = 1（本项目）：适中，在拟合与泛化之间取得平衡

### 本项目的训练流程
实验中 `train_ridge()` 的工作方式：

```python
# 1. 标准化特征（减均值，除标准差）
x_mean = X_cal.mean(axis=0)
x_std  = X_cal.std(axis=0)
X_norm = (X_cal - x_mean) / x_std

# 2. 对每个 action（B2_RECALL / B3_TUNED）分别训练
y_mean = y.mean()
y_centered = y - y_mean

# 3. Ridge 求解（primal 或 dual，视 n 与 p 大小）
w = solve(X_norm.T @ X_norm + α·I, X_norm.T @ y_centered)

# 4. 将 y_mean 附加在权重向量末尾
weights = concat(w, [y_mean])
```

### 预测公式

```python
x_norm = (x_raw - x_mean) / x_std      # 用校准集的均值/标准差标准化
design = concat(x_norm, [1.0])          # 末尾加 1 与 y_mean 相乘
utility = design @ weights              # 线性组合
```

等价写法：
$$\text{utility} = \sum_{i=1}^{17} \frac{x_i - \text{mean}_i}{\text{std}_i} \cdot w_i + y_{\text{mean}}$$

### 为什么需要标准化
特征量纲差异巨大（例如 `img_laplacian_var` 约 0~1000，`img_edge_density` 约 0~0.1）。不标准化时 ridge 惩罚 $\|w\|^2$ 会对大尺度特征产生不均衡的压缩。标准化后所有特征在同一尺度上，正则化公平对待每个特征。

### 为什么校准样本需要 ≥ 特征维度的 3~5 倍

- n ≥ 2p：OLS 可解但系数方差大，ridge 正则化帮助缩方差
- n ≥ 5p：ridge 系数估计的方差降至可接受水平
- n ≥ 10p：ridge 与 OLS 几乎等价（正则化影响极小）
- n < p：最小二乘有无穷多解（欠定方程组），ridge 选出的解严重依赖正则化先验而非数据

以 V 特征（17 维）在 full split 0.40 校准（588 样本）为例：588/17 ≈ 35 倍，非常充分。
以 H 特征（~1870 维）在 full split 0.40 校准：588/1870 ≈ 0.31 倍，严重不足——这就是 H 连续两轮垫底的根本原因。

---

## 十一、V 特征详解

### 17 个视觉代理特征完整列表

从 `_image_quality_features()` 函数提取，全为纯像素级统计量（仅依赖 OpenCV，不依赖 YOLO）：

| 序号 | 特征名 | 提取方式 | 物理含义 |
|---|---|---|---|
| 1 | `img_brightness_mean` | 灰度图均值 | 整体亮度 |
| 2 | `img_brightness_std` | 灰度图标准差 | 亮度不均匀度 |
| 3 | `img_contrast_p95_p05` | 95 分位 − 5 分位 | 明暗对比度 |
| 4 | `img_laplacian_var` | Laplacian 算子方差 | 图像锐度（原始值） |
| 5 | `img_laplacian_log` | log(1 + laplacian_var) | 图像锐度（稳定版） |
| 6 | `img_edge_density` | Canny 边缘像素比例 | 纹理丰富度 |
| 7 | `img_saturation_mean` | HSV 饱和度均值 | 色彩鲜艳度 |
| 8 | `img_saturation_std` | HSV 饱和度标准差 | 色彩不均匀度 |
| 9 | `img_value_mean` | HSV 明度均值 | 感知亮度 |
| 10 | `img_value_std` | HSV 明度标准差 | 感知亮度波动 |
| 11 | `img_dark_channel_mean` | min(R,G,B) 均值 | 暗通道（去雾基础特征） |
| 12 | `img_dark_channel_p90` | min(R,G,B) 90 分位 | 暗通道高位 |
| 13 | `img_black_pixel_fraction` | 灰度 < 20 的像素比例 | 极暗像素 |
| 14 | `img_dark_pixel_fraction` | 灰度 < 50 的像素比例 | 暗像素 |
| 15 | `img_bright_pixel_fraction` | 灰度 > 220 的像素比例 | 过曝像素 |
| 16 | `img_haze_proxy` | dark_mean / (brightness_std + edge_density) | 雾度代理（雾天暗通道高 + 边缘少） |
| 17 | `img_occlusion_proxy` | (灰度 < 30 比例) × (1 − edge_density) | 遮挡代理（暗 + 无纹理） |

### 特征重要性（|coef| × calibration_std，消除了特征尺度差异）

B2_RECALL 的前 5 个最重要特征：

| 排名 | 特征 | 系数符号 | 解读 |
|---|---|---|---|
| 1 | `img_haze_proxy` | + | 雾/散射越大 → B2 复核越有价值 |
| 2 | `img_occlusion_proxy` | − | 遮挡代理对 B2 有轻微负向影响 |
| 3 | `img_saturation_std` | + | 色彩方差大 → 场景复杂 → B2 有帮助 |
| 4 | `img_dark_channel_mean` | − | 暗通道高（潜在雾）→ 与 haze_proxy 互补 |
| 5 | `img_value_mean` | − | 整体亮度高 → B0 已经够好 |

### 为什么这些简单统计能关联语义融合触发

V 特征的本质是**图像质量的代理**。B0 的检测质量直接受图像质量影响：
- 模糊/低对比度 → B0 检测框少、置信度低 → B2/B3 融合有真实增益
- 清晰/高对比度 → B0 已经很好 → 不需要触发

Ridge 回归自动学到这个映射关系，无需人工定义「什么算退化」。

---

## 十二、Calibration Set 与 Train/Val/Test 的对应关系

| 平常 ML 术语 | 本项目等价物 | 作用 |
|---|---|---|
| **训练集 (train)** | 校准集的一部分 | 拟合 ridge 模型参数 w（通过最小化 ridge 目标函数） |
| **验证集 (val)** | 校准集的另一部分（用于选阈值） | 选超参——这里超参 = 触发阈值 τ，在 budget 约束下最大化 utility |
| **测试集 (test)** | 测试集 | 最终评估，绝不参与任何参数选择 |

本项目把 train + val **合并称为「校准集」**。测试集始终隔离。

### Seed 编号（11, 23, 37, 51, 73）

这些是传给 `numpy.random.RandomState(seed)` 的整数种子。同一个 seed 每次产生完全相同的随机划分（可复现）。不同 seed 产生不同划分（可评估稳定性）。选择不太小的质数确保伪随机序列均匀。

---

## 十三、H/HC 的失败原因与模型升级讨论

### H（full latent）为什么失败
- ~1870 维特征 vs 最多 588 个校准样本
- 校准样本 ≪ 特征维度 → 严重欠定
- ridge 正则化给出数学上唯一的解，但该解反映的是「对零系数的先验偏好」而非数据规律
- 在所有 seed/fraction/budget 组合下均不如 V

### HC（top-32 latent）比 H 安全但不最优
- 降维到 32 维解决了过拟合问题
- 但「与 utility 相关性最高的 32 个 latent 维度」未必是「最能预测 utility 增益的维度」——相关性 ≠ 因果
- 且 top-32 的选择本身消耗了校准集的自由度

### 是否需要非线性模型
**当前阶段不需要。** 理由：
- V + ridge 的结论（utility +52%，false trigger 减半）已足够支撑论文
- H/HC 的失败是诚实的负面结果——说明在小样本、线性约束下 latent 无法被利用，这在论文中可以正面讨论
- 换非线性模型 + 重新跑全部矩阵 → 大量时间成本，且论文核心叙事不变
- 论文建议：*"Even a simple linear ridge regressor fed with 17 cheap visual proxies captures 61% of oracle utility. Richer YOLO latent features do not improve results under this simple framework — a negative result we attribute to calibration sample scarcity, not feature irrelevance."*

---

## 十四、deployable 预测器

### 文件
`scripts/predict_v_trigger.py` —— 只依赖 `opencv-python` + `numpy`，无 PyTorch、无 YOLO、无 sklearn。

### 用法
```bash
python scripts/predict_v_trigger.py /path/to/image.jpg
```

### 输出
```json
{
  "action": "B2_RECALL",          // 推荐动作: B2_RECALL / B3_TUNED / none
  "utility_b2": 0.065983,         // B2_RECALL 预测效用
  "utility_b3": 0.006772,         // B3_TUNED 预测效用
  "triggered": true,              // 是否触发后端融合
  "features": { ... }             // 17 个 V 特征原始值
}
```

### 模型参数
- 训练来源：full split, fraction=0.40, seed=37, budget=0.60, `ridge_V_budgeted`
- 特征数：17 维 V 特征
- 训练方式：标准化 ridge 回归，α=1.0，per-action 独立训练
- 触发阈值：utility > 0.015262

---

## 十五、多前侧 Assignment 实验术语

> 整理自 `exp_20260514_001_multi_front_assignment_greedy_failure` 之后的对话。

### `occlusion` 是什么

`occlusion` 指**遮挡退化场景**。在视觉检测里，目标被树、建筑、其他车辆、画面边缘或人为遮挡块挡住，YOLO 只能看到目标的一部分，因此更容易漏检或置信度降低。

直观类比：你在停车场找车，但车被柱子挡住一半。你还能猜出那里有一辆车，但证据不完整。

在本项目里，`occlusion` 是 backend-fusion 实验中的一个退化场景标签。它表示前侧 UAV 的观测不是干净图，而是带遮挡的图像。已有结果显示它是一个比较稳定的协作触发场景，因为 proposal-rich 后端复核有机会补回被遮挡目标。

### `mixed` 是什么

`mixed` 指**混合退化场景**。它不是单一问题，而是把多种退化组合在一起，例如轻度模糊、变暗、下采样、遮挡等同时出现。

直观类比：不是单纯“天黑”，也不是单纯“被挡住”，而是“天有点暗、图有点糊、目标还有点被遮住”。每个问题单独看不一定严重，叠加后会让检测变难。

在本项目里，`mixed` 代表更接近复杂真实环境的综合退化。它通常属于成本和队列敏感场景：是否值得触发 B2/B3，要看通信、后端队列和精度 guard。

### 这两条 assignment 结果怎么读

```text
front_east / occlusion -> back_shared_fast -> B2_RECALL
front_south / mixed    -> back_backup_slow -> B2_RECALL
```

含义是：

| 字段 | 含义 |
|---|---|
| `front_east` / `front_south` | 发起协作请求的前侧 UAV |
| `occlusion` / `mixed` | 该 front 当前图像或任务对应的退化场景 |
| `back_shared_fast` / `back_backup_slow` | 被选中接收 proposal-rich metadata 的后侧 UAV |
| `B2_RECALL` | 使用召回率优先的后端 proposal review 动作 |

这不是说只有这两个 front 有图像，而是说在两个 back slot 的容量约束下，算法认为这两个请求最值得被保留。

### Monte Carlo 实验是什么

Monte Carlo 实验是**用大量随机采样来估计系统在不确定条件下的平均表现**。

直观类比：你不能只看一次路况就判断通勤时间，因为今天可能刚好不堵。于是你模拟 500 天不同路况，看平均迟到几次、平均用时多少。

在本项目里，不确定性来自 UAV 的占用状态：

```text
occupancy_probs = {"0": idle, "1": busy_full_yolo, "2": busy_split_front}
```

一次 Monte Carlo sample 会按概率给每个 UAV 抽一个当前状态，然后重新跑 assignment。跑 `500` 次后，统计平均 utility、平均 accepted、平均 violation 和平均 regret。

数学上，如果某个指标是 \(m_i\)，Monte Carlo 平均就是：

$$
\bar{m} = \frac{1}{N}\sum_{i=1}^{N}m_i
$$

这里 \(N=500\)。

### Monte Carlo 的作用

它的作用是验证结论是否只依赖某一次固定状态。

如果 deterministic 结果说 independent greedy 失败，但 Monte Carlo 中它经常不失败，那说明失败场景可能太特殊。反过来，如果 500 次随机状态里它平均仍然过载，就说明这是稳定问题。

本次结果是：

| Algorithm | Mean Realized Utility | Mean Accepted | Mean Capacity Violations | Mean Regret |
|---|---:|---:|---:|---:|
| `independent_greedy` | 0.042640 | 3.776 | 2.776 | 0.005289 |
| `capacity_aware_greedy` | 0.047754 | 1.992 | 0.000 | 0.000175 |
| `global_matching` | 0.047928 | 1.994 | 0.000 | 0.000000 |

这说明 independent greedy 的失败不是偶然的单次状态，而是在随机队列状态下也稳定存在。

### `mean accepted` 是什么

`mean accepted` 是 Monte Carlo 500 次运行中，**每次平均有多少个 front 请求被系统接受执行**。

公式：

$$
\text{mean accepted} = \frac{1}{N}\sum_{i=1}^{N}\text{accepted_count}_i
$$

例如 independent greedy 的 `mean accepted = 3.776`，表示平均每轮约有 3.776 个请求被它选中。注意，这里的“accepted”对 independent greedy 来说有一个陷阱：它是每个 front 独立做选择后的表面接受，并不保证共享 back capacity 真能承受。

capacity-aware greedy 的 `mean accepted = 1.992` 更低，但它是不违规的接受，更接近真实可执行调度。

### `mean capacity violations` 是什么

`mean capacity violations` 是 Monte Carlo 500 次运行中，**每轮平均发生多少次后侧 UAV 容量超限**。

公式：

$$
\text{mean capacity violations}
= \frac{1}{N}\sum_{i=1}^{N}\text{capacity_violation_count}_i
$$

直观类比：一个窗口每轮最多服务 1 个人，但 4 个人都挤过去。第一个人有效，后面 3 个就是 capacity violation。

本次 independent greedy 的 `mean capacity violations = 2.776`，说明它平均每轮大约有 2.8 个请求压到了已经满载的 back UAV 上。capacity-aware 和 global matching 是 `0`，说明它们严格尊重容量。

### `mean regret` 是什么

`regret` 是当前算法相对 oracle 最优算法损失了多少 utility。

公式：

$$
\text{regret} = U_{\text{global oracle}} - U_{\text{algorithm}}
$$

Monte Carlo 平均后：

$$
\text{mean regret}
= \frac{1}{N}\sum_{i=1}^{N}
\left(U_{\text{global oracle}, i} - U_{\text{algorithm}, i}\right)
$$

直观类比：考试满分答案能拿 100 分，你的策略拿 93 分，regret 就是 7 分。regret 越小，说明越接近理论最优。

本次结果：

- `independent_greedy mean regret = 0.005289`：有明显损失。
- `capacity_aware_greedy mean regret = 0.000175`：几乎贴近 global oracle。
- `global_matching mean regret = 0`：它本身就是比较基准。

### `global oracle` 是什么

`global oracle` 指**知道当前所有候选请求、所有 back 容量、payload budget、deadline 后，在小规模场景里枚举所有组合并选出总 utility 最大的理论最优策略**。

它叫 oracle，不是因为它真的能预测未来，而是因为在这次离线实验里，它可以“事后看全局”：

```text
所有 front 请求
+ 所有 back UAV 资源
+ 所有 action 候选
+ 所有约束
→ 枚举组合
→ 选 total_realized_utility 最大且不违规的组合
```

数学上可以写成：

$$
\max_{x} \sum_{f,b,a} x_{f,b,a} \cdot U_{f,b,a}
$$

约束包括：

$$
\sum_{b,a}x_{f,b,a} \le 1
$$

每个 front 最多选一个 back/action；

$$
\sum_{f,a}x_{f,b,a} \le C_b
$$

每个 back 不能超过容量 \(C_b\)；

还要满足 payload budget、deadline 和 guard。

在当前实现里，`global_matching` 是小规模 exhaustive search，所以它适合作为 oracle 上界，但不适合直接扩展到很多 UAV。后续更大规模场景应该换成 min-cost flow 或 ILP。

## 十六、min-cost flow、ILP、路由 / action 分配

### `min-cost flow` 是什么

`min-cost flow` 可以理解成“带容量限制的最便宜运输问题”。

生活类比：

> 有很多包裹要从前线仓库送到后方柜台。每个柜台一天最多处理几个包裹，每条路线都有不同成本。目标是在不超过柜台容量的情况下，把包裹送完或送出最有价值的一部分，并让总成本最低。

在本项目里：

- 包裹 = 一个 front UAV 的语义协作请求
- 柜台 = 一个 back UAV
- 路线 = `front_i -> back_j`
- 成本 = 负的 utility，或者 latency / payload / deadline penalty
- 容量 = back UAV 的可服务 slot、payload budget、队列预算

如果一条分配的 utility 越高，它的“成本”可以设成越低：

```text
cost(front, back, action) = -utility(front, back, action)
```

于是：

```text
最小化总 cost
```

等价于：

```text
最大化总 utility
```

它适合中等规模的 front/back assignment，因为很多容量和线性成本都能自然写成网络流问题，求解速度通常比穷举所有组合更可控。

### `ILP` 是什么

`ILP` 是 `Integer Linear Programming`，整数线性规划。

它把每个选择写成一个 0/1 变量：

```text
x[f, b, a] = 1 表示 front f 选择 back b，并使用 action a
x[f, b, a] = 0 表示不选这个组合
```

目标函数可以写成：

```text
maximize sum x[f, b, a] * utility[f, b, a]
```

典型约束包括：

```text
每个 front 最多选一个 back/action:
sum over b,a x[f,b,a] <= 1

每个 back 不能超过容量:
sum over f,a x[f,b,a] <= capacity[b]

payload 不能超过预算:
sum over f,a x[f,b,a] * payload[f,b,a] <= payload_budget[b]

deadline / precision guard / action guard 必须满足
```

ILP 比 min-cost flow 更通用。比如“如果选了 `B2_RECALL` 就必须满足 precision guard”、“某两个 front 不能同时占用同一条链路”、“同一个 back 同时服务高 payload action 要额外惩罚”等复杂逻辑，ILP 通常更好表达。

代价是 ILP 求解器更重，规模大时可能比 min-cost flow 慢。

### 这里的“路由 / action 分配”是什么意思

这里的“路由”不是传统互联网里的 IP routing，而是系统层面的协作路径选择：

```text
某个 front UAV 的语义信息，发给哪个 back UAV？
```

例如：

```text
front_east -> back_shared_fast
front_south -> back_backup_slow
```

这里的 `action` 指的是发什么表示、让后侧做哪种语义融合：

```text
B0         bbox only
B2_RECALL recall-first proposal-rich backend review
B3_TUNED  balanced proposal-rich backend augment
none       不发协作请求
```

所以一个完整的 assignment 决策不是只问“谁服务谁”，而是：

```text
(front UAV, back UAV, action)
```

例如：

```text
front_east / occlusion -> back_shared_fast -> B2_RECALL
front_south / mixed    -> back_backup_slow -> B2_RECALL
```

这表示：

- `front_east` 当前处在 `occlusion` 退化场景
- 它把语义元数据发给 `back_shared_fast`
- 使用 `B2_RECALL` 这种 recall-first 的后侧融合动作

### 为什么 global matching 能做更精细的路由 / action 分配

`capacity_aware_greedy` 是按候选收益排序，一个个往里放。它会检查容量，但本质上还是局部决策。

`global_matching` 会同时看所有可能组合：

```text
front_a -> back_1 -> B2_RECALL
front_a -> back_1 -> B3_TUNED
front_a -> back_2 -> B2_RECALL
front_b -> back_1 -> B2_RECALL
...
```

它可以做这种全局权衡：

> 虽然 `front_a -> back_1` 看起来局部最好，但如果把 `back_1` 留给 `front_b`，再让 `front_a` 去 `back_2`，总 utility 反而更高。

也可以做 action 权衡：

> 某个 front 用 `B2_RECALL` 的 recall 更高，但 payload 或 precision 风险更大；换成 `B3_TUNED` 虽然局部收益低一点，但全局可行性更好。

这就是“更精细”的含义：它不是只分配 back UAV，而是同时选择：

```text
哪个 front 被服务
由哪个 back 服务
使用哪个 semantic action
是否因为容量、payload、deadline、precision guard 而放弃某个局部最优选择
```

## 十七、当前 assignment 实验里的语义效用来自哪里？

### 当前 front UAV 选择 back UAV 时是否考虑语义融合效用？

考虑。

当前每个候选组合都有一个 utility：

```text
utility = predicted_delta_quality
          - precision_penalty
          - lambda_latency * pair_extra_latency_ms
          - lambda_payload * extra_payload_bytes
```

其中：

- `predicted_delta_quality` 表示这个 action 相对 `B0 bbox_only` 预计能带来的质量提升。
- `precision_penalty` 惩罚 precision 下降。
- `pair_extra_latency_ms` 包含语义处理额外延迟、front-to-back 传输延迟、front/back queue delay。
- `extra_payload_bytes` 表示相对 `B0` 多传的语义元数据大小。

所以当前 assignment 不是只按距离、链路或容量选 back UAV，而是把语义收益和系统代价合在一起排序。

### 当前这个效用是不是由实时 predictor 算出来的？

不是。

当前 `exp_20260514_001` 和 `exp_20260514_002` 是 assignment / contention 实验，目的是先隔离验证：

```text
多个 front UAV 竞争多个 back UAV 时，
独立 greedy 是否会因为共享容量、payload budget、deadline 而失效。
```

因此这两个实验没有接入 image-level semantic-gain predictor。

当前做法是：

```text
已有 backend review 结果
→ build_communication_representation_bank.py
→ communication_cost_quality_bank.csv
→ assignment candidate utility
→ independent / capacity-aware / global matching 比较
```

也就是说，当前效用来自已有 output 中的 backend-fusion delta 统计，可以理解成“按 degradation scenario 和 action 查表得到的先验收益”。

### 当前 back UAV 选择里哪些量和 back 有关？

对于同一个：

```text
front degradation + action
```

语义质量收益 `predicted_delta_quality` 基本来自同一条 communication bank 记录，所以它本身不是针对某个 back UAV 单独预测的。

不同 back UAV 主要影响系统侧代价：

- front-to-back 距离
- A2A link rate / RTT
- front-to-back transmission latency
- back UAV 当前 occupancy / queue delay
- back capacity
- back payload budget
- deadline 是否会被错过

所以当前选择可以理解为：

```text
语义收益由 scenario/action 先验给出；
back UAV 选择主要通过链路、队列、容量、payload、deadline 改变最终 utility 和可行性。
```

### 理想的下一阶段 pipeline 是什么？

后续更完整的系统应该变成：

```text
front UAV 完成一次本地 YOLO 前向 / proposal 生成
→ 提取本地图像特征、检测不确定性特征、proposal 统计特征
→ semantic-gain predictor 在前侧本地预测 B2_RECALL / B3_TUNED 的收益和风险
→ 生成每个 (front, back, action) 的候选 utility
→ capacity-aware / min-cost flow / ILP 做多 UAV assignment
→ 对被选中的 front/back/action 传输对应语义表示
→ back UAV 执行真实语义融合
```

这里的关键时序是：

```text
predictor 在“前侧 YOLO 已经跑完”之后，
但在“把 B2/B3 rich metadata 传给 back UAV 并完成真实融合”之前。
```

原因是 `B2_RECALL` 和 `B3_TUNED` 需要前侧检测/proposal 相关信息；如果 YOLO 还没有跑完，前侧 UAV 无法知道自己有哪些 bbox、低置信 proposal、检测不确定性或 proposal 分布。

但是 predictor 不能等到后侧已经完成 B2/B3 融合后再预测收益。那样预测器看到的就是结果本身，会变成事后 oracle，不能用于决定是否触发传输。

所以更准确的定位是：

```text
前侧本地 YOLO/proposal 输出
→ 本地 predictor 估计“如果把这些信息发给某个 back 并执行 B2/B3，大概值不值得”
→ assignment 决定是否发、发给谁、发哪种表示
→ 真实传输和后侧融合
```

当前实验暂时没有接这个 predictor，而是用已有 output 里的统计结果当先验，是为了先验证 assignment 层的必要性。

## 十八、当前 `min_cost_flow` 优化器是什么模型？

`exp_20260514_003` 里的 `min_cost_flow` 不是最初那个只管 back capacity
的简单流图。正式记录的版本是 **back-slot min-cost flow**。

它把每个 back UAV 的服务能力拆成多个 slot：

```text
back_1_slot_0
back_1_slot_1
back_1_slot_2
...
```

生活类比：

> 一个后侧 UAV 像一个窗口，`slot_0` 是第一个被服务的人，`slot_1`
> 是第二个被服务的人。第二个人要等第一个人的服务时间，所以它的有效
> latency 更高。

流图大致是：

```text
source
→ front request
→ back service slot
→ sink
```

对于每条：

```text
front request -> back service slot
```

边的 cost 会根据这个 slot 重新计算：

```text
realized_latency = pair_extra_latency + slot_index * service_ms

realized_utility = predicted_delta_quality
                   - precision_penalty
                   - lambda_latency * realized_latency
                   - lambda_payload * payload_bytes
```

然后：

```text
cost = -realized_utility
```

这样 min-cost flow 最小化 cost，就等价于尽量最大化 realized utility。

当前模型已经能表达：

- 每个 front 最多选一个 back/action。
- 每个 back 的 slot 数不能超过 capacity。
- 后面的 slot 会有更大的 queue wait。
- 如果某个 slot 的 realized latency 超过 deadline，就不建这条边。
- 如果 payload 在保守 prefix 判断下超过 back payload budget，也不建这条边。

当前模型还不是完整 ILP，仍然不能完全精确表达：

- 任意不同 payload action 混合后的精确累计 payload。
- 多条共享链路之间的互斥或干扰。
- 多个时间步上的 rolling queue 演化。

所以当前结论是：

```text
min_cost_flow = 可扩展的静态 assignment optimizer
global_matching = 小规模 exhaustive alignment oracle
ILP / rolling horizon = 后续处理更复杂约束和跨时间调度
```

## 十九、min-cost flow 与 ILP 的关系，以及后续复杂约束

### `min_cost_flow` 是不是图论算法？

是。当前 `min_cost_flow` 可以理解成一个图论里的“带容量和费用的流动问题”。

在普通匹配里，我们只问：

```text
front_i 选哪个 back_j？
```

而在当前 back-slot min-cost-flow 里，我们把问题画成一张有方向的图：

```mermaid
flowchart LR
  S[source]

  F1[front_1 request]
  F2[front_2 request]
  F3[front_3 request]

  B10[back_A slot_0]
  B11[back_A slot_1]
  B20[back_B slot_0]

  T[sink]

  S -->|cap=1| F1
  S -->|cap=1| F2
  S -->|cap=1| F3

  F1 -->|cost = -utility if B2| B10
  F1 -->|cost = -utility if B3| B20
  F2 -->|cost = -utility if B2| B10
  F2 -->|cost = -utility if B3| B11
  F3 -->|cost = -utility if B2| B20

  B10 -->|cap=1| T
  B11 -->|cap=1| T
  B20 -->|cap=1| T
```

图里的含义：

- `source -> front request`：每个 front 请求最多流出 1 个单位，表示最多选一个 back/action。
- `front request -> back slot`：这是一个候选协作选择，绑定了某个 action，例如 `B2_RECALL` 或 `B3_TUNED`。
- `back slot -> sink`：每个 slot 容量是 1，表示该服务位置只能被一个 front 占用。
- 边的 `cost = -utility`，所以最小化 cost 就等价于最大化 utility。

当前实现不是只建 `back_A` 一个节点，而是建：

```text
back_A slot_0
back_A slot_1
back_A slot_2
```

这样第 2 个、第 3 个请求会自动带上排队等待：

```text
realized_latency = pair_extra_latency + slot_index * service_ms
```

### ILP 是算法吗？

严格说，`ILP` 不是一个具体算法名，而是一类优化建模方法：

```text
Integer Linear Programming = 整数线性规划
```

它把选择写成 0/1 变量：

```text
x[f, b, a] = 1  表示 front f 选择 back b 和 action a
x[f, b, a] = 0  表示不选
```

然后写目标：

```text
maximize sum x[f,b,a] * utility[f,b,a]
```

再写约束：

```text
每个 front 最多选一个:
sum over b,a x[f,b,a] <= 1

每个 back 不超过容量:
sum over f,a x[f,b,a] <= capacity[b]

payload / deadline / 链路冲突 / 多时间步队列:
写成更多线性约束
```

ILP 需要求解器去解，例如 branch-and-bound、cutting planes 等。也就是说：

```text
ILP = 问题表达方式
ILP solver = 真正求解这个表达式的算法/程序
```

### min-cost flow 和 ILP 的区别

两者都能做 assignment，但适合的约束不同。

| 维度 | min-cost flow | ILP |
| --- | --- | --- |
| 核心形式 | 图上的流 | 0/1 变量和线性约束 |
| 速度 | 通常更快、更稳定 | 更重，规模大时可能慢 |
| 适合约束 | 容量、单次匹配、线性边成本 | 复杂逻辑、组合约束、跨时间耦合 |
| 当前用途 | 可扩展静态 assignment optimizer | 未来复杂约束候选方案 |
| 本项目状态 | 已实现 | 尚未实现 |

可以把它们理解成：

```text
min-cost flow = 专用工具，快，适合“谁分给哪个服务槽”
ILP = 通用工具箱，慢一些，但能表达更多规则
```

### 它们的联系

min-cost flow 可以看成 ILP 的一个特殊结构。

也就是说，当前图流问题也能写成 ILP：

```text
x[front, back_slot, action] ∈ {0,1}
```

但因为它具有很规整的“流图”结构，所以没必要上通用 ILP solver。用专门的 min-cost-flow 算法更轻、更快，也更适合先作为系统 baseline。

### `exact cumulative payload` 是什么？

当前 MCF 对 payload 做的是保守 slot 判断：

```text
如果某个 action 的 payload * slot_index 超预算，就不建这条边
```

但真实累计 payload 是多个 action 混合后的总和：

```text
payload(back_A) =
  payload(front_1, B2_RECALL)
+ payload(front_3, B3_TUNED)
+ payload(front_5, B2_RECALL)
```

如果不同 action 的 payload 差异很大，精确累计 payload 就不能只靠 slot index 近似。

例子：

```text
back_A budget = 10000 bytes
B2_RECALL = 5500 bytes
B3_TUNED = 3000 bytes
```

两个 `B2_RECALL` 可能超预算：

```text
5500 + 5500 = 11000
```

但一个 `B2_RECALL` 加一个 `B3_TUNED` 可以：

```text
5500 + 3000 = 8500
```

这种“具体组合的精确总 payload”就是 `exact cumulative payload`。ILP 更适合表达：

```text
sum x[f,b,a] * payload[f,b,a] <= budget[b]
```

### `cross-link conflicts` 是什么？

`cross-link conflicts` 指不同 front/back 连接之间共享同一通信资源，不能简单地看成互不影响。

例子：

```text
front_1 -> back_A
front_2 -> back_B
```

表面上是两个不同 back，但它们可能使用同一个频段、同一中继、同一空中链路区域，导致不能同时满速传输。

更具体地说：

```text
link(front_1, back_A) 和 link(front_2, back_B)
共享 channel_1
```

那么约束可能是：

```text
这两条 link 不能同时选
```

或者：

```text
同时选时 rate 都下降，latency 都上升
```

这种“两个候选边之间互相影响”的约束，不是标准 min-cost flow 最容易表达的；ILP 或 rolling scheduler 更适合。

### `multi-step coupling` 是什么？

当前 assignment 是单轮静态决策：

```text
这一轮有哪些 front 请求？
这一轮 back 有多少容量？
选完就结束。
```

但真实系统是连续时间：

```text
t=1 有一批请求
t=2 又来一批请求
t=3 back_A 还在处理 t=1 的任务
```

于是当前选择会影响未来：

```text
t=1 把 back_A 塞满
→ t=2 back_A queue 还没清空
→ t=2 的 front 请求 deadline 更容易 miss
```

这就是 `multi-step coupling`：不同时间步之间不是独立的，前一步的 queue、payload、占用状态会影响下一步。

这也是为什么后续要接：

```text
rolling-horizon scheduling
```

它的意思是每个时间窗口都重新规划，但规划时要带上历史遗留状态：

```text
当前未完成任务
back queue residual
新到达 front requests
未来短窗口预测
```

### 后续优化方向

当前建议的顺序是：

1. **保留 `min_cost_flow` 作为静态 assignment 主优化器**  
   它已经在 `exp_20260514_003` 中和小规模 `global_matching` 基本对齐，且能扩展到更多 front/back。

2. **加入 rolling-horizon scheduling**  
   从“一轮静态匹配”升级成“多时间步调度”，让 back queue 和未完成任务跨时间继承。

3. **需要时再加 ILP**  
   如果后续实验明确需要精确 cumulative payload、cross-link conflicts、复杂 action 互斥或多时间步强耦合，再实现 ILP。

4. **接入 semantic-gain predictor**  
   让每个 front 在本地 YOLO/proposal 之后，为 `B2_RECALL` / `B3_TUNED` 生成 image-level utility，而不是继续使用 degradation/action 查表先验。

## 二十、`view_complementarity_score(front, back)` 应该怎么得到？

`view_complementarity_score(front, back)` 不是简单的“两个视角越像越好”，也不是“两个视角越不一样越好”。

它应该衡量的是：

```text
front 和 back 是否在看同一个任务相关区域，
并且 back 的观测是否能补上 front 当前观测的缺口。
```

生活类比：

> 两个人找同一辆车。一个人站在车前方但被树挡住，另一个人站在侧后方能看到车身。
> 他们不是视角完全相同，但看的是同一个目标区域，而且第二个人刚好补上第一个人的遮挡。
> 这就是高互补性。

### 20.1 最基本的几何版本

如果每架 UAV 有位置、朝向、相机视场角和任务区域，可以先用几何量构造：

```text
view_complementarity =
  overlap_score(front_fov, back_fov, task_area)
  * baseline_score(front_pose, back_pose)
  * visibility_score(back, task_area)
```

含义：

- `overlap_score`：两个 UAV 是否都覆盖任务区域。没有重叠就很难融合。
- `baseline_score`：两者视角差异是否合适。太近可能信息重复，太远可能不是同一目标。
- `visibility_score`：back UAV 自己是否有较好视线、距离、角度或无遮挡程度。

一个简单版本可以写成：

```text
overlap_score = IoU(front_projected_fov, back_projected_fov, task_roi)
baseline_score = exp(-((baseline - preferred_baseline)^2) / sigma^2)
visibility_score = clamp(back_los_probability * back_image_quality, 0, 1)
```

这个版本适合真实 UAV 有 GPS / pose / heading / FOV 时使用。

### 20.2 基于检测结果的 proposal 版本

在本项目当前 pipeline 里，更现实的时序是：

```text
front/back 各自完成本地 YOLO/proposal
→ 比较 detection/proposal 状态
→ 估计融合互补性
→ 再决定是否传输 rich metadata
```

可以用这些特征：

- `front_low_conf_count`：front 有多少低置信目标，越多说明需要帮助。
- `front_occlusion_score`：front 检测框被遮挡或截断的程度。
- `back_confidence_on_same_roi`：back 在同一区域是否有更高置信检测。
- `proposal_disagreement`：front/back proposal 是否存在有用分歧。
- `proposal_support`：back 是否支持 front 的不确定目标，或发现 front 漏掉的目标。
- `small_object_support`：back 是否对小目标有更好 recall 机会。

一个可解释的手工打分可以是：

```text
view_complementarity =
  w1 * task_roi_overlap
+ w2 * front_uncertainty
+ w3 * back_observation_quality
+ w4 * proposal_disagreement_useful
+ w5 * small_object_support
- w6 * duplicate_view_penalty
```

注意这里的 `proposal_disagreement_useful` 不是“分歧越大越好”。如果两边完全看不同区域，分歧没有意义；只有在任务区域重叠时，分歧才可能表示互补。

### 20.3 当前数据条件下的可行版本

当前仓库还没有真实同步多 UAV 多视角数据。已有 backend-fusion 主要来自 synthetic degradation 和 pseudo multi-view crops。

所以近期最稳妥的实验版本是：

```text
view_complementarity_proxy =
  task_overlap_proxy
  + degradation_complement_proxy
  + proposal_uncertainty_proxy
```

其中：

- `task_overlap_proxy`：用 synthetic crop / task ROI 是否重叠近似。
- `degradation_complement_proxy`：例如 front 是 `occlusion`，back 是 `clean` 或较轻退化，则互补性更高。
- `proposal_uncertainty_proxy`：front 有低置信 proposal 或漏检风险，back 的 proposal 更稳定，则互补性更高。

这不是最终真实多视角几何模型，但可以作为第一版可复现实验。

### 20.4 学习型版本

后续如果有足够数据，可以训练一个 predictor：

```text
input:
  front image / proposal features
  back image / proposal features
  relative pose / distance / heading / FOV
  action id

target:
  realized_delta_quality after fusion
```

输出：

```text
predicted_semantic_gain(front, back, action)
```

此时 `view_complementarity_score` 可以不再是单独手工项，而是被 predictor 学进 `predicted_semantic_gain` 里。

但为了可解释性，建议仍然保留几个显式特征：

```text
task overlap
relative pose / baseline
front uncertainty
back confidence
proposal disagreement
```

### 20.5 推荐的升级路径

不要一步到位上复杂神经网络。建议分三步：

1. **几何 / 规则 proxy**  
   先用 pose、任务区域重叠、degradation complement、front uncertainty 做可解释打分。

2. **proposal-level proxy**  
   在前侧 YOLO/proposal 后，用低置信 proposal、漏检风险、back 支持度构造互补特征。

3. **学习型 predictor**  
   训练模型直接预测 `(front, back, action)` 的 expected fusion gain，再把预测结果交给 `min_cost_flow` 或 ILP。

最终 utility 可以写成：

```text
utility(front, back, action) =
  predicted_semantic_gain(front, back, action)
  + beta * view_complementarity_score(front, back)
  - precision_penalty(action)
  - latency_penalty(front, back, action)
  - payload_penalty(action)
```

如果 predictor 已经直接预测了融合收益，则要避免重复计数：

```text
不要同时把同一类互补信息加进 predicted_semantic_gain 和 view_complementarity_score。
```

---

## 二十一、Proposal ReID、Hard Negatives 与 Proposal-Quality Calibration

### 21.1 为什么 Proposal ReID 可能不如 GT-ROI ReID

GT ROI ReID 用的是标注框区域，框通常更干净、更贴近真实目标。Detector proposal ReID 用的是检测器输出框，里面会混入：

```text
框偏移
背景
遮挡
重复框
低置信误检
同类相似车辆
```

生活化理解：GT ROI 像老师把考试题里真正有用的句子划好了重点；detector proposal 像学生自己从一堆资料里圈重点，圈得不准时会把旁边无关内容也带进来。ReID head 如果直接在这些噪声框上训练，学到的可能不是“同一辆车的身份特征”，而是“这个检测器在这个框附近常见的背景/偏移模式”。

所以 proposal-level 训练不一定自动更好。它更贴近部署分布，但标签更脏、正负边界更模糊。如果没有更强的采样、质量筛选或时序约束，性能可能下降。

### 21.2 Unmatched Hard Negatives 是什么

在 `exp_20260519_004` 中，matched proposal 是与某个 GT box IoU 达到阈值的检测框：

```text
matched_track_id >= 0
```

unmatched proposal 是没有匹配到任何 GT 的检测框：

```text
matched_track_id == -1
```

unmatched hard negatives 的作用是给 ReID 训练加一个额外惩罚：这些背景/误检 proposal 不应该和任何真实身份 embedding 太像。

当前实现的形式可以理解为：

```text
bg_loss = mean(max(0, max_similarity(bg, matched_identities) - margin))
```

总训练损失是：

```text
loss =
  triplet_weight * triplet_loss
  + ce_weight * identity_ce_loss
  + bg_neg_weight * bg_loss
```

它不是一种新的融合策略，只是训练 ReID embedding 时加入的负样本惩罚。推理时的融合逻辑仍然是原来的 ReID-gated semantic support：

```text
B0 base boxes
+ base low-confidence proposals that receive support from source B
```

因此它只能改进“相似度分数是否更可靠”，不能直接解决 proposal 本身质量差、单帧偶然误匹配、或 base 侧根本没有正确 proposal 的问题。

### 21.3 Proposal-Quality Calibration 是什么

Proposal-quality calibration 是在提拔一个低置信 proposal 之前，先估计它“像不像一个值得提拔的真实目标”。它不是 ReID 本身，也不是跨源 association；它是 base 侧 proposal 的准入校准。

生活化理解：ReID 支持像另一个人说“我也看到一个像它的车”；proposal-quality calibration 像先检查本地这张照片里的候选框是不是清楚、完整、位置合理。另一个人支持不能把一张本地模糊错框变成好框。

可用特征包括：

```text
local detection score
box width / height / area / aspect ratio
是否贴边或被截断
与已有 B0 框的 IoU / 距离
NMS 邻域里是否有多个相近候选
proposal score gap
同一位置连续帧是否稳定出现
ReID support similarity
support proposal score
```

一个简单门控可以写成：

```text
promote =
  local_score >= s_min
  and box_area in valid_range
  and not too_close_to_existing_B0
  and reid_similarity >= reid_threshold
  and support_score >= support_min
```

学习型版本则可以训练一个校准器：

```text
p_true = calibrator(proposal_features, reid_support_features)
promote if p_true >= threshold
```

这里的 `p_true` 不是类别置信度，而是“这个 proposal 被提拔后是否会成为 TP、而不是 FP”的概率。对当前项目来说，proposal-quality calibration 的目标是降低 B1 低置信候选带来的 FP 压力，同时尽量保留它提供的 recall headroom。

### 21.4 Track-aware 不是推翻 Appearance-aware

Track-aware association 不是替代外观/ReID，而是在外观分数外面加时间一致性约束。

当前单帧 ReID gate 的形式是：

```text
promote at frame t if
  max_reid_similarity(local_proposal_t, support_proposals_t) >= threshold
```

Track-aware 版本更像：

```text
promote at frame t if
  local proposal has ReID support
  and support is stable across frames t-k ... t+k or recent history
  and the implied local/support tracks are temporally consistent
```

生活化理解：appearance-aware 像看一张照片里两辆车像不像；track-aware 像看一段视频里这两个候选是否一直像同一辆车、是否一起出现/消失、运动是否连续。它不是把外观特征推翻，而是给单帧外观相似度加“别只凭一眼就下结论”的复核。

### 21.5 是否需要 OSNet / ResNet18

OSNet、ResNet18 或其他 CNN ReID backbone 可以作为更强外观 embedding 的后续对照，但不应该在当前阶段直接替代所有逻辑。

当前 YOLO `gem_proj` 的价值是：

```text
复用检测器中间层
额外模型小
更贴近 Jetson/通信系统约束
已经有正结果
```

引入 OSNet / ResNet18 的合理目的应该是验证“瓶颈是不是 embedding 表达能力不足”：

```text
如果 OSNet/ResNet18 明显提升 proposal association 和 fusion F1，
说明当前 YOLO-ReID head 表达能力不够。

如果 OSNet/ResNet18 也只提升 association、不提升 fusion F1，
说明主要瓶颈仍是 proposal 质量、时序一致性或几何定位。
```

因此建议顺序是：

```text
先做 temporal/proposal-quality gate
再把 OSNet/ResNet18 作为 embedding ablation
```

这样可以避免把一个更重的 CNN 引入系统后，仍然无法回答融合失败到底是 embedding 问题，还是 proposal/gate 问题。
