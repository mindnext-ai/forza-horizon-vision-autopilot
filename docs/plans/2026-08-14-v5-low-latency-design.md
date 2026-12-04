# V5 低延迟安全规划升级设计（2026-08-14 · 提案待定）

> 状态：**研究 + 方案提案**，未改任何代码。本文档归档近期自动驾驶论文研究结论，
> 并把可落地项映射到现有 V4 架构，供决策后再进入实施。

## 1. 目标与约束

在 RTX 4060 Laptop **8GB** 上，围绕 V4 现有架构做"低延迟 + 安全质量"升级，
**不改原版 / V3 / V4 已稳定的文件逻辑**（新模块一律另起 `*_v5.py` / `*_v5 头`）。

| 约束 | 值 |
|---|---|
| 控制环 | 30Hz → 单帧预算 33ms |
| V4 前向（现状） | ~6–8ms/帧 |
| 世界模型 rollout（现状） | ~7–13ms，10Hz 分摊 |
| 显存 | 峰值 <4GB（当前约 3.6GB） |
| 新增模块单帧增量 | <2ms |
| 训练数据 | 现有 FH4 数据集（13 万帧），优先自监督，避免新标注 |

**当前痛点**（见 `项目变更全记录.md` §44/§46）：刹车率高、速度慢、弯道偏航。
关键结论：**延迟不是瓶颈，瓶颈在规划/安全评估质量**——因此本文档优先
"用低延迟算法换取更高评估质量"，而非单纯压推理时间。

## 2. 论文研究结论（2024–2026）

### A 组：世界模型 + 在线轨迹评估（最契合 V4 安全风险场）

**WoTE — End-to-End Driving with Online Trajectory Evaluation via BEV World Model**
（ICCV 2025，arXiv 2504.01941）——[CVF 开放版](https://openaccess.thecvf.com/content/ICCV2025/html/Li_End-to-End_Driving_with_Online_Trajectory_Evaluation_via_BEV_World_Model_ICCV_2025_paper.html) · [GitHub](https://github.com/liyingyanUCAS/WoTE) · [arXiv](https://arxiv.org/abs/2504.01941)

- 核心：用世界模型预测**未来 BEV/可行驶状态**，然后**在"预测出的未来"上在线评估每条候选轨迹的安全**，选最安全一条。
- 与项目的对应：正是 V4「安全风险场 + rollout」的学术化版本。区别在于项目的 rollout
  只在潜空间预测 `z` 再解码几何轨迹；WoTE 预测的是**未来可行驶走廊/占用**，评估依据更物理。

**LiDAR Dreamer — Efficient World Model for Autonomous Racing with Cartesian-Polar
Encoding and Lightweight State-Space Cells**（MDPI 2025）——[原文](https://www.mdpi.com/2078-2489/16/10/898)

- 专门针对**竞速（autonomous racing）**，与 FH4 场景同构。
- 两个可借鉴点：**(a) Cartesian-Polar 混合编码**（弯道用极坐标，缓解远点横向偏移恒饱和）；
  **(b) 轻量状态空间单元（SSM）替代 RNN** 做世界模型。

### B 组：概率规划 / 多候选轨迹（项目已部分实现，可深化）

**DiffusionDrive / DiffusionDriveV2**（CVPR 2025 Highlight）——[CVF 开放版](https://openaccess.thecvf.com//content/CVPR2025/html/Liao_DiffusionDrive_Truncated_Diffusion_Model_for_End-to-End_Autonomous_Driving_CVPR_2025_paper.html) · [hustvl/DiffusionDrive](https://github.com/hustvl/diffusiondrive) · [DiffusionDriveV2](https://github.com/hustvl/DiffusionDriveV2)

- 截断扩散（从确定性锚点出发，仅 2 步去噪）→ 10× 提速。V2 加入 RL 约束。
- 项目现状：`trajectory_head_v4.py` 已用"可学习锚点 + 相对偏移"实现确定性版。

**VADv2 — Probabilistic Planning**（arXiv 2402.13243）——[arXiv](https://arxiv.org/abs/2402.13243)

- 动作建模为轨迹分布 + 场景约束。项目已实现软目标置信度（KL），基本对齐。

**Trajectory Mamba**（CVPR 2025）——[CVF 开放版](https://openaccess.thecvf.com//content/CVPR2025/html/Huang_Trajectory_Mamba_Efficient_Attention-Mamba_Forecasting_Model_Based_on_Selective_SSM_CVPR_2025_paper.html)

- Selective SSM（Mamba）做轨迹时序预测，线性复杂度、低延迟。

### C 组：低延迟 VLA 推理（快慢异步解耦）

**Think at 5 Hz, Act at 20 Hz — Asynchronous Fast-Slow VLA**（arXiv 2607.15621）——[arXiv](https://arxiv.org/abs/2607.15621) · [HF Papers](https://huggingface.co/papers/2607.15621)

- "想"（慢，5Hz，VLA/规划/世界模型）与"做"（快，20Hz，只跑控制）异步解耦。
- 项目现状：主前向 30Hz、rollout 10Hz 已隐式快慢分离，可正式化。

**FastDriveVLA / FlashDriveVLA**（小鹏 + 北大，AAAI 2026）——[小鹏官方](https://www.xiaopeng.com/news/company_news/5526.html) · [机器之心](https://cloud.tencent.com.cn/developer/article/2615389)

- 为 VLA 定制**视觉 token 剪枝**降延迟。项目 VLA 只用 16 个空间 token 已高效；
  但**骨干仍全分辨率 ResNet-18**，是前向开销大头。

**FlashDrive**（arXiv 2608.12932）——[arXiv](https://arxiv.org/abs/2608.12932)

- Flash VLA 推理（token/缓存优化），与 FastDriveVLA 同源。

### D 组：Token 瓶颈 / 状态空间效率（可选深化）

- **NTR — Neural Token Reconstruction**（arXiv 2605.31116）——[arXiv](https://arxiv.org/abs/2605.31116)：场景 token 瓶颈的神经重建。
- **DETR-Mamba / DSFMamba**——[DETR-Mamba](https://dr.ntu.edu.sg/entities/publication/9a166048-5648-4b68-9480-71f7f7742aad)：SSM 做实时检测/流式感知，线性复杂度。

## 3. 筛选标准（4060 落地）

1. 单帧增量延迟 <2ms（预算 33ms 内余量充足）；
2. 显存 <4GB；
3. 训练成本：优先"现有 13 万帧自监督"，其次"少量重训"，避免"需新标注"；
4. 命中痛点（刹车率 / 速度 / 弯道偏航）。

## 4. 方案（按优先级）

### P0-1：世界模型升级为"可行驶走廊/占用预测" + 在线轨迹评估（WoTE-lite）⭐ 最推荐

- **做什么**：把 `world_model_v4.py` 的 rollout 从"预测潜特征 `z` → 解码几何轨迹"，
  升级为"预测**未来可行驶走廊边界/占用**"；`safety_field_v4.py` 评估候选轨迹时，
  改在**预测出的未来走廊**上算"压线/贴墙"风险，而非当前几何。
- **为什么**：直接命中"刹车率高 + 弯道偏航"——评估依据从"当前几何猜测"变成
  "预测未来是否出走廊"，误刹显著下降。
- **延迟**：走廊头是轻量 MLP，rollout 5 步仍 <2ms 增量。
- **训练**：用现有 `norm_line + 航点` 生成走廊伪标签（自监督，无需新标注），
  与 V4 设计文档 §V4.4「可行驶走廊端到端」一致。

### P0-2：正式化"快慢异步"推理（Think 5Hz / Act 30Hz）

- **做什么**：把「风险场评分 + 世界模型 rollout + YOLO 危险度」统一归到 **5Hz 慢路径**；
  **30Hz 快路径**只跑主模型前向，用慢路径缓存的"安全轨迹 + 刹车指令"做控制，
  中间帧用线性插值/EMA 平滑。
- **为什么**：命中"低延迟"诉求，每帧算力集中到主控制；慢路径频率虽降但质量可更高。
- **延迟**：快路径 <8ms；慢路径预算 200ms 内自由发挥。
- **风险**：需处理"慢规划快执行"的相位差（论文已论证可行）。

### P1-1：世界模型 GRU → 轻量 SSM/Mamba 单元（LiDAR Dreamer 式）

- **做什么**：`WorldModelV4` 的 `GRUCell` 换成 64 维轻量 SSM 单元。
- **为什么**：rollout 长时预测更稳（缓解"远点出走廊"误判），几乎不增算力。
- **训练**：与现有自监督下一帧损失兼容，需重训世界模型部分。

### P1-2：Cartesian-Polar 混合编码（竞速场景极坐标）

- **做什么**：候选轨迹/走廊**近场笛卡尔、远场/弯道极坐标**，缓解"远点横向偏移随弧距
  增大而恒饱和"（§46 记录的结构性误判根因之一）。
- **训练**：仅改坐标层 + 轻量重训候选头。

### P2-1：候选轨迹时序用 Trajectory Mamba（SSM 替代 MLP）

- 9 航点之间用 Selective SSM 建模，多模态轨迹更平滑、省参。

### P2-2：骨干 token 剪枝 / NTR（进一步压缩）

- 若后续想把 30Hz 前向压到 4ms 以内再考虑；当前非必需。

### 明确不做（4060 不划算）

- 重型世界模型（EponaV2 / UniDWM / DriveWAM / GAIA-1 级）：参数量/显存/训练成本不匹配 8GB。
- 完整多步扩散采样：确定性锚点 + 2 步截断是上限，再堆步数纯烧算力。

## 5. 与现有 V4 代码的映射

| 方案 | 新增/改动文件（另起，不改 V4 原文件） | 对齐论文 |
|---|---|---|
| P0-1 | `corridor_world_v5.py`（走廊预测 WM）、`safety_field_v5.py`（未来走廊评估） | WoTE |
| P0-2 | `drive_v5.py`（快慢双环编排，复用 drive_v4 主循环） | Think5Hz/Act20Hz |
| P1-1 | `world_model_v5.py`（SSM 单元，替换 GRU） | LiDAR Dreamer |
| P1-2 | `trajectory_head_v5.py`（CartPolar 坐标层） | LiDAR Dreamer |
| P2-1 | 候选头内 SSM 层 | Trajectory Mamba |
| P2-2 | 骨干 token 剪枝 hook | FastDriveVLA / NTR |

> 原则沿用 V3/V4：新模块零门控/零初始化，加载 `model_v4_35/40.pt` 时行为恒等；
> 主输出 40 维布局不变。

## 6. 延迟预算（RTX 4060 8GB）

| 模块 | 现状 | 升级后 |
|---|---|---|
| 主前向（快路径 30Hz） | ~6–8ms | <8ms（不变或更低） |
| 走廊预测 WM rollout（慢路径 5Hz） | ~7–13ms | <15ms（预算 200ms 内） |
| 风险场评估（未来走廊版） | <0.1ms | <0.5ms |
| 合计最坏 | ~17ms | <20ms（预算 33ms，仍有余量） |

## 7. 分阶段实施（每步独立可验证）

1. **V5.1（本次提案）**：研究归档 + 本设计文档，零代码改动。
2. **V5.2**：P0-2 快慢异步（不改模型，最安全，先落地验证收益）。
3. **V5.3**：P0-1 走廊预测世界模型 + 未来走廊评估（伪标签自监督训练）。
4. **V5.4**：P1-1/P1-2（SSM 世界模型 + CartPolar），随 P0-1 一起重训。
5. **V5.5（按需）**：P2-1/P2-2。

## 8. 验证计划

- 权重加载：`model_v4_*.pt` 0 缺失 / 0 多余，新模块零门控下主输出恒等（数值级测试）。
- 回归：`test_v4.py` 47/47、`test_v3.py` 68/68 不倒退。
- 真实帧刹车率抽样（`code-review/brake_rate_sample.py`，17/18 段各 64 帧）：
  目标较当前 ~3.9% 不升高，且大弯偏航率下降。
- 延迟基准：快路径 <8ms、慢路径 <200ms，30Hz 控制环不掉帧。
- OA 套件（`oa_validate.py`）全绿后再提升权重到 `data/models/run_v5`。

## 9. 待决策

- 是否按 P0-1 + P0-2 进入实施（推荐），还是先只做 P0-2（零重训、最快见效）？
- 版本命名：延续 `run_v5` 产物目录，还是并入 `run_v4` 续训？
