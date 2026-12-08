# Forza Horizon Vision Autopilot

纯视觉闭环驾驶智能体研究项目 —— 仅凭单目前视画面在《极限竞速：地平线》竞速游戏中实现
30–50 m/s 的自动驾驶。网络把单目图像映射到一组物理中间量（车道偏移、按弧长参数化的航点、
速度剖面、轮胎滑移），控制头只读取这些量（detach），从而避免「像素直连踏板」的脆弱闭环。

> 本仓库是一个 **综合工程仓库**，汇总了该项目的源码、数据采集工具、设计文档、研究报告与
> 变更记录。**数据集与训练权重不包含在本仓库中**（体积过大，请见文末说明）。

## 分支与合并全景

![分支与合并全景](https://graph.mindnext.cn/graph/mindnext-ai/forza-horizon-vision-autopilot.svg)

<p align="center">
  <a href="https://mindnext.cn"><img alt="MindNext 官网" src="assets/badges/mindnext-v3.png" height="28"></a>
</p>
<p align="center">
  <a href="https://huggingface.co/LittleTech/forza-horizon-vision-autopilot"><img alt="Hugging Face Model" src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?style=for-the-badge&labelColor=FFD21E&logo=huggingface&logoColor=black"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/LittleTech/forza-horizon-vision-autopilot-dataset"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&labelColor=FFD21E&logo=huggingface&logoColor=black"></a>
</p>
<p align="center">
  <a href="https://github.com/mindnext-ai/forza-horizon-vision-autopilot"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&labelColor=181717&logo=github&logoColor=white"></a>
  &nbsp;
  <a href="https://modelscope.cn/datasets/yuyuggg/ForzaHorizon6"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-Dataset-624AFF?style=for-the-badge&labelColor=624AFF&logoColor=white"></a>
</p>

---

## 目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| `forza-visionai-research/` | 核心研究与实现：模型（v3/v4/v5）、训练、深度/可行驶区域、安全场、驾驶管线、可视化面板等 |
| `智驾数据采集工具/` | 面向游戏的截图/数据采集工具（Python + PyInstaller 打包脚本） |
| `ascii_inside_chinese/` | 采集辅助工具（画面探针 `capProbe`） |
| `docs/` | 设计文档与路线图（v3/v4/v5 设计、可行性评估等） |
| `openpilot-research/` | 对 openpilot 源码的研究与分析 |
| `fh4-data-collection-guide/` | 数据采集指南 |
| `training-guide/` · `running-guide/` | 训练 / 运行指南 |
| `performance-comparison/` | 性能对比 |
| `p0p1-verification-report/` | P0/P1 改进验证报告 |
| `code-review/` | 代码审查记录 |
| `jev-research/` | JEV 相关研究 |
| `one-click-packages/` | 一键部署包 |
| `archive/` | 归档资料 |
| `项目变更全记录.md` | 从立项到当前版本的完整变更记录（按阶段） |
| `日志.txt` | 运行日志 |
| `ui-design-research-report.html` | UI 设计研究报告 |

## 核心能力（forza-visionai-research）

- **几何中间量接口**：单目图像 → 车道偏移 / 弧长航点 / 速度剖面 / 滑移，控制头仅消费这些量。
- **多版本迭代**：`model*.py`、`train*.py`、`drive*.py` 对应 v1 → v5 的演进。
- **感知增强**：深度估计（`depth_v4.py`）、可行驶区域（`drivable_v4.py`）、注意力与 VLA 可视化。
- **安全层**：`safety_field_v4.py`、`safety_v3.py`、`threat_gate_v4.py` 等构成安全场与威胁门控。
- **可视化**：多窗口驾驶舱、VLA 多候选路径、置信度面板（`panels_v4.py`、`ui/dashboard.html`）。

## 效果展示（数据集实拍画面）

以下为数据集中的真实游戏画面——**单目前视视角，即模型的唯一输入**。共约 16 万帧，覆盖 FH5/FH6、
白天/夜间/高速公路/郊野等场景。

<table>
  <tr>
    <td align="center"><img src="docs/images/screenshots/night-01.jpg" width="360"><br><sub>夜间赛道（车灯照明）</sub></td>
    <td align="center"><img src="docs/images/screenshots/night-02.jpg" width="360"><br><sub>夜间弯道</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/screenshots/day-open-road.jpg" width="360"><br><sub>白天开放公路（对向车流）</sub></td>
    <td align="center"><img src="docs/images/screenshots/day-highway-strongwind.jpg" width="360"><br><sub>高速公路（强风提示 · 车流）</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/screenshots/day-country.jpg" width="360"><br><sub>郊野公路</sub></td>
    <td align="center"><img src="docs/images/screenshots/fh6-highway.jpg" width="360"><br><sub>《极限竞速：地平线 6》高速公路</sub></td>
  </tr>
</table>

## 运行时可视化

### 网页仪表盘（方向盘 / 预测轨迹 / 滑移预测）

项目自带驾驶仪表盘 `ui/dashboard.html`，加 `?demo=1` 即可用合成数据离线预览（下图）：

<p align="center"><img src="docs/images/ui/dashboard-demo.png" width="820"></p>

- **转向**：方向盘（实际角度）+ 琥珀色指针（模型指令）+ 误差
- **车辆俯视**：四轮随动转向、滑移（真值 / 预测）
- **预测航点与速度剖面**：未来若干米的航点轨迹与逐点目标车速
- **滑移预测**：t+0 / t+0.5s 预测 vs 真值曲线

### 游戏内叠加层（Python `--overlay`）

运行 `python drive_v4.py --overlay` 时，会在游戏画面上实时叠加：预测路径 / 蓝色引导线、
V4 多候选轨迹（灰）+ 最安全轨迹（绿）、**注意力热力图**（TURBO 伪彩，`--no-heatmap` 关闭）、
安全风险场（世界模型 rollout 未来预判），以及 **SR 环视 / 深度(JET) / 可行驶区域** 面板（`panels_v4.py`）。

<p align="center"><img src="docs/images/ui/panels-demo.png" width="820"><br><sub>面板样式示意（用合成数据渲染，非真实模型推理输出）</sub></p>

## 环境

- Python 3.10+，PyTorch(CUDA)，OpenCV（Windows 10/11）。
- 各子项目依赖见其目录下的 `requirements.txt`。

## 数据集与训练权重（Hugging Face）

由于体积远超 GitHub 限制，数据集与训练权重托管在 Hugging Face：

- 🤗 **训练权重（Model）**：https://huggingface.co/LittleTech/forza-horizon-vision-autopilot
- 🤗 **数据集（Dataset）**：https://huggingface.co/datasets/LittleTech/forza-horizon-vision-autopilot-dataset

数据集以 **packed 形式**（`images_packed_320x180.bin` + `offsets.npy` + `paths.json` + `index.csv`）提供，
与逐张图片等价；其中超大的 `.bin` 为规避上传限制被切分为 `.partNN` 分卷，下载后按
`ls images_packed_320x180.bin.part* | sort | xargs cat > images_packed_320x180.bin` 重组即可。

以下内容 **不在本 GitHub 仓库中**：

- `data/dataset*` —— 采集的训练数据集（GB 级，见上方 HF 数据集）。
- `data/models/` —— 训练权重与检查点（GB 级，见上方 HF 模型）。
- `openpilot/` —— 第三方 openpilot 源码克隆（体积大，含 LFS 对象，请从其官方仓库获取）。

复现流程见 `fh4-data-collection-guide/` 与 `training-guide/`。

## License

本仓库代码采用 MIT 许可（见 `LICENSE`）；相关素材（字体、图表资源）遵循其各自许可。
