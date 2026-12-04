<div align="center">

<h1><em>Seeing Is Not Driving</em>：<br>把几何量当作高速竞速游戏中的控制接口</h1>

<p align="center">
  <a href="docs/Seeing%20Is%20Not%20Driving-Geometry%20as%20a%20Control%20Interface%20in%20a%20High-Speed%20Racing%20Game.pdf"><img src="https://img.shields.io/badge/Report-PDF-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="技术报告"></a>
  <a href="data/models/model_30.pt"><img src="https://img.shields.io/badge/Weights-v18.3-FFD21E?style=flat-square" alt="发布权重"></a>
  <a href="https://modelscope.cn/datasets/yuyuggg/ForzaHorizon6"><img src="https://img.shields.io/badge/Dataset-ModelScope-624AFF?style=flat-square" alt="ModelScope 数据集"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?style=flat-square&logo=windows&logoColor=white" alt="仅支持 Windows">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache--2.0-D22128?style=flat-square" alt="Apache 2.0"></a>
  <a href="NOTICE"><img src="https://img.shields.io/badge/Assets-CC%20BY--NC%204.0-EF9421?style=flat-square" alt="CC BY-NC 4.0"></a>
</p>

[🇬🇧 English](README.md) · **🇨🇳 中文**

***《极限竞速：地平线 6》中的纯视觉闭环驾驶智能体，仅凭单目前视画面在 30–50 m/s 的速度下驾驶。***

**这个网络从不把像素直接送到踏板上。** 它把单目前视图像映射到一组物理中间量——车道偏移、按弧长参数化的航点、速度剖面、轮胎滑移——控制头**只**读取这些量（且是 detach 的），外加当前车速。

<p align="center">
  <img src="docs/figures/animation_edited.gif" width="720" alt="闭环驾驶，画面上叠加模型预测的航点链">
</p>

<p align="center"><em>闭环驾驶实况。绿/蓝色链条是网络自己预测的路径，实时投影回游戏画面。</em></p>

</div>

> [!IMPORTANT]
> **非官方同人研究项目。**《极限竞速：地平线 6》由 Playground Games 开发、Xbox Game Studios 发行；游戏本体及本仓库中出现的一切游戏画面版权均归 Microsoft Corporation 及其授权方所有。本项目与上述任何一方均无隶属或背书关系。详见[许可与版权归属](#license)。

## 📰 更新

- **2026/07/26** —— 首次公开发布：`drive.py` 闭环驾驶程序、发布权重（`model_30.pt`，v18.3）、技术报告与全部图表。

## 📑 目录

[摘要](#abstract) · [几何接口](#interface) · [实验结果](#results) · [仓库结构](#layout) · [环境要求](#requirements) · [游戏内设置](#game-setup) · [运行](#running) · [训练](#training) · [局限性](#limitations) · [引用格式](#cite) · [许可](#license)

---

<a id="abstract"></a>

## 🎯 摘要

网络把单目前视图像映射到一组**物理中间量**——车道偏移、按弧长参数化的航点、速度剖面、轮胎滑移——控制头**只**读取这些量（且是 detach 的），外加当前车速。训练数据混合了游戏 AI（"安娜"）与人类手柄录制；两者的转向单位通过在各自数据上独立拟合、随速度变化的映射对齐。

同一套权重、不加任何按车调参，智能体在性能指数（PI）344–829、覆盖全部三种驱动形式（含训练中从未出现的四驱）的三台车上，于逐段匹配的 29 km 赛道上跑出**游戏 AI 平均速度的 84–92%**。

消融实验支持的机制很窄，也正是报告标题的来源：

> 几何接口的作用不在于**获得**对道路的理解，而在于**迫使控制器必须经由这种理解去行动**。

关掉赛车线 HUD 后，几何接口策略只损失 9% 的速度，而特征直连的对照组损失 82–89%——但它们**预测出的道路几何几乎没有变化**。「看见路」和「能在路上开」被拆开了，区别就在于控制器是否被强制经由它所看见的东西行动。

这是一项游戏内、可复现的研究，不是通用自动驾驶方案。请参阅[局限性](#limitations)。

---

<a id="interface"></a>

## 🧭 几何接口

<p align="center">
  <img src="docs/figures/model.png" width="760" alt="网络结构与几何接口">
</p>

主干是在 ImageNet 上预训练的 **ResNet-18**，输入为 3 帧堆叠（320×180，间隔 0.1 s，因此观测覆盖 0.2 s 的历史），后接共享的 256 维 `fc1`。各头在两个不同位置接出主干，而这个区别正是整个论证的支点。

| 接出点 | 头 | 输出 | 是否看到车速 |
| --- | --- | --- | --- |
| **早接**（仅 `fc1`） | `line` | 相对赛车线的车道偏移（3 路：当前、+0.5 s、+1.0 s） | ✗ |
| **早接**（仅 `fc1`） | `wp` | 弧长 8/12/17/23/30/40/52/66/85 m 处的 9 个航点 | ✗ |
| 晚接（`fc1` + 状态） | `wpspeed` | 各弧长处的速度，以当前车速为锚的残差 | ✓（有意为之） |
| 晚接（`fc1` + 状态） | `slip` | 轮胎滑移，前/后轴 × {0, 0.25, 0.5} s，且以上一动作为条件 | ✓ |
| 晚接（`fc1` + 状态） | `steer`、`throttle` | 直接 BC 头——**从不用于驾驶** | ✓ |
| — | **`ctrl`** | **部署时真正输出的转向与油门/刹车** | ✓（仅车速） |

由于 `line` 与 `wp` 在状态拼接**之前**分叉，路径形状不可能学到"低速 ⇒ 急弯"这条捷径：预测路径时它从未见过速度。

驾驶时 `ctrl` 只收到 `[line, waypoints, wpspeed, slip]`（detach）加上当前车速，从不接触原始视觉特征；转向与油门由两个独立 MLP 分别产生。直接 `steer`/`throttle` 头的唯一作用是塑造表征。

另有三项针对视觉捷径的设计：航点按**弧长**而非时间参数化、训练时随机化 `prev_throttle` 与 `accel_z`、以及由几何量驱动的速度目标——让刹车成为预测速度剖面的函数，而不只是 HUD 外观的函数。

### 👁️ 几何头在看哪里

<table>
<tr>
<td width="50%"><img src="docs/figures/001414_attn_wp_lat_clean.png" alt="横向航点头的注意力"></td>
<td width="50%"><img src="docs/figures/001128_attn_wp_spd_clean.png" alt="航点速度头的注意力"></td>
</tr>
<tr>
<td><em>横向航点头：注意力落在前方道路与赛车线标记上，而不是天空、桥梁或植被。</em></td>
<td><em>高速直道上的航点速度头：注意力伸得更远，并沿着道路走廊铺开，与"目标取决于更前方状况"一致。</em></td>
</tr>
</table>

基于梯度的注意力图，红色为正贡献、蓝色为负，取自部署模型。

> [!NOTE]
> **仅作定性示意。** 这一类显著性方法已知能通过肉眼检查却通不过随机化 sanity check，因此报告中的任何结论都不依赖它们。

### 🛣️ 真实照片上的零样本迁移

<p align="center">
  <img src="docs/figures/kitti_wp_clean.png" width="680" alt="在 KITTI 图像上零样本预测的航点链">
</p>

模型完全在游戏画面上训练，不经任何微调直接作用于一张 KITTI 照片，航点头依然沿道路铺出一条路径：跟随右弯，直到 85 m 远处仍保持在车行道内。相机高度、俯仰与 FOV 是手工设定以逼近游戏内视角的，结果对这些参数敏感；这只是单帧示例，也没有真值可比。它说明网络学到的道路几何不完全是游戏渲染的产物——但**不是**真实世界驾驶能力的证据。

---

<a id="results"></a>

## 📊 实验结果

### 零样本跨车迁移

同一套权重、同一套执行器标定，在逐段匹配的约 29 km 全程赛道上，用空间树裁剪到双方共同覆盖的路段。

| 车辆 | PI | 驱动 | 安娜 (m/s) | 模型 (m/s) | **速度比** |
| --- | --- | --- | --- | --- | --- |
| 3123（训练集内） | 714 | 后驱 | 47.2 | 41.1 | **87%** |
| 3851（分布外） | 344 | 前驱 | 35.3 | 32.6 | **92%** |
| 3891（分布外） | 829 | **四驱（未见过）** | 52.2 | 43.6 | **84%** |

按前方曲率分箱后，最弱的区间是**直道**（83–89%），而不是弯道（R ≈ 100 m 处 94–103%）。这是迁移能力的存在性证据，而非规律性趋势：n = 3 台车、每台一次配对跑，无误差棒。

<p align="center">
  <img src="docs/figures/fig8_full_course.png" width="820" alt="逐车全程对比，路线已匹配">
</p>

### 消融：几何接口到底买到了什么

四个变体共享随机种子、代码与数据，只有控制接口不同。`full` = 几何接口（部署版），`abl_a`/`abl_b` = 特征直连（`ctrl` 读 `fc1` 特征）。

**完赛情况**（由人工观察判定）：

| 车辆 | `full` | `full_notf` | `abl_a` | `abl_b` |
| --- | --- | --- | --- | --- |
| 3123 PI 714 后驱（训练车） | ✓ | ✓ | ✓ | ✓ |
| 3851 PI 344 前驱 | ✓ | 需人工介入 | 需人工介入 | 需人工介入 |
| 3891 PI 829 四驱 | ✓ | ✓ | ✘ 首弯即失控 | ✘ 首弯即失控 |

**关掉赛车线 HUD**（每个变体以自身为对照，统一取 12.8 s 窗口）：

| 变体 | HUD 开 | HUD 关 | 损失 | 预测道路可达距离 |
| --- | --- | --- | --- | --- |
| `full` | 29.7 m/s | 27.1 m/s | **−9%** | 77.1 → 69.7 m |
| `abl_a` | 30.2 m/s | 5.4 m/s | **−82%** | 79.5 → 75.1 m |
| `abl_b` | 31.3 m/s | 3.3 m/s | **−89%** | 20.5 → 13.1 m |

`abl_a` 对前方道路的感知毫发无损，驾驶能力却塌了 82%。它也不是因为没有输入而滑行到停：它在 27% 的帧上踩刹车，而 `full` 只有 16%。撤掉 HUD 并没有让那个控制器失去信号，而是给了它一个被解读为"该减速"的信号。

> [!WARNING]
> **反向证据也要摆出来。** 在跟线精度上几何接口并不赢：分布外 `abl_a` 跟赛车线更紧（|line| 0.224 对 0.303）却依然失败；分布内 `abl_b` 更贴近安娜实际驶过的路径（0.57 m 对 0.94 m）却慢了 3.7 m/s。几何接口获胜的每一个维度都是闭环失败或速度维度；落败的每一个维度都是分布内的路径指标。

**学出来的控制头是否真的承重？** 用无参数控制器替换 `ctrl`、喂同样的预测量，结果一分为二：跟踪速度剖面的纵向控制能跑完 29 km（29.6 m/s，对 `full` 的 41.1——所以 `ctrl` 的油门是在**已经可驾驶**的剖面之上做速度精修）；而固定增益的纯跟踪（pure pursuit）在第 3 个弯就冲出赛道，且转向量远未打满——它是转向不足，不是失去抓地。`ctrl` 的**转向**做到了固定参数几何跟踪器做不到的事。

<p align="center">
  <img src="docs/figures/fig6_pace_vs_tracking.png" width="620" alt="各变体的速度与跟线精度">
</p>

完整推导、转向单位对齐（`steer_map`）、被实验否决的假设、以及离线标定附录，都在[技术报告](docs/Seeing%20Is%20Not%20Driving-Geometry%20as%20a%20Control%20Interface%20in%20a%20High-Speed%20Racing%20Game.pdf)中。

---

<a id="layout"></a>

## 📁 仓库结构

```
scripts/
  drive.py        实时闭环：画面捕获 + 遥测 -> ctrl 头 -> 虚拟手柄
  model.py        DrivingNet：ResNet-18 主干、几何头、detach 的 ctrl 头
  train.py        训练脚本（参考用；需要录制数据集，本发布不含）
  ui/
    dashboard.html  浏览器实时仪表盘（转向、踏板、滑移、航点剖面）
data/
  models/
    model_30.pt      发布权重（v18.3，变体 "full"）
    meta.json        输入尺寸、输出布局、弧长、归一化除数
  steer_calibration.json  对游戏转向死区与响应曲线求逆
  steer_map.json          安娜 <-> 人类手柄转向单位换算 rho(v)
  overlay_cam.json        叠加层相机位姿（高度/后移/俯仰/FOV）
docs/
  *.pdf           技术报告
  figures/        上文使用的图
```

---

<a id="requirements"></a>

## 🪜 环境要求

### 硬件 / 系统

- **Windows 10/11。** `drive.py` 使用 Windows Graphics Capture API 与 Win32 窗口句柄，仅支持 Windows。
- 强烈建议使用 CUDA 显卡。控制环跑在 30 Hz，虽会自动回退 CPU，但基本慢到开不了车。
- 同一台机器上安装并运行《极限竞速：地平线 6》。

### 1. ViGEmBus 驱动（必装）

智能体通过**虚拟 Xbox 360 手柄**输出动作。没有该驱动时 `drive.py` 会打印 `虚拟手柄失败 / 请安装 ViGEmBus` 并退出。

1. 从 [ViGEmBus releases 页面](https://github.com/nefarius/ViGEmBus/releases)下载最新的 `ViGEmBus_Setup_x64.msi`。
2. 安装后**重启电脑**。

### 2. 克隆仓库并安装 Python 依赖

```bash
git clone https://github.com/Ayin1412/ForzaHorizon6-VisionAI.git
```

Python 3.10+ 即可（开发环境为 3.12）。先按显卡驱动选择对应 CUDA 版本的 PyTorch：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

然后装其余依赖：

```bash
pip install -r requirements.txt
```

顺序不能反——先从 CUDA 源装 PyTorch，否则 pip 会把 `torch` 解析成纯 CPU 版的轮子，30 Hz 的控制环根本跟不上。

### 3. 以管理员身份运行终端

`keyboard` 需要注册全局底层键盘钩子（F9 热键），虚拟手柄也要能作用到前台游戏窗口。如果游戏是提权运行而终端不是，按 F9 会毫无反应。

---

<a id="game-setup"></a>

## 🎮 游戏内设置

### 视频设置

捕获链路无论抓到什么都会缩放到 320×180，但窗口必须可被逐窗口捕获，且宽高比要与训练一致。

| 项目 | 取值 | 原因 |
| --- | --- | --- |
| 分辨率 | **1280 × 720** | 16:9，与训练时的捕获一致；分辨率低，30 Hz 捕获开销小 |
| 显示模式 | **窗口化**（或无边框窗口）——**关闭全屏** | 独占全屏会破坏逐窗口捕获，并抢走叠加层的焦点 |
| 垂直同步 / 帧率上限 | 约 60 fps | 控制环按 0.1 s 间隔取 3 帧堆叠，帧时间剧烈抖动会扭曲运动线索 |

窗口标题必须包含 `--window-name` 指定的字符串（默认 `Forza Horizon`）。

### 遥测 —— "数据输出 (Data Out)"

设置 → **抬头显示与游戏** → **数据输出**：

| 字段 | 取值 |
| --- | --- |
| 数据输出 | **开启** |
| IP 地址 | `127.0.0.1` |
| 端口 | `5606` |

`drive.py` 绑定 UDP `0.0.0.0:5606`，并按地平线的 "Sled + Dash" 包格式解析：车速、纵向加速度、轮胎滑移、转速/挡位、专家自身的输入，以及 `NormalizedDrivingLine`。包长度不匹配时会被静默丢弃，车也就不会动——先检查端口。

### 难度与辅助

<p align="center">
  <img src="docs/figures/setting_1.jpg" width="760" alt="发布模型所用的难度设置">
</p>

| 项目 | 取值 |
| --- | --- |
| 智能车手难度 | 熟练者 |
| 驾驶辅助预设 | 自定义 |
| 刹车 | 开启防抱死系统 |
| 转向 | **标准** |
| 牵引力控制系统 | 开启 |
| 稳定控制系统 | 开启 |
| 换挡 | **自动** |
| **行驶路线** | **全程** |
| 损坏及轮胎损耗 | 外观 |
| 倒转 | 开启 |
| 起跑控制 | 开启 |

> [!IMPORTANT]
> 其中两项不是装饰。**换挡必须为"自动"**——智能体只输出转向和油门/刹车，没有挡位输出。**行驶路线 = 全程**是发布模型训练与评测时的条件；你也可以关掉，`full` 依然能开（这正是报告 §5.4），代价约是 9% 的速度。

### 高级控制 —— 死区

<p align="center">
  <img src="docs/figures/control_setting.jpg" width="760" alt="发布模型所用的高级控制设置">
</p>

`data/steer_calibration.json` 的作用是**对游戏的转向响应曲线求逆**，因此它只在测量时的轴设置下成立。请严格对齐：

| 轴 | 响应区起点 | 响应区终点 |
| --- | --- | --- |
| 转向 | 0 | 100 |
| 加速 | 0 | 100 |
| 减速 | 0 | 100 |
| 离合器 | 10 | 100 |
| 手刹 | 15 | 100 |

转向线性度 **50**，振动等级 0.5。

如果改了这些数值，标定就不再描述游戏本身，转向会被系统性地打少或打多；此时要么去掉 `--steer-calib`（模型直接用 `ctrl` 原始输出驾驶），要么重新标定。

---

<a id="running"></a>

## 🚀 运行

启动游戏，进入自由驾驶或比赛，然后在 `scripts/` 目录下：

```bash
python drive.py --model-dir ../data/models --broadcast --overlay
```

正常启动会依次打印：权重路径、`设备: cuda`、转向标定路径、仪表盘地址、`遥测: UDP 0.0.0.0:5606`。

接着：

1. 上车，确认比赛/驾驶处于进行状态（`IsRaceOn`；暂停或在菜单里模型不会动作）。
2. 把焦点切回游戏窗口。
3. 按 **F9** 交出控制权。再按一次收回——释放时手柄会被复位到中位。
4. 在终端按 **Ctrl+C** 退出；退出时手柄一定会被复位。

> [!TIP]
> 按 F9 之前，控制环仍在以 `[观察]` 模式运行：照常推理、打印、驱动叠加层和仪表盘，但不向手柄发送任何指令。这是检查配置是否正确的正确姿势。

### ⌨️ 快捷键

| 按键 | 作用 |
| --- | --- |
| **F9** | 切换 AI 接管（可用 `--toggle-key` 改） |
| F2 / F3 | 叠加层相机俯仰 −0.5° / +0.5° |
| F4 / F5 | 叠加层相机高度 −0.3 m / +0.3 m |
| F6 / F7 | 叠加层相机 FOV −2° / +2° |
| F8 | 保存相机位姿到 `data/overlay_cam.json` |
| Ctrl+C | 退出 |

F2–F8 仅在带 `--overlay` 时有效。叠加层把预测的航点链画到游戏窗口上——它是用手工设定的相机位姿把模型输出投影出来的，所以第一次用 F2–F7 对齐一次、F8 保存即可。

### 📈 实时仪表盘

带 `--broadcast` 时，浏览器打开 **<http://127.0.0.1:8777/>**。它以 SSE 按控制频率推送，展示：指令转向 vs. 实际转向、油门/刹车指令与游戏自身踏板通道的对比、四轮滑移（预测 vs. 遥测），以及预测航点链及其速度剖面。

### ⚙️ 命令行参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--window-name` | `Forza Horizon` | 游戏窗口标题的子串 |
| `--model-dir` | `../data/models` | 存放 `meta.json` 与 `model_*.pt` 的目录 |
| `--model-file` | *(取编号最大)* | 指定某个权重文件 |
| `--telemetry-ip` / `--telemetry-port` | `0.0.0.0` / `5606` | 数据输出的 UDP 绑定 |
| `--control-hz` | `30` | 控制环频率 |
| `--toggle-key` | `f9` | 接管热键 |
| `--steer-calib` | `../data/steer_calibration.json` | 响应曲线求逆；文件不存在则跳过 |
| `--overlay` | 关 | 在游戏窗口上绘制预测轨迹 |
| `--broadcast` / `--broadcast-port` | 关 / `8777` | 启动实时仪表盘 |
| `--min-brake-speed` | `3.0` | 低于此速度不再刹车（避免停在原地起不来） |
| `--slow-brake-speed` | `25.0` | 低于此速度启用低速油门/刹车整形 |
| `--slow-accel-scale` / `--slow-brake-gain` | `0.9` / `1.1` | 低速油门衰减 / 刹车增益 |

### 🔧 常见问题

| 现象 | 原因 |
| --- | --- |
| 启动时 `虚拟手柄失败` | 没装 ViGEmBus，或装完没重启 |
| 按 F9 毫无反应 | 终端没有以管理员身份运行 |
| 车速一直为 0、没有 `[观察]` 输出 | 数据输出没开、端口不对，或包格式不匹配 |
| 车一直抽搐或转向不足 | 死区/线性度设置与 `steer_calibration.json` 不一致 |
| 捕获始终起不来 | 游戏处于独占全屏，或窗口标题不含 `--window-name` |
| 叠加轨迹浮在路面上方/下方 | 相机位姿没对齐——用 F2–F7 调整后 F8 保存 |

---

<a id="training"></a>

## 🔬 训练

### 数据集

训练数据池——清洗后 842,592 帧、来自 33 段录制，其中安娜占 69.4%、人类占 30.6%——托管在 ModelScope，**需申请获取**：

<p align="center">
  <a href="https://modelscope.cn/datasets/yuyuggg/ForzaHorizon6"><b>modelscope.cn/datasets/yuyuggg/ForzaHorizon6</b></a>
</p>

请在 ModelScope 上提交申请，按申请人逐个开放。该数据集与本仓库其余非代码产物适用同一条款（[CC BY-NC 4.0](#license)），且其内容为受版权保护的游戏画面——使用前请先阅读[许可与版权归属](#license)。

### 运行训练脚本

```bash
python train.py --dataset-dir ../data/dataset --out-dir ../data/models/run --epochs 30 --batch-size 32
```

`train.py` 需要按 ModelScope 发布版组织的 `index.csv` + `images/`，以及脚本开头的 session 登记表（标注每段录制的驾驶者是安娜还是人类，以及路径标签是否可靠）。未登记的 session 会被直接拒绝而不是悄悄混进来，所以如果你要加入自己的录制，必须先登记。

用于产出这些录制的录制工具**不在**本次发布中。

### 发布权重

`data/models/model_30.pt`（v18.3，变体 `full`）：Adam、学习率 1e-4、`ReduceLROnPlateau`（factor 0.5，patience 3）、batch 128、30 epoch、seed 42、逐头加权 L1、teacher forcing 0.5，并对过弯、刹车、低速与偏离赛车线的帧做过采样。验证集取每段录制的最后 15%，并在其前留出 2% 的时间间隔。

---

<a id="limitations"></a>

## ⚠️ 局限性

报告中列了十二条，以下是运行之前最该先知道的几条。

1. 智能体**全程慢于专家**——训练是纯行为克隆，没有 DAgger，也没有强化学习微调。
2. **每个变体都只有单种子、单次运行。** 没有重复、没有误差棒、没有种子扫描。可信的结论是那些差异表现为"完赛失败"或"数 m/s 速度差"的，而不是 |line| 小数点后第三位的。
3. 跨车证据只有 **n = 3 台车**、每台一次配对跑；每条评测赛道约四分之三的路段在训练录制中出现过，所以这些跑测的是跨**车辆**迁移，而非跨**路线**迁移。
4. 没有训练严格意义上的 PilotNet 变体——特征直连的消融隔离的是**接口**，同时固定了表征的训练信号；因此本报告并未正面测量经典的端到端 BC。
5. 完赛与否由人工观察判定，不是自动判据。
6. 远视界速度剖面对刹车与加速都表达不足（仅达标注减速量的 47–70%），这与直道上观察到的速度损失一致。
7. 结果只适用于这款游戏和这些赛道。没有真实车辆，也没有标准驾驶基准。

---

<a id="cite"></a>

## 📖 引用格式

如果本工作对你有帮助，请引用技术报告。仓库内附有机器可读的 [`CITATION.cff`](CITATION.cff)，GitHub 的 "Cite this repository" 按钮会直接生成下列条目。

**纯文本**

> Li, W. (2026). *Seeing Is Not Driving: Geometry as a Control Interface in a High-Speed Racing Game* [Technical report]. https://github.com/Ayin1412/ForzaHorizon6-VisionAI

**BibTeX —— 技术报告**

```bibtex
@techreport{li2026seeing,
  author      = {Li, Wenhao},
  title       = {Seeing Is Not Driving: Geometry as a Control Interface
                 in a High-Speed Racing Game},
  institution = {Independent research},
  year        = {2026},
  month       = {7},
  url         = {https://github.com/Ayin1412/ForzaHorizon6-VisionAI}
}
```

**BibTeX —— 代码与发布权重**

```bibtex
@software{li2026fh6visionai,
  author  = {Li, Wenhao},
  title   = {{FH6 VisionAI}: Geometry as a Control Interface
             in a High-Speed Racing Game},
  version = {v18.3},
  year    = {2026},
  url     = {https://github.com/Ayin1412/ForzaHorizon6-VisionAI},
  license = {Apache-2.0}
}
```

设计所依托的相关工作：PilotNet (Bojarski et al., 2016)、DeepDriving (Chen et al., 2015)、Learning by Cheating (Chen et al., 2019)、Causal Confusion in Imitation Learning (de Haan et al., 2019)、GT Sophy (Wurman et al., 2022)。完整参考文献见技术报告。

---

<a id="license"></a>

## 📜 许可与版权归属

| 内容 | 许可 |
| --- | --- |
| 源代码 —— `scripts/`（含 `scripts/ui/`） | [Apache License 2.0](LICENSE) |
| 模型权重、标定数据、报告与图表 —— `data/models/`、`data/*.json`、`docs/` | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| 游戏本身渲染出的一切画面 | © Microsoft Corporation 及其授权方 —— **本仓库不对其授予任何许可** |

这样拆分是有意为之：代码采用宽松许可，便于他人自由复用其架构与闭环驾驶实现；而权重、标定文件与图表源自对一款商业游戏的录制，因此仅面向研究、教育与个人用途发布，本仓库不授予商业使用权，商业使用需取得下述权利人的许可。完整条款见 [`NOTICE`](NOTICE)。

### 《极限竞速：地平线 6》的版权与商标

**《极限竞速：地平线 6》的一切权利专属于其开发商与发行商。** 本作由 **Playground Games** 开发、**Xbox Game Studios** 发行；Forza、Forza Horizon 与 Xbox 均为微软集团公司的商标。游戏引擎、遥测协议、用户界面、物理系统、车辆模型，以及游戏中经授权出现的各汽车厂商的商标与设计，其权利均归 **Microsoft Corporation** 及其授权方所有。

本仓库中的每一张截图、每一帧捕获画面与每一段录像——包括 `docs/figures/` 下的全部游戏画面、演示 GIF，以及训练发布模型所用的全部帧——所呈现的都是上述受版权保护的内容。它们**仅用于学术示意、评述与指称**，其收录不转移任何权利。上表中的 CC BY-NC 4.0 授权仅覆盖作者自身的贡献（标注、叠加层、分析与排版），**绝不覆盖**其下的游戏画面本身。

本项目是**非官方的独立项目**，与 Microsoft Corporation、Xbox Game Studios、Playground Games 均无隶属、授权、背书或赞助关系。Apache License 及本仓库中的任何表述都不授予任何商标权利。本仓库不分发任何游戏代码、游戏资源、存档数据或逆向工程产物——`drive.py` 只读取由用户自行在游戏设置中开启的"数据输出"遥测广播，以及你本就有权看到的窗口像素。

### 使用者的责任

请在合法购买的游戏上使用本项目，并遵守其最终用户许可协议与服务条款。在联机或竞技模式中使用自动输入可能不被允许；上文所有结果均在单人模式下取得。本软件按**"原样"提供，不附带任何形式的担保**。
