============================================================
  Forza VisionAI V2 - 一键启动包使用说明
  one-click-packages/
============================================================

本目录包含三个一键脚本和配套配置文件，用于快速部署和
运行 Forza Horizon 视觉驾驶 AI 系统 (DrivingNetV2)。

------------------------------------------------------------
一、文件说明
------------------------------------------------------------

  setup.bat    - 环境一键安装脚本
                 创建 conda 环境、安装 PyTorch 和所有依赖
                 首次使用必须先运行此脚本

  train.bat    - 一键训练脚本
                 检查数据集和 GPU，提供 5 种训练模式
                 热启动 / 从零 / 低VRAM / 扩散头 / 自定义

  start.bat    - 一键启动推理脚本
                 检查环境和模型，提供 5 种推理模式
                 标准推理 / 安全优先 / 超车 / 兼容原版 / 无CLIP

  config.ini   - 配置文件
                 包含路径、推理参数、训练参数、安全管道参数
                 可用记事本编辑修改默认值

  README.txt   - 本说明文件

------------------------------------------------------------
二、使用步骤 (首次部署)
------------------------------------------------------------

  步骤 1: 安装环境
    双击运行 setup.bat
    脚本会自动:
      - 创建 conda 环境 forza-visionai (Python 3.10)
      - 安装 PyTorch (CUDA 11.8)
      - 安装所有依赖包
      - 验证安装结果
    安装完成后，按提示安装 ViGEmBus 驱动并重启电脑

  步骤 2: 安装 ViGEmBus 驱动 (推理必需)
    下载地址: https://github.com/ViGEm/ViGEmBus/releases
    下载 ViGEmBusSetup_x64.exe 并安装
    安装后重启电脑
    (仅训练模型可跳过此步)

  步骤 3: 训练模型
    双击运行 train.bat
    推荐选择 [1] 热启动训练 (需原版权重 model_30.pt)
    或选择 [2] 从零训练 (无需原版权重)
    训练完成后模型保存在 data/models/run_v2/

  步骤 4: 启动推理
    先启动 Forza Horizon 游戏
    双击运行 start.bat
    推荐选择 [1] V2 标准推理
    按 F9 切换 AI 控制开关

------------------------------------------------------------
三、推理模式说明 (start.bat)
------------------------------------------------------------

  [1] V2 标准推理 (推荐)
      使用 model_v2_*.pt 权重
      语言指令: "follow the racing line" (追求最快圈速)
      含 CBAM 注意力 + VLA 语言条件 + 安全管道

  [2] V2 安全优先模式
      语言指令: "drive at safe speed" (保守驾驶)
      适合湿滑路面或不确定路况

  [3] V2 超车模式
      语言指令: "overtake the car ahead" (激进驾驶)
      适合直道超车场景

  [4] 兼容原版权重推理
      使用原版 DrivingNet 权重 (model_*.pt)
      自动键名映射，无需重新训练
      适合对比测试

  [5] 无CLIP模式 (低VRAM)
      使用 learnable embedding 替代 CLIP
      显存占用更低，适合 6GB 以下显卡
      需要用 --no-clip 训练的模型

------------------------------------------------------------
四、训练模式说明 (train.bat)
------------------------------------------------------------

  [1] 热启动训练 (推荐)
      从原版权重 model_30.pt 热启动
      15 epoch，骨干学习率 5e-5
      收敛快，效果稳定
      需要: data/models/run/model_30.pt

  [2] 从零训练
      全新初始化，30 epoch
      骨干学习率 1e-4
      不需要原版权重，训练时间更长

  [3] 低VRAM训练
      batch_size=16，禁用 CLIP
      适合 6GB 显存显卡
      训练的模型配合推理 [5] 无CLIP模式使用

  [4] 扩散头训练
      训练 Diffusion Trajectory Refinement 头
      需要先完成 V2 训练 (模式 1 或 2)
      优化轨迹平滑度和安全性
      需要: train_diffusion.py 脚本

  [5] 自定义参数训练
      手动指定轮数、批大小、学习率
      可选择是否禁用 CLIP
      可选择是否从原版权重热启动

------------------------------------------------------------
五、快捷键说明 (推理时)
------------------------------------------------------------

  F9     - 切换 AI 控制开关 (默认开关键)
             按下: AI 接管驾驶
             再按: 交还玩家控制

  F10    - 切换语言指令: "follow the racing line"
             (追求最快圈速，默认指令)

  F11    - 切换语言指令: "drive at safe speed"
             (保守驾驶，适合湿滑路面)

  F12    - 切换语言指令: "overtake the car ahead"
             (超车模式，激进驾驶)

  Ctrl+C - 强制退出推理程序

  注意: 快捷键可在 config.ini 中修改 toggle_key

------------------------------------------------------------
六、目录结构
------------------------------------------------------------

  项目根目录/
    one-click-packages/        <- 本目录 (一键脚本)
      setup.bat
      train.bat
      start.bat
      config.ini
      README.txt
    forza-visionai-research/   <- Python 源码
      drive.py                 (推理主循环, 闭环)
      train_v2.py              (训练脚本)
      model_v2.py              (V2 模型定义)
      attention.py             (CBAM 注意力)
      vla.py                   (VLA 语言条件)
      diffusion_head.py        (扩散轨迹优化)
      safety_layer.py          (安全检查层)
      trajectory_smoother.py   (轨迹平滑器)
      driving_pipeline.py      (驾驶管道)
    data/                      <- 数据目录
      models/
        run_v2/                (V2 训练输出)
          model_v2_*.pt        (模型权重)
          meta.json            (模型元数据)
          metrics.csv          (训练指标)
          train.log            (训练日志)
        run/                   (原版权重)
          model_30.pt          (原版 30 epoch 权重)
      dataset/
        index.csv              (数据集索引)
        images/                (图像目录)
      steer_calibration.json   (方向标定)
      steer_map.json           (转向映射)

------------------------------------------------------------
七、常见问题解答 (FAQ)
------------------------------------------------------------

  Q: 双击 .bat 文件闪退怎么办?
  A: 右键选择"以管理员身份运行"，或在 cmd 中手动执行
     确保文件路径不含特殊字符

  Q: 提示 "未找到 conda" 怎么办?
  A: 安装 Miniconda: https://docs.conda.io/en/latest/miniconda.html
     安装时勾选 "Add to PATH" 选项
     安装后重新打开 cmd 窗口再运行脚本

  Q: PyTorch 安装失败 / CUDA 不可用?
  A: 1. 检查显卡是否为 NVIDIA (nvidia-smi 命令)
     2. 检查 CUDA 驱动版本 (需 11.8+)
     3. 网络问题可配置国内镜像源:
        pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
     4. 无 GPU 可安装 CPU 版: pip install torch torchvision

  Q: 推理时提示 "未找到 ViGEmBus 驱动"?
  A: 下载安装 ViGEmBus 驱动:
     https://github.com/ViGEm/ViGEmBus/releases
     选择 ViGEmBusSetup_x64.exe，安装后重启电脑

  Q: 推理时提示 "未找到模型文件"?
  A: 先运行 train.bat 训练模型
     或将已有权重放到 data/models/run_v2/ 目录
     确保文件名格式为 model_v2_N.pt (N 为数字)

  Q: 训练时显存不足 (CUDA out of memory)?
  A: 1. 使用 [3] 低VRAM训练模式 (batch=16, 无CLIP)
     2. 或在 [5] 自定义模式中减小 batch_size
     3. 关闭其他占用显存的程序

  Q: 训练时提示 "未找到 index.csv"?
  A: 确保数据集已采集并放在 data/dataset/ 目录
     index.csv 和 images/ 目录必须存在

  Q: 热启动训练提示 "未找到原版权重"?
  A: 热启动需要原版 model_30.pt
     将其放到 data/models/run/ 目录
     或改用 [2] 从零训练

  Q: 推理时游戏没有反应?
  A: 1. 确保游戏窗口标题为 "Forza Horizon"
     2. 确保游戏在前台运行
     3. 按 F9 确认 AI 控制已开启
     4. 检查 ViGEmBus 驱动是否安装
     5. 确认 telemetry 数据端口 (默认 5606) 未被占用

  Q: 如何修改控制频率或端口?
  A: 编辑 config.ini 修改参数
     或在 start.bat 中修改对应命令行参数

  Q: 终端中文显示乱码?
  A: 脚本已设置 chcp 65001 (UTF-8)
     如仍乱码，右键标题栏 -> 属性 -> 字体
     选择 "Consolas" 或 "新宋体"

------------------------------------------------------------
八、技术架构简述
------------------------------------------------------------

  DrivingNetV2 架构:
    - 骨干: ResNet-18 + CBAM 注意力 (4 模块)
    - 语言: CLIP 文本编码器 + FiLM 调制 (VLA)
    - 安全: 扩散轨迹优化 + 安全检查 + 轨迹平滑

  V2 相比原版改进:
    - CBAM 注意力增强特征提取
    - VLA 支持语言指令切换驾驶风格
    - 安全管道保障行驶安全
    - 向后兼容原版权重

  更多技术细节请参考:
    forza-visionai-research/ 目录下的源码和文档

============================================================
  如有问题请检查 FAQ 或查阅项目文档
============================================================
