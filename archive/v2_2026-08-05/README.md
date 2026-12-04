# V2 增强版封存 (2026-08-05)

用户决定先切回 GitHub 原版源码 (Ayin1412/ForzaHorizon6-VisionAI) 测试, 本目录封存本地 V2 增强版。

## 封存内容

### forza-visionai-research/
- drive.py / drive_v2.py (V2 闭环: CBAM+VLA+DrivingPipeline)
- model_v2.py / vla.py / attention.py (V2 模型)
- diffusion_head.py / driving_pipeline.py / safety_layer.py
- trajectory_smoother.py / speed_adaptive_gain.py / state_estimator.py
- steer_map_learner.py / latency_compensator.py
- train_v2.py (V2 训练)
- dashboard_server.py / dashboard.html (V2 仪表盘)
- vis_cockpit.py / vis_vla.py (多窗口可视化)
- forza-visionai-research.html / safety-pipeline-guide.html / vla-integration-guide.html

### one-click-packages/
- start.bat / train.bat (V2 启动器)

## 恢复方法
把上述文件移回原路径即可 (与 collect_data.py / capture_probe.py / 数据目录兼容)。

## 未封存 (保持活动)
- collect_data.py: FH4 数据采集 (原版仓库不含采集工具, 必须保留)
- capture_probe.py: 采集帧率探针
- prune_missing_images.py / repair_dataset.py: 数据维护工具
- original_reference/: 原版纯净参考副本 (未修改)
