# -*- coding: utf-8 -*-
"""V4 推理期调参落地脚本（2026-08-14，对应项目变更全记录 §49）。

作用：把"刹车率高 / 速度慢 / 弯道偏航"三项实车问题的推理期修复，
以精确字符串替换的方式落到 4 个既有文件上。每个替换都断言"恰好命中一次"，
若文件已被改过（或行内容漂移）会明确报错而不会静默失败。

用法（在你自己的终端、非沙箱环境运行，需对项目目录有写权限）:
    python code-review/apply_v4_tuning.py --apply        # 实际写入
    python code-review/apply_v4_tuning.py --check        # 只检查，不写入（默认）

改动清单:
  A. safety_field_v4.py: conf_weight 0.15 -> 0.0（置信度均匀噪声，关闭）
  D. safety_field_v4.py: 风险权重归一化 lat=0.50/curv=0.25/rollout=0.10/corr=0.15；
     corr_risk 由硬编码 0.1 改为 cfg.corr_weight；max_lat_accel 12->15；
     brake_risk_threshold 0.90->0.60
  B. safety_v3.py: max_lat_accel 12->18（解高速转向被钳到 ±0.05 的弯道偏航）
  C. safety_v3.py: wp_speed_margin 5->8（解速度慢）
  B. drive_v4.py: --max-lat-accel 12->18；新增 --v4-max-lat-accel 15（与转向限幅解耦）；
     --v4-brake-threshold 0.90->0.60；风险场改用 --v4-max-lat-accel
  D. brake_rate_sample.py: --brake-threshold 0.90->0.60
"""

import io
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "forza-visionai-research")
CODEREVIEW = os.path.join(ROOT, "code-review")

# 每个 (文件相对路径, [(旧字符串, 新字符串, 预期出现次数), ...])
EDITS = [
    (
        os.path.join(SRC, "safety_field_v4.py"),
        [
            (
                "    max_lat_accel: float = 12.0          # m/s^2，与 V3 安全层一致\n",
                "    max_lat_accel: float = 15.0          # m/s^2，FH4 运动车抓地上限（§36 记录 12~15，取上限）\n",
                1,
            ),
            (
                "    lat_weight: float = 0.6\n",
                "    lat_weight: float = 0.50             # 近场横向偏移（贴墙/压线主信号，权重最高）\n",
                1,
            ),
            (
                "    curv_weight: float = 0.7\n",
                "    curv_weight: float = 0.25            # 横向加速度超抓地（次要，避免正常过弯误判）\n",
                1,
            ),
            (
                "    conf_weight: float = 0.15\n",
                "    conf_weight: float = 0.0             # 置信度当前为均匀噪声（v4traj 验证损失 0.52 未校准），关闭\n"
                "    corr_weight: float = 0.15            # 出走廊硬约束（原硬编码 0.1，配置化）\n",
                1,
            ),
            (
                "    rollout_weight: float = 0.5\n",
                "    rollout_weight: float = 0.10         # 未来预判（次要，世界模型 rollout 噪声较大）\n",
                1,
            ),
            (
                "    brake_risk_threshold: float = 0.90\n",
                "    brake_risk_threshold: float = 0.60   # 归一化后标度：贴墙+超抓地等多分量叠加才触发刹车\n",
                1,
            ),
            (
                "                    + 0.1 * corr_risk)\n",
                "                    + cfg.corr_weight * corr_risk)\n",
                1,
            ),
        ],
    ),
    (
        os.path.join(SRC, "safety_v3.py"),
        [
            (
                "    max_lat_accel: float = 12.0\n",
                "    max_lat_accel: float = 18.0\n",
                1,
            ),
            (
                "    wp_speed_margin: float = 5.0\n",
                "    wp_speed_margin: float = 8.0\n",
                1,
            ),
        ],
    ),
    (
        os.path.join(SRC, "drive_v4.py"),
        [
            (
                'p.add_argument("--max-lat-accel", type=float, default=12.0,\n',
                'p.add_argument("--max-lat-accel", type=float, default=18.0,\n',
                1,
            ),
            (
                '    p.add_argument("--v4-brake-threshold", type=float, default=0.90,\n'
                '                    help="全部候选轨迹风险超过该值 -> 减速/刹车")\n',
                '    p.add_argument("--v4-max-lat-accel", type=float, default=15.0,\n'
                '                    help="V4 安全风险场抓地上限 (m/s^2)，与 V3 转向限幅解耦")\n'
                '    p.add_argument("--v4-brake-threshold", type=float, default=0.60,\n'
                '                    help="全部候选轨迹风险超过该值 -> 减速/刹车")\n',
                1,
            ),
            (
                "            max_lat_accel=args.max_lat_accel,\n"
                "            brake_risk_threshold=args.v4_brake_threshold,\n",
                "            max_lat_accel=args.v4_max_lat_accel,\n"
                "            brake_risk_threshold=args.v4_brake_threshold,\n",
                1,
            ),
        ],
    ),
    (
        os.path.join(CODEREVIEW, "brake_rate_sample.py"),
        [
            (
                'p.add_argument("--brake-threshold", type=float, default=0.90)\n',
                'p.add_argument("--brake-threshold", type=float, default=0.60)\n',
                1,
            ),
        ],
    ),
]


def _read(path):
    with io.open(path, "r", encoding="utf-8") as f:
        return f.read()


def _write(path, text):
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def main():
    apply = "--apply" in sys.argv
    ok = True
    for path, edits in EDITS:
        text = _read(path)
        new_text = text
        for old, new, expect in edits:
            n = text.count(old)
            if n != expect:
                print(f"[FAIL] {os.path.relpath(path, ROOT)}: 期望命中 {expect} 次，实际 {n} 次")
                print(f"       片段: {old.splitlines()[0] if old.splitlines() else old[:60]!r}")
                ok = False
                continue
            new_text = new_text.replace(old, new)
        if new_text != text:
            if apply:
                _write(path, new_text)
                print(f"[OK ] 已写入 {os.path.relpath(path, ROOT)}")
            else:
                print(f"[DRY] 将写入 {os.path.relpath(path, ROOT)}")
        else:
            print(f"[== ] 无变化 {os.path.relpath(path, ROOT)}")
    print("\n" + ("全部通过" if ok else "存在未命中，请检查上述 [FAIL] 项（可能已被改过）"))


if __name__ == "__main__":
    main()
