# -*- coding: utf-8 -*-
"""多场景通用训练器（FH6 起步）：复用 train_v4 全部训练机理，去掉场景硬编码。

与 train_v4 的差异（多场景通用化）：
  - SESSIONS 注册表不再硬编码：从 index.csv 动态读取，driver 取 sessions/*.json
  - 帧率不再假设 60fps：从 timestamp_ms 实测，stride/未来线偏移全部自适应
  - steer_map 不再必需（纯人类数据训练时不加载）
  - 时间预算 --hours：到点优雅保存退出（默认 1.5h）
  - 安全停止：stop.flag 每个 batch 检查 → 立即保存模型 → 优雅退出
  - 内置进度网页（http://127.0.0.1:<port>）：损失/轮次/速度/ETA 实时展示 + 停止按钮
  - 支持任意同 schema 数据集（index.csv 34 列），后续 FH4/FH6 混合训练可直接换目录

用法:
    python train_fh6.py --dataset-dir ../data/dataset_fh6 --hours 1.5
    python train_fh6.py --smoke          # 60 步冒烟，验证链路
"""

import argparse
import datetime
import glob
import itertools
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import torch

import train_v4 as t4
from model_v4 import DrivingNetV4

# ---------------- 参数 ----------------


def parse_args():
    p = argparse.ArgumentParser(description="多场景通用训练器（FH6）")
    p.add_argument("--dataset-dir", default="../data/dataset_fh6")
    p.add_argument("--out-dir", default="../data/models/run_fh6")
    p.add_argument("--hours", type=float, default=1.5, help="训练时长预算（小时）")
    p.add_argument("--max-epochs", type=int, default=999)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5, help="backbone 学习率（热启动微调）")
    p.add_argument("--lr-new", type=float, default=1.5e-4, help="CBAM/VLA 等模块学习率")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--gap-frac", type=float, default=0.02)
    p.add_argument("--legacy-weights", default="../data/models/run_v4/model_v4_39.pt")
    p.add_argument("--resume", default="")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--port", type=int, default=8780, help="进度网页端口")
    p.add_argument("--limit-frames", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="冒烟：限 2000 帧 / 60 步")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ---------------- 状态与安全停止 ----------------

class RunState:
    """训练状态中心：status.json 原子写 + stop.flag 检查。"""

    def __init__(self, out_dir, deadline, total_steps_est):
        self.out_dir = out_dir
        self.deadline = deadline
        self.total_steps_est = total_steps_est
        self.stop_flag = os.path.join(out_dir, "stop.flag")
        self.status_path = os.path.join(out_dir, "status.json")
        self.lock = threading.Lock()
        self.d = {
            "phase": "init", "epoch": 0, "step": 0,
            "total_steps_est": total_steps_est,
            "train_loss": None, "val_loss": None,
            "val_steer_mae": None, "val_throttle_mae": None,
            "lr": None, "samples_per_s": None,
            "elapsed_s": 0.0, "remaining_s": None,
            "deadline": deadline.isoformat(timespec="seconds") if deadline else None,
            "stop_requested": False, "stop_reason": None,
            "best_val_loss": None, "best_epoch": 0,
            "checkpoints": [], "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "dataset": None, "fps_detected": None, "stride_frames": None,
        }
        self.start_time = time.perf_counter()
        self.flush()

    def update(self, **kw):
        with self.lock:
            self.d.update(kw)
            self.d["elapsed_s"] = round(time.perf_counter() - self.start_time, 1)
            if self.deadline:
                rem = (self.deadline - datetime.datetime.now()).total_seconds()
                self.d["remaining_s"] = round(max(rem, 0.0), 1)
            self.flush()

    def flush(self):
        tmp = self.status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.d, f, ensure_ascii=False)
        # Windows 下目标文件被其他进程（浏览器轮询/监控代理）短暂占用时
        # os.replace 会报 PermissionError —— 重试若干次，最终放弃本次刷新
        # （只丢一次状态可见性，绝不能让训练主循环因它崩溃）
        for i in range(4):
            try:
                os.replace(tmp, self.status_path)
                return
            except PermissionError:
                time.sleep(0.1 * (i + 1))
            except OSError:
                time.sleep(0.1)
        try:
            os.replace(tmp, self.status_path)
        except OSError:
            pass

    def stop_requested(self):
        return os.path.exists(self.stop_flag)

    def request_stop(self, reason):
        with open(self.stop_flag, "w", encoding="utf-8") as f:
            f.write(reason or "manual")

    def save_model(self, model, name):
        path = os.path.join(self.out_dir, name)
        torch.save(model.state_dict(), path)
        with self.lock:
            self.d["checkpoints"].append(name)
            self.flush()
        print(f"[保存] {path}", flush=True)
        return path


# ---------------- 进度网页（零依赖，轮询 status.json）----------------

PAGE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FH6 训练监控</title><style>
:root{--bg:#0d1117;--panel:#161b22;--bd:#30363d;--tx:#e6edf3;--dim:#8b949e;
--grn:#3fb950;--ylw:#d29922;--red:#f85149;--cyn:#39c5cf;--org:#f0883e}
*{margin:0;box-sizing:border-box}
body{background:var(--bg);color:var(--tx);font-family:"Segoe UI","Microsoft YaHei",sans-serif;
padding:28px 20px;max-width:860px;margin:0 auto}
h1{font-size:22px;font-weight:800;border-bottom:3px solid var(--bd);padding-bottom:12px}
h1 .a{color:var(--cyn)}
.meta{color:var(--dim);font-family:Consolas,monospace;font-size:12px;margin:8px 0 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:16px}
.card{background:var(--panel);border:2px solid var(--bd);border-radius:10px;padding:14px 16px}
.card .k{color:var(--dim);font-size:12px;margin-bottom:4px}
.card .v{font-family:Consolas,monospace;font-size:22px;font-weight:700}
.g .v{color:var(--grn)} .c .v{color:var(--cyn)} .o .v{color:var(--org)} .y .v{color:var(--ylw)}
.bar{background:var(--panel);border:2px solid var(--bd);border-radius:10px;padding:14px 16px;margin-bottom:16px}
.bar .row{display:flex;justify-content:space-between;font-size:12px;color:var(--dim);margin-bottom:6px}
.track{height:14px;background:#0a0d12;border-radius:8px;overflow:hidden;border:1px solid var(--bd)}
.fill{height:100%;background:linear-gradient(90deg,var(--cyn),var(--grn));width:0%;transition:width .8s}
.fill2{background:linear-gradient(90deg,var(--org),var(--ylw))}
.badge{display:inline-block;font-family:Consolas,monospace;font-size:13px;font-weight:700;
padding:3px 12px;border-radius:16px;border:2px solid var(--grn);color:var(--grn)}
.badge.stop{border-color:var(--red);color:var(--red)}
.badge.done{border-color:var(--cyn);color:var(--cyn)}
#stopBtn{width:100%;padding:16px;font-size:18px;font-weight:800;cursor:pointer;
background:rgba(248,81,73,.12);color:var(--red);border:3px solid var(--red);
border-radius:12px;font-family:inherit;transition:all .2s}
#stopBtn:hover{background:rgba(248,81,73,.28)}
#stopBtn:disabled{opacity:.4;cursor:not-allowed}
#msg{margin-top:10px;font-family:Consolas,monospace;font-size:13px;color:var(--ylw);min-height:18px}
table{width:100%;border-collapse:collapse;font-size:12px;font-family:Consolas,monospace}
td,th{padding:6px 8px;border:1px solid var(--bd);text-align:left}
th{background:#1c2333;color:var(--cyn)}
.hist{background:var(--panel);border:2px solid var(--bd);border-radius:10px;padding:14px 16px}
.hist h3{font-size:13px;color:var(--dim);margin-bottom:8px}
</style></head><body>
<h1>FH6 训练监控<span class="a">_</span> <span id="phase" class="badge">--</span></h1>
<div class="meta" id="meta">连接中…</div>
<div class="grid">
<div class="card c"><div class="k">训练轮次</div><div class="v" id="epoch">--</div></div>
<div class="card g"><div class="k">当前损失</div><div class="v" id="loss">--</div></div>
<div class="card o"><div class="k">验证损失</div><div class="v" id="vloss">--</div></div>
<div class="card y"><div class="k">steer MAE</div><div class="v" id="smae">--</div></div>
<div class="card c"><div class="k">训练步数</div><div class="v" id="step">--</div></div>
<div class="card"><div class="k">速度 (样本/s)</div><div class="v" id="sps">--</div></div>
</div>
<div class="bar"><div class="row"><span>时间预算进度</span><span id="ttext">--</span></div>
<div class="track"><div class="fill" id="tbar"></div></div></div>
<div class="bar"><div class="row"><span>估计步数进度</span><span id="stext">--</span></div>
<div class="track"><div class="fill fill2" id="sbar"></div></div></div>
<button id="stopBtn" onclick="doStop()">■ 安全停止（保存当前模型并结束）</button>
<div id="msg"></div>
<div class="hist" style="margin-top:16px"><h3>已保存检查点</h3><table id="ck"></table></div>
<script>
let stopping=false;
async function tick(){
 try{
  const r=await fetch('/api/status');const s=await r.json();
  document.getElementById('phase').textContent=s.phase;
  document.getElementById('phase').className='badge'+(s.phase=='stopped'?' stop':s.phase=='done'?' done':'');
  document.getElementById('epoch').textContent=s.epoch||'--';
  document.getElementById('loss').textContent=s.train_loss!=null?s.train_loss.toFixed(4):'--';
  document.getElementById('vloss').textContent=s.val_loss!=null?s.val_loss.toFixed(4):'--';
  document.getElementById('smae').textContent=s.val_steer_mae!=null?(s.val_steer_mae*8).toFixed(3):'--';
  document.getElementById('step').textContent=s.step;
  document.getElementById('sps').textContent=s.samples_per_s!=null?s.samples_per_s.toFixed(1):'--';
  const el=s.elapsed_s||0, rem=s.remaining_s;
  const tot=s.deadline?el+rem:el;
  const pct=tot?Math.min(100,el/tot*100):0;
  document.getElementById('tbar').style.width=pct+'%';
  document.getElementById('ttext').textContent=fmt(el)+' / '+fmt(tot)+(rem!=null?' (剩 '+fmt(rem)+')':'');
  const sp=s.total_steps_est?Math.min(100,s.step/s.total_steps_est*100):0;
  document.getElementById('sbar').style.width=sp+'%';
  document.getElementById('stext').textContent=s.step+' / ~'+s.total_steps_est;
  document.getElementById('meta').textContent='数据: '+(s.dataset||'--')+' · 实测帧率: '
   +(s.fps_detected||'--')+'fps · stride: '+(s.stride_frames||'--')+'帧 · 最佳验证: '
   +(s.best_val_loss!=null?s.best_val_loss.toFixed(4)+' (epoch '+s.best_epoch+')':'--');
  const ck=document.getElementById('ck');
  ck.innerHTML='<tr><th>#</th><th>检查点</th></tr>'+(s.checkpoints||[]).map(
   (c,i)=>'<tr><td>'+(i+1)+'</td><td>'+c+'</td></tr>').join('');
  if(s.phase=='stopped'||s.phase=='done'){
    const b=document.getElementById('stopBtn');b.disabled=true;
    b.textContent=s.phase=='stopped'?'■ 已安全停止（模型已保存）':'■ 训练完成';
    if(!stopping){document.getElementById('msg').textContent=
      s.stop_reason?('停止原因: '+s.stop_reason):'';}
  }
 }catch(e){document.getElementById('meta').textContent='状态获取失败: '+e;}
}
function fmt(s){if(s==null)return'--';s=Math.round(s);
 const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;
 return h?h+'h'+m+'m':(m?m+'m'+x+'s':x+'s');}
async function doStop(){
 if(stopping)return;stopping=true;
 document.getElementById('msg').textContent='停止请求已发送，等待安全保存…';
 await fetch('/stop',{method:'POST'});
}
setInterval(tick,1000);tick();
</script></body></html>"""


class StatusServer(threading.Thread):
    """进度网页 + 停止接口（仅绑定 127.0.0.1）。"""

    def __init__(self, state: RunState, port):
        super().__init__(daemon=True)
        self.state = state
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="text/html; charset=utf-8"):
                data = body.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    outer.state.flush()
                    self._send(200, PAGE)
                elif self.path == "/api/status":
                    outer.state.flush()
                    with open(outer.state.status_path, encoding="utf-8") as f:
                        self._send(200, f.read(), "application/json; charset=utf-8")
                else:
                    self._send(404, "not found", "text/plain")

            def do_POST(self):
                if self.path == "/stop":
                    if not outer.state.stop_requested():
                        outer.state.request_stop("web-ui")
                        print("[停止] 收到网页停止请求", flush=True)
                    self._send(200, "ok", "text/plain")
                else:
                    self._send(404, "not found", "text/plain")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    def run(self):
        self.httpd.serve_forever()


# ---------------- 动态 session 注册 ----------------


def detect_fps(df):
    dt = df["timestamp_ms"].diff()
    dt = dt[(dt > 0) & (dt < 2000)]     # 去掉跨 session/异常大间隔
    fps = 1000.0 / float(dt.median())
    return fps


def build_sessions(df, dataset_dir):
    """动态注册表：driver 从 sessions/*.json 读，缺省 user；wp 默认可信。"""
    reg = {}
    for s in df["session"].unique():
        driver = "user"
        for jf in glob.glob(os.path.join(dataset_dir, "sessions", f"{s}.json")):
            try:
                with open(jf, encoding="utf-8") as f:
                    driver = json.load(f).get("driver", "user")
            except Exception:
                pass
        reg[s] = (driver, False)
    return reg


# ---------------- 主流程 ----------------


def main():
    # 计划任务/脱离启动时 cwd 不在脚本目录，先自定位（全部相对路径依赖此处）
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    log_f = open(os.path.join(args.out_dir, "train.log"), "a", encoding="utf-8")
    sys.stdout = t4._Tee(sys.__stdout__, log_f)
    sys.stderr = t4._Tee(sys.__stderr__, log_f)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    deadline = datetime.datetime.now() + datetime.timedelta(hours=args.hours)
    state = RunState(args.out_dir, deadline, total_steps_est=0)

    # ---- 数据 ----
    index_path = os.path.join(args.dataset_dir, "index.csv")
    images_dir = os.path.join(args.dataset_dir, "images")
    df = pd.read_csv(index_path)
    fps = detect_fps(df)
    stride_frames = max(1, int(round(t4.FRAME_STRIDE_S * fps)))
    sessions = build_sessions(df, args.dataset_dir)
    print(f"[通用] 实测帧率 {fps:.2f} fps -> stride={stride_frames} 帧 / "
          f"未来线偏移 {[round(s * fps) for s in t4.LINE_FUTURE_OFFSETS_S]} 帧")
    print(f"[通用] session 注册 {len(sessions)} 个: "
          f"{ {k: v[0] for k, v in sessions.items()} }")

    # 注入动态注册表与实测帧率，复用 train_v4 全部派生列/损失机理
    t4.SESSIONS.clear()
    t4.SESSIONS.update(sessions)
    t4.VIDEO_FPS = fps
    df = t4.add_derived_columns(df, steer_map=None)     # 纯 user 数据，无 steer_map
    if args.limit_frames > 0 or args.smoke:
        lim = 2000 if args.smoke else args.limit_frames
        df = df.head(lim).reset_index(drop=True)
        print(f"[限制] 仅用前 {len(df)} 帧")
    print(f"数据集 {len(df)} 条, {df['session'].nunique()} 段")

    train_idx, val_idx = t4.make_split(df, args.val_frac, args.gap_frac)
    train_df, val_df = df.loc[train_idx], df.loc[val_idx]
    print(f"训练 {len(train_df)} / 验证 {len(val_df)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    path_cols = ["image_path"] + [f"stack_path_{j}" for j in range(1, t4.FRAME_STACK)]
    all_paths = pd.concat([d[c] for d in (train_df, val_df) for c in path_cols])
    store_prefix = os.path.join(args.dataset_dir,
                                f"images_packed_{t4.IMG_WIDTH}x{t4.IMG_HEIGHT}")
    packed_store = t4.PackedJpegStore(images_dir, all_paths, None, store_prefix)

    use_amp = not args.no_amp
    use_commands = True
    train_ds = t4.DrivingDataset(
        train_df, augment=True, packed_store=packed_store,
        prev_throttle_augment_prob=t4.PREV_THROTTLE_AUGMENT_PROB,
        command_training=use_commands, return_next=True,
        n_future=t4.V4_WM_ROLLOUT_STEPS)
    val_ds = t4.DrivingDataset(val_df, augment=False, packed_store=packed_store,
                               command_training=False, return_next=True)
    sample_weights = np.array(t4.compute_sample_weights(train_df), copy=True)
    sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, num_samples=len(train_df), replacement=True)
    # Windows WDDM 下页锁定(pin)内存配额有限：9 通道帧栈 + next/future 帧
    # 全部 pin 会耗尽配额报 "CUDA error: out of memory"（实为 host 侧），
    # 故训练/验证 loader 均不用 pin_memory。
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=False,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor)

    steps_per_epoch = max(1, len(train_loader))
    est_steps = steps_per_epoch * args.max_epochs
    if not args.smoke:
        budget_steps = int(args.hours * 3600 / max(0.12, 8.0 / args.batch_size * 4))
        est_steps = min(est_steps, max(steps_per_epoch, budget_steps))
    state.update(phase="loading", dataset=os.path.basename(args.dataset_dir),
                 fps_detected=round(fps, 2), stride_frames=stride_frames,
                 total_steps_est=est_steps)

    # ---- 模型（热启动自 V4 最佳权重）----
    model = DrivingNetV4(
        n_line_outputs=t4.N_LINE_OUTPUTS, frame_stack=t4.FRAME_STACK,
        n_waypoints=t4.N_WAYPOINTS, n_slip_outputs=t4.N_SLIP_OUTPUTS,
        n_candidates=t4.V4_N_CANDIDATES,
        v4_world_hidden=t4.V4_WORLD_HIDDEN).to(device)
    if args.resume and os.path.isfile(args.resume):
        sd = torch.load(args.resume, map_location=device, weights_only=True)
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"[续训] {args.resume} (missing {len(miss)} / unexpected {len(unexp)})")
    elif args.legacy_weights and os.path.isfile(args.legacy_weights):
        model.load_state_dict(
            torch.load(args.legacy_weights, map_location=device, weights_only=True),
            strict=False)
        print(f"[热启动] {args.legacy_weights}")
    else:
        print("[初始化] 随机权重开始")
    # 深度/可行驶辅助头权重不参与（结构与 DrivingNetV4 相同，无需处理）

    base_params, new_params = [], []
    for name, param in model.named_parameters():
        if param.requires_grad and name.startswith(
                ("cbam.", "vla.", "vla_attn.", "candidate_head.",
                 "world_model.", "token_proj.")):
            new_params.append(param)
        elif param.requires_grad:
            base_params.append(param)
    optimizer = torch.optim.Adam([
        {"params": base_params, "lr": args.lr},
        {"params": new_params, "lr": args.lr_new},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3)
    criterion = torch.nn.SmoothL1Loss(reduction="none")
    scaler = torch.amp.GradScaler(
        "cuda" if torch.cuda.is_available() else "cpu", enabled=use_amp)

    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(t4.build_meta(steer_map_path=None), f, ensure_ascii=False, indent=2)

    # ---- 进度网页 ----
    server = StatusServer(state, args.port)
    server.start()
    print(f"[网页] 训练监控: http://127.0.0.1:{args.port}  "
          f"(停止按钮 / 实时损失)", flush=True)

    step_logger = t4._CsvLogger(os.path.join(args.out_dir, "steps.csv"))
    metrics_csv_path = os.path.join(args.out_dir, "metrics.csv")
    head_names = [name for name, _, _ in t4.head_slices()]
    if not os.path.exists(metrics_csv_path):
        with open(metrics_csv_path, "w", encoding="utf-8") as f:
            f.write("epoch,time_s,lr,train_loss,val_loss,val_steer_mae,"
                    "val_throttle_mae,val_line_now_mae,val_line_sign_acc\n")

    # ---- 训练主循环（时间预算 + 安全停止）----
    best_val_loss, best_epoch = float("inf"), 0
    global_step = 0
    epoch = 0
    stop_reason = None
    state.update(phase="training")

    def out_of_time():
        return deadline is not None and datetime.datetime.now() >= deadline

    while epoch < args.max_epochs:
        epoch += 1
        ep_t0 = time.perf_counter()
        n_batches = len(train_loader)

        # 训练轮：单持久迭代器 + 25 batch 分段——段间检查 stop.flag/时间预算，
        # 触发即中断（run_epoch 接收 batch 列表，语义与整轮等价）。
        seg_size = 25
        n_batches = len(train_loader)
        train_iter = iter(train_loader)
        ep_loss = 0.0
        ep_n = 0
        seen = 0
        stop_mid = False
        t_seg0 = time.perf_counter()
        run = t4.run_epoch
        while seen < n_batches:
            k = min(seg_size, n_batches - seen)
            seg_batches = list(itertools.islice(train_iter, k))
            if not seg_batches:
                break
            try:
                tl, _, _, _, _, _, _, global_step = run(
                    model, seg_batches, device, criterion, optimizer,
                    step_logger=step_logger, epoch=epoch,
                    global_step=global_step,
                    use_commands=use_commands, use_amp=use_amp,
                    scaler=scaler)
            except torch.AcceleratorError as e:
                # 一次降级重试：关 cudnn.benchmark + 清缓存 + 重建迭代器
                if not getattr(main, "_oom_retried", False):
                    main._oom_retried = True
                    print(f"[OOM] 数据段失败（{str(e)[:60]}...），"
                          f"关闭 cudnn.benchmark 并清缓存后重试", flush=True)
                    torch.backends.cudnn.benchmark = False
                    torch.cuda.empty_cache()
                    time.sleep(3)
                    train_iter = iter(train_loader)
                    continue
                raise
            seen += len(seg_batches)
            ep_loss += tl * len(seg_batches)
            ep_n += len(seg_batches)
            done = time.perf_counter() - ep_t0
            sps = seen * args.batch_size / max(done, 1e-6)
            state.update(epoch=epoch, step=global_step,
                         train_loss=round(ep_loss / max(ep_n, 1), 4),
                         lr=optimizer.param_groups[0]["lr"],
                         samples_per_s=round(sps, 1))
            if state.stop_requested():
                stop_mid = True
                stop_reason = "safe-stop"
                break
            if out_of_time():
                stop_mid = True
                stop_reason = "time-budget"
                break

        train_loss = ep_loss / max(ep_n, 1)
        ep_time = time.perf_counter() - ep_t0

        if stop_mid:
            name = "model_v4_stopped.pt" if stop_reason == "safe-stop" \
                else f"model_v4_{epoch}.pt"
            state.save_model(model, name)
            state.update(phase="stopped", stop_reason=stop_reason)
            print(f"[结束] 原因={stop_reason} epoch={epoch} "
                  f"train={train_loss:.4f}（已安全保存）", flush=True)
            break

        # 验证轮
        val_loss, val_mae, *_rest = run(
            model, val_loader, device, criterion, optimizer=None,
            tf_prob=0.0, mono_weight=0.0, use_commands=False, use_amp=use_amp)
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            state.save_model(model, "model_v4_best.pt")
        ck = state.save_model(model, f"model_v4_{epoch}.pt")
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"[epoch {epoch}] train={train_loss:.4f} val={val_loss:.4f} "
              f"steer/thr={val_mae[0]:.4f}/{val_mae[1]:.4f} "
              f"lr={lr_now:.2e} 用时{ep_time:.0f}s", flush=True)
        with open(metrics_csv_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{ep_time:.1f},{lr_now:.3e},{train_loss:.6f},"
                    f"{val_loss:.6f},{val_mae[0]:.6f},{val_mae[1]:.6f},"
                    f"{val_mae[2]:.6f},nan\n")
        state.update(epoch=epoch, step=global_step, val_loss=round(val_loss, 4),
                     val_steer_mae=round(float(val_mae[0]), 4),
                     val_throttle_mae=round(float(val_mae[1]), 4),
                     lr=lr_now, best_val_loss=round(best_val_loss, 4),
                     best_epoch=best_epoch, train_loss=round(train_loss, 4))

        if state.stop_requested():
            stop_reason = "safe-stop"
            state.update(phase="stopped", stop_reason=stop_reason)
            print("[结束] 轮末安全停止（本模型已保存）", flush=True)
            break
        if out_of_time():
            stop_reason = "time-budget"
            state.update(phase="stopped", stop_reason=stop_reason)
            print("[结束] 时间预算用尽（本模型已保存）", flush=True)
            break
    else:
        state.update(phase="done", stop_reason="max-epochs")
        print("[结束] 达到最大轮数", flush=True)

    print(f"训练结束 best val_loss={best_val_loss:.4f} (epoch {best_epoch})",
          flush=True)
    step_logger.close()


if __name__ == "__main__":
    main()
