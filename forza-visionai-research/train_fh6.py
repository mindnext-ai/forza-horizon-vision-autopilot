# -*- coding: utf-8 -*-
"""多场景通用训练器（支持单/多数据集混合训练、FH4/FH6 帧率自适应）：复用 train_v4 全部训练机理。

与 train_v4 的差异（多场景通用化）：
  - SESSIONS 注册表不再硬编码：优先读 sessions/*.json，缺省回退 train_v4.SESSIONS 或 user
  - 帧率不再假设 60fps：每个数据集从 timestamp_ms 实测，stride/未来线偏移各自独立计算
  - 支持多个 --dataset-dir 混合采样训练，且优先复用已有只读打包库避免重复编码
  - steer_map 不再必需（纯人类数据训练时不加载）
  - 支持 AdamW weight_decay、backbone 冻结热身、验证集宏观早停
  - 时间预算 --hours：到点优雅保存退出（默认 1.5h）
  - 安全停止：stop.flag 每个 batch 检查 → 立即保存模型 → 优雅退出
  - 内置进度网页（http://127.0.0.1:<port>）：内存快照无锁竞态展示 + 停止按钮

用法:
    python train_fh6.py --dataset-dir ../data/dataset_fh6 --hours 1.5
    python train_fh6.py --dataset-dir ../data/dataset ../data/dataset_fh6 --dataset-weights 1.0,1.0
    python train_fh6.py --smoke          # 快速冒烟，验证链路
"""

import argparse
import datetime
import glob
import itertools
import json
import math
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pandas as pd
import torch

import train_v4 as t4
from model_v4 import DrivingNetV4

# 缓存 train_v4 原始会话标注，避免单次清空覆盖后丢失 FH4 dirty session 元信息
BASE_V4_SESSIONS = dict(t4.SESSIONS)

# ---------------- 参数 ----------------


def _expand_dataset_dirs(raw_dirs):
    out = []
    for item in raw_dirs:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def parse_dataset_weights(raw_weights, n_datasets):
    if not raw_weights or not str(raw_weights).strip():
        return [1.0] * n_datasets
    vals = []
    for part in str(raw_weights).split(","):
        part = part.strip()
        if not part:
            continue
        v = float(part)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"dataset weight 必须为正有限数，收到 {part!r}")
        vals.append(v)
    if len(vals) != n_datasets:
        raise ValueError(
            f"--dataset-weights 数量 ({len(vals)}) 与数据集数量 ({n_datasets}) 不一致")
    return vals


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="多场景通用训练器（支持单/多数据集混合）")
    p.add_argument("--dataset-dir", nargs="+", default=["../data/dataset_fh6"],
                   help="一个或多个数据集目录（支持空格或逗号分隔）")
    p.add_argument("--dataset-weights", default="",
                   help="多数据集采样权重比（逗号分隔，如 1.0,1.0；缺省均权）")
    p.add_argument("--index-file", default="auto",
                   help="索引文件名（auto 时若存在 index_clean.csv 则优先选用，否则 index.csv）")
    p.add_argument("--out-dir", default="../data/models/run_fh6")
    p.add_argument("--hours", type=float, default=1.5, help="训练时长预算（小时）")
    p.add_argument("--max-epochs", type=int, default=999)
    p.add_argument("--epoch-samples", type=int, default=0,
                   help="每轮采样样本数（0=使用全部训练集行数）")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5, help="backbone 学习率（热启动微调）")
    p.add_argument("--lr-new", type=float, default=1.5e-4, help="CBAM/VLA 等模块学习率")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减")
    p.add_argument("--freeze-backbone-epochs", type=int, default=0,
                   help="前 N 轮冻结 conv.* backbone，仅训练新增与控制头")
    p.add_argument("--early-stop-patience", type=int, default=0,
                   help=">0 时验证损失连续 N 轮无改善则提前停止")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--gap-frac", type=float, default=0.02)
    p.add_argument("--keep-dirty", action="store_true",
                   help="保留 wp_dirty 会话（默认剔除已知脏航点会话）")
    p.add_argument("--rebuild-packed", action="store_true",
                   help="强制重建打包图像库（默认优先只读复用已有完整打包库）")
    p.add_argument("--legacy-weights", default="../data/models/run_v4/model_v4_39.pt")
    p.add_argument("--resume", default="")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--port", type=int, default=8780, help="进度网页端口")
    p.add_argument("--limit-frames", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="冒烟：每库限 2000 帧 / 256 样本 / 2 轮")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    args.dataset_dirs = _expand_dataset_dirs(args.dataset_dir)
    return args


# ---------------- 进程锁、状态中心与安全停止 ----------------


class OutputDirLock:
    """进程级独占目录锁：阻止多个训练进程并发写入同一 --out-dir。"""

    def __init__(self, out_dir: str):
        self.lock_path = os.path.join(out_dir, ".run.lock")
        self._fp = None
        self.acquire()

    def acquire(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.lock_path)), exist_ok=True)
        fp = open(self.lock_path, "a+b")
        try:
            fp.seek(0, os.SEEK_END)
            if fp.tell() == 0:
                fp.write(b"0")
                fp.flush()
            fp.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fp.seek(0)
            fp.truncate(0)
            fp.write(f"{os.getpid()}\n".encode("ascii"))
            fp.flush()
            self._fp = fp
        except OSError as exc:
            fp.close()
            raise RuntimeError(
                f"输出目录已被另一训练进程占用: {os.path.dirname(self.lock_path)}"
            ) from exc

    def release(self):
        if self._fp is None:
            return
        try:
            self._fp.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._fp.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._fp.close()
            self._fp = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()


class RunState:
    """训练状态中心：线程安全内存快照 + PID 隔离原子写盘 + stop.flag 检查。"""

    def __init__(self, out_dir, deadline, total_steps_est):
        self.out_dir = out_dir
        self.deadline = deadline
        self.total_steps_est = total_steps_est
        self.stop_flag = os.path.join(out_dir, "stop.flag")
        self.status_path = os.path.join(out_dir, "status.json")
        self.lock = threading.RLock()
        self._last_disk_err = None
        self.d = {
            "phase": "init", "epoch": 0, "step": 0,
            "total_steps_est": total_steps_est,
            "train_loss": None, "val_loss": None,
            "val_steer_mae": None, "val_throttle_mae": None,
            "val_breakdown": {},
            "disk_status_error": None,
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

    def _refresh_times_inplace(self, target):
        target["elapsed_s"] = round(time.perf_counter() - self.start_time, 1)
        if self.deadline:
            rem = (self.deadline - datetime.datetime.now()).total_seconds()
            target["remaining_s"] = round(max(rem, 0.0), 1)

    def update(self, **kw):
        with self.lock:
            self.d.update(kw)
            self._refresh_times_inplace(self.d)
            self.flush()

    def snapshot_json(self) -> str:
        """持锁生成当前状态的内存 JSON 快照，不在 GET 请求中写盘。"""
        with self.lock:
            snap = dict(self.d)
            snap["checkpoints"] = list(self.d.get("checkpoints", []))
            snap["val_breakdown"] = dict(self.d.get("val_breakdown", {}))
            self._refresh_times_inplace(snap)
            return json.dumps(snap, ensure_ascii=False)

    def flush(self):
        tmp = f"{self.status_path}.{os.getpid()}.tmp"
        with self.lock:
            payload = dict(self.d)
            payload["disk_status_error"] = None
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            last_exc = None
            for i in range(4):
                try:
                    os.replace(tmp, self.status_path)
                    self.d["disk_status_error"] = None
                    self._last_disk_err = None
                    return
                except PermissionError as exc:
                    last_exc = exc
                    time.sleep(0.05 * (i + 1))
                except OSError as exc:
                    last_exc = exc
                    time.sleep(0.05)
            try:
                os.replace(tmp, self.status_path)
                self.d["disk_status_error"] = None
                self._last_disk_err = None
                return
            except OSError as exc:
                last_exc = exc
            err_msg = f"{type(last_exc).__name__}: {last_exc}"
            self.d["disk_status_error"] = err_msg
            if err_msg != self._last_disk_err:
                self._last_disk_err = err_msg
                print(f"[警告] status.json 写盘失败，监控快照将继续通过内存提供: {err_msg}",
                      file=sys.stderr, flush=True)
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass

    def stop_requested(self):
        return os.path.exists(self.stop_flag)

    def request_stop(self, reason):
        with open(self.stop_flag, "w", encoding="utf-8") as f:
            f.write(reason or "manual")

    def save_model(self, model, name):
        path = os.path.join(self.out_dir, name)
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise
        with self.lock:
            self.d["checkpoints"].append(name)
            self.flush()
        print(f"[保存] {path}", flush=True)
        return path


# ---------------- 进度网页（零依赖，轮询内存快照）----------------

PAGE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4 多场景训练监控</title><style>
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
<h1>V4 多场景训练监控<span class="a">_</span> <span id="phase" class="badge">--</span></h1>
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
  document.getElementById('phase').className='badge'+((s.phase=='stopped'||s.phase=='failed')?' stop':s.phase=='done'?' done':'');
  document.getElementById('epoch').textContent=s.epoch||'--';
  document.getElementById('loss').textContent=s.train_loss!=null?s.train_loss.toFixed(4):'--';
  document.getElementById('vloss').textContent=s.val_loss!=null?s.val_loss.toFixed(4):'--';
  document.getElementById('smae').textContent=s.val_steer_mae!=null?s.val_steer_mae.toFixed(4):'--';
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
   +(s.best_val_loss!=null?s.best_val_loss.toFixed(4)+' (epoch '+s.best_epoch+')':'--')
   +(s.disk_status_error?' · [写盘异常: '+s.disk_status_error+']':'');
  const ck=document.getElementById('ck');
  ck.innerHTML='<tr><th>#</th><th>检查点</th></tr>'+(s.checkpoints||[]).map(
   (c,i)=>'<tr><td>'+(i+1)+'</td><td>'+c+'</td></tr>').join('');
  if(s.phase=='stopped'||s.phase=='done'||s.phase=='failed'){
    const b=document.getElementById('stopBtn');b.disabled=true;
    b.textContent=s.phase=='stopped'?'■ 已安全停止（模型已保存）':(s.phase=='failed'?'■ 训练异常中止':'■ 训练完成');
    if(!stopping){document.getElementById('msg').textContent=
      s.stop_reason?('原因: '+s.stop_reason):'';}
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
                    self._send(200, PAGE)
                elif self.path == "/api/status":
                    self._send(200, outer.state.snapshot_json(),
                               "application/json; charset=utf-8")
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

    @property
    def port(self):
        return self.httpd.server_address[1]

    def run(self):
        self.httpd.serve_forever()

    def stop(self):
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass


# ---------------- 只读打包库复用 / 多库路由 ----------------


class ReadOnlyPackedStore:
    """只读 memmap 复用已有打包图像库，加载前严格校验 blob/offsets/paths 一致性。"""

    def __init__(self, store_prefix: str):
        self.blob_path = f"{store_prefix}.bin"
        offsets_path = f"{store_prefix}.offsets.npy"
        paths_path = f"{store_prefix}.paths.json"
        for p in (self.blob_path, offsets_path, paths_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"缺少打包图像库文件: {p}")
        self.offsets = np.load(offsets_path)
        with open(paths_path, "r", encoding="utf-8") as f:
            unique_paths = json.load(f)
        if (
            self.offsets.ndim != 1
            or len(self.offsets) != len(unique_paths) + 1
            or int(self.offsets[0]) != 0
            or not bool(np.all(np.diff(self.offsets) >= 0))
        ):
            raise ValueError(
                f"打包图像库 offsets 校验失败: len(offsets)={len(self.offsets)}, "
                f"len(paths)={len(unique_paths)}"
            )
        blob_size = os.path.getsize(self.blob_path)
        if int(self.offsets[-1]) != blob_size:
            raise ValueError(
                f"打包图像库大小不匹配（可能未写完或损坏）: offsets[-1]={int(self.offsets[-1])} "
                f"!= blob_size={blob_size}"
            )
        self.path_to_idx = {p: i for i, p in enumerate(unique_paths)}
        self.paths_set = set(unique_paths)
        self._blob = None

    def has_all(self, paths) -> bool:
        return all(p in self.path_to_idx for p in paths)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_blob"] = None
        return d

    def get(self, rel_path: str) -> np.ndarray:
        if self._blob is None:
            self._blob = np.memmap(self.blob_path, dtype=np.uint8, mode="r")
        i = self.path_to_idx[rel_path]
        data = self._blob[self.offsets[i]:self.offsets[i + 1]]
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"打包图像解码失败: {rel_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class MultiPackedStore:
    """按 'ds_key::rel_path' 路由到对应数据集图像库，支持 DataLoader 多进程 pickle。"""

    def __init__(self, stores: dict):
        self.stores = dict(stores)
        self._default_store = next(iter(self.stores.values())) if len(self.stores) == 1 else None

    def get(self, key: str) -> np.ndarray:
        if "::" in key:
            ds_key, rel_path = key.split("::", 1)
            return self.stores[ds_key].get(rel_path)
        if self._default_store is not None:
            return self._default_store.get(key)
        raise KeyError(f"多库图像键缺少数据集前缀: {key!r}")


# ---------------- 动态 session 注册与数据集加载 ----------------


def detect_fps(df):
    dt = df["timestamp_ms"].diff()
    dt = dt[(dt > 0) & (dt < 2000)]     # 去掉跨 session/异常大间隔
    if len(dt) == 0:
        return 60.0
    fps = 1000.0 / float(dt.median())
    return fps


def build_sessions(df, dataset_dir):
    """动态注册表：优先读 sessions/*.json，缺省回退 BASE_V4_SESSIONS 或 user。"""
    reg = {}
    for s in df["session"].unique():
        driver, wp_dirty = BASE_V4_SESSIONS.get(s, ("user", False))
        for jf in glob.glob(os.path.join(dataset_dir, "sessions", f"{s}.json")):
            try:
                with open(jf, encoding="utf-8") as f:
                    meta = json.load(f)
                driver = meta.get("driver", driver)
                if "wp_dirty" in meta:
                    wp_dirty = bool(meta["wp_dirty"])
            except Exception:
                pass
        reg[s] = (driver, wp_dirty)
    return reg


def resolve_index_path(dataset_dir: str, index_file: str = "auto") -> str:
    """auto 模式下优先选用最新且非空的 index_clean.csv，若已过期则告警回退 index.csv。"""
    if index_file == "auto":
        clean_path = os.path.join(dataset_dir, "index_clean.csv")
        raw_path = os.path.join(dataset_dir, "index.csv")
        if os.path.isfile(clean_path):
            clean_empty = os.path.getsize(clean_path) == 0
            stale = (
                os.path.isfile(raw_path)
                and os.path.getmtime(raw_path) > os.path.getmtime(clean_path)
            )
            if not clean_empty and not stale:
                return clean_path
            reason = "为空" if clean_empty else "早于 index.csv（可能已追加新帧）"
            print(
                f"[警告] {clean_path} {reason}，自动回退使用 {raw_path}；建议重跑 filter_ood_frames.py",
                flush=True,
            )
            if os.path.isfile(raw_path):
                return raw_path
            return clean_path
        return raw_path
    if os.path.isabs(index_file):
        return index_file
    return os.path.join(dataset_dir, index_file)


def align_temporal_columns_by_frame_index(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """按真实 frame_index 重算时序偏移列，防止清洗删帧后行级 shift 错位。"""
    df = df.copy()
    stride_frames = max(1, int(round(t4.FRAME_STRIDE_S * fps)))
    line_offsets = [int(round(sec * fps)) for sec in t4.LINE_FUTURE_OFFSETS_S]
    slip_offsets = [int(round(sec * fps)) for sec in t4.SLIP_OFFSETS_S]

    # 初始化/取底表 numpy 数组后按 session 内 fi->位置查表
    fis_all = df["frame_index"].to_numpy(dtype=np.int64)
    thr_arr = df["throttle"].to_numpy(dtype=np.float64)
    line_arr = df["norm_line"].to_numpy(dtype=np.float64)
    img_arr = df["image_path"].to_numpy()
    slip_f_arr = df["slip_front"].to_numpy(dtype=np.float64)
    slip_r_arr = df["slip_rear"].to_numpy(dtype=np.float64)

    prev_thr = np.zeros(len(df), dtype=np.float64)
    line_f = [line_arr.copy() for _ in line_offsets]
    stack_cols = {j: img_arr.copy() for j in range(1, t4.FRAME_STACK)}
    slip_f = [slip_f_arr.copy() for _ in slip_offsets]
    slip_r = [slip_r_arr.copy() for _ in slip_offsets]

    for _sess, g in df.groupby("session", sort=False):
        idxs = g.index.to_numpy()
        fi2pos = {int(fis_all[pos]): int(pos) for pos in idxs}
        for pos in idxs:
            fi = int(fis_all[pos])
            p_prev = fi2pos.get(fi - 1)
            prev_thr[pos] = thr_arr[p_prev] if p_prev is not None else 0.0
            for i, k in enumerate(line_offsets):
                p_fut = fi2pos.get(fi + k)
                if p_fut is not None:
                    line_f[i][pos] = line_arr[p_fut]
            for j in range(1, t4.FRAME_STACK):
                p_hist = fi2pos.get(fi - j * stride_frames)
                if p_hist is not None:
                    stack_cols[j][pos] = img_arr[p_hist]
            for i, k in enumerate(slip_offsets):
                if k > 0:
                    p_sf = fi2pos.get(fi + k)
                    if p_sf is not None:
                        slip_f[i][pos] = slip_f_arr[p_sf]
                        slip_r[i][pos] = slip_r_arr[p_sf]

    df["prev_throttle"] = prev_thr
    for i in range(len(line_offsets)):
        df[f"norm_line_f{i}"] = line_f[i]
    for j in range(1, t4.FRAME_STACK):
        df[f"stack_path_{j}"] = stack_cols[j]
    for i in range(len(slip_offsets)):
        df[f"slip_front_f{i}"] = slip_f[i]
        df[f"slip_rear_f{i}"] = slip_r[i]
    return df


def _packed_files_exist(store_prefix: str) -> bool:
    return all(
        os.path.isfile(f"{store_prefix}{ext}")
        for ext in (".bin", ".offsets.npy", ".paths.json")
    )


def load_dataset_bundle(dataset_dir: str, index_file: str = "auto",
                        val_frac: float = 0.15, gap_frac: float = 0.02,
                        drop_dirty: bool = True, limit_frames: int = 0,
                        ds_tag: str = None, rebuild_packed: bool = False):
    """加载单个数据集：实测帧率、动态 session、派生列、图像库与训练/验证切分。"""
    index_path = resolve_index_path(dataset_dir, index_file)
    images_dir = os.path.join(dataset_dir, "images")
    df = pd.read_csv(index_path)
    fps = detect_fps(df)
    stride_frames = max(1, int(round(t4.FRAME_STRIDE_S * fps)))
    sessions = build_sessions(df, dataset_dir)
    name = ds_tag or os.path.basename(os.path.abspath(dataset_dir))

    print(f"[{name}] 索引={os.path.basename(index_path)}  实测帧率 {fps:.2f} fps -> "
          f"stride={stride_frames} 帧 / 未来线偏移 {[round(s * fps) for s in t4.LINE_FUTURE_OFFSETS_S]} 帧")
    print(f"[{name}] session 注册 {len(sessions)} 个: "
          f"{ {k: v[0] + ('(dirty)' if v[1] else '') for k, v in sessions.items()} }")

    saved_sessions = dict(t4.SESSIONS)
    saved_fps = t4.VIDEO_FPS
    try:
        t4.SESSIONS.clear()
        t4.SESSIONS.update(sessions)
        t4.VIDEO_FPS = fps
        df = t4.add_derived_columns(df, steer_map=None)
    finally:
        t4.SESSIONS.clear()
        t4.SESSIONS.update(saved_sessions)
        t4.VIDEO_FPS = saved_fps

    # 清洗索引（如 index_clean.csv）可能删去离散 OOD 帧，按 frame_index 精确重算时序偏移列
    df = align_temporal_columns_by_frame_index(df, fps)

    if df["image_path"].isna().any():
        n0 = len(df)
        df = df[df["image_path"].notna()].reset_index(drop=True)
        print(f"[{name}] 剔除空 image_path: {n0} -> {len(df)}")

    if drop_dirty:
        dirty = sorted(s for s, (_, is_dirty) in sessions.items() if is_dirty)
        if dirty:
            n0 = len(df)
            df = df[~df["session"].isin(dirty)].reset_index(drop=True)
            print(f"[{name}] 剔除 dirty session ({len(dirty)} 段): {n0} -> {len(df)} 帧")

    store_prefix = os.path.join(dataset_dir,
                                f"images_packed_{t4.IMG_WIDTH}x{t4.IMG_HEIGHT}")
    path_cols = ["image_path"] + [f"stack_path_{j}" for j in range(1, t4.FRAME_STACK)]

    if _packed_files_exist(store_prefix) and not rebuild_packed:
        store = ReadOnlyPackedStore(store_prefix)
        valid_mask = df["image_path"].isin(store.paths_set)
        for col in path_cols[1:]:
            valid_mask = valid_mask & df[col].isin(store.paths_set)
        if not bool(valid_mask.all()):
            n0 = len(df)
            df = df[valid_mask].reset_index(drop=True)
            print(f"[{name}] 仅保留已在打包库中的帧栈: {n0} -> {len(df)}")
        print(f"[{name}] 只读复用打包库: {store.blob_path}")
    else:
        if limit_frames > 0:
            df = df.head(limit_frames).reset_index(drop=True)
        all_paths = pd.concat([df[c] for c in path_cols])
        store = t4.PackedJpegStore(images_dir, all_paths, None, store_prefix)

    if limit_frames > 0 and len(df) > limit_frames:
        df = df.head(limit_frames).reset_index(drop=True)
        print(f"[{name}] [限制] 仅用前 {len(df)} 帧")

    if len(df) == 0:
        raise ValueError(f"[{name}] 过滤后无可用帧！")

    if ds_tag:
        prefix = f"{ds_tag}::"
        df = df.copy()
        df["session"] = prefix + df["session"].astype(str)
        for col in path_cols:
            df[col] = prefix + df[col].astype(str)

    train_idx, val_idx = t4.make_split(df, val_frac, gap_frac)
    train_df = df.loc[train_idx].reset_index(drop=True)
    val_df = df.loc[val_idx].reset_index(drop=True)
    print(f"[{name}] 数据集 {len(df)} 条, {df['session'].nunique()} 段 -> "
          f"训练 {len(train_df)} / 验证 {len(val_df)}")
    return {
        "name": name,
        "dir": dataset_dir,
        "index_path": index_path,
        "fps": fps,
        "stride_frames": stride_frames,
        "sessions": sessions,
        "train_df": train_df,
        "val_df": val_df,
        "store": store,
    }


def build_balanced_sample_weights(train_dfs, dataset_weights):
    """多数据集按给定比例平衡采样质量，同时在各库内部保留难例过采样分布。"""
    if len(train_dfs) != len(dataset_weights):
        raise ValueError("train_dfs 与 dataset_weights 长度必须一致")
    w_arr = np.asarray(dataset_weights, dtype=np.float64)
    if np.any(~np.isfinite(w_arr)) or np.any(w_arr <= 0):
        raise ValueError(f"dataset_weights 必须全部为有限正数: {dataset_weights!r}")
    probs = w_arr / float(w_arr.sum())
    parts = []
    for df_i, p_i in zip(train_dfs, probs):
        if len(df_i) == 0:
            raise ValueError("训练集为空，无法构造采样权重")
        sw = np.asarray(t4.compute_sample_weights(df_i), dtype=np.float64)
        sw_sum = float(sw.sum())
        if not math.isfinite(sw_sum) or sw_sum <= 0.0:
            sw = np.ones(len(df_i), dtype=np.float64)
            sw_sum = float(len(df_i))
        parts.append(sw * (float(p_i) / sw_sum))
    return np.concatenate(parts, axis=0)


def _freeze_bn_eval_hook(module, _inputs):
    for sub in module.modules():
        if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
            sub.eval()


def set_backbone_frozen(model, frozen: bool) -> int:
    """冻结或解冻 ResNet backbone (conv.*) 参数，并锁定 BatchNorm 运行统计量。"""
    n_toggled = 0
    for name, param in model.named_parameters():
        if name.startswith("conv."):
            param.requires_grad_(not frozen)
            n_toggled += 1

    conv_mod = getattr(model, "conv", None)
    if conv_mod is not None:
        old_hook = getattr(model, "_p2_bn_freeze_hook", None)
        if frozen:
            for sub in conv_mod.modules():
                if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                    sub.eval()
            if old_hook is None:
                model._p2_bn_freeze_hook = conv_mod.register_forward_pre_hook(
                    _freeze_bn_eval_hook
                )
        else:
            if old_hook is not None:
                old_hook.remove()
                model._p2_bn_freeze_hook = None
            for sub in conv_mod.modules():
                if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                    sub.train(model.training)
    return n_toggled


# ---------------- 主流程 ----------------


def main():
    # 计划任务/脱离启动时 cwd 不在脚本目录，先自定位（全部相对路径依赖此处）
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dir_lock = OutputDirLock(args.out_dir)

    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    log_f = open(os.path.join(args.out_dir, "train.log"), "a", encoding="utf-8")
    sys.stdout = t4._Tee(orig_stdout, log_f)
    sys.stderr = t4._Tee(orig_stderr, log_f)
    state = None
    server = None
    step_logger = None

    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        if args.smoke:
            if args.max_epochs == 999:
                args.max_epochs = 2
            if args.limit_frames <= 0:
                args.limit_frames = 2000

        dataset_dirs = args.dataset_dirs
        dataset_weights = parse_dataset_weights(args.dataset_weights, len(dataset_dirs))
        multi_ds = len(dataset_dirs) > 1
        raw_names = [os.path.basename(os.path.abspath(d)) for d in dataset_dirs]
        unique_tags = []
        seen_names = {}
        for rn in raw_names:
            cnt = seen_names.get(rn, 0)
            seen_names[rn] = cnt + 1
            unique_tags.append(rn if cnt == 0 else f"{rn}_{cnt}")

        deadline = datetime.datetime.now() + datetime.timedelta(hours=args.hours)
        state = RunState(args.out_dir, deadline, total_steps_est=0)

        # ---- 数据（支持单库或多库混合）----
        bundles = []
        for ds_dir, ds_tag in zip(dataset_dirs, unique_tags):
            bundles.append(load_dataset_bundle(
                ds_dir,
                index_file=args.index_file,
                val_frac=args.val_frac,
                gap_frac=args.gap_frac,
                drop_dirty=not args.keep_dirty,
                limit_frames=args.limit_frames,
                ds_tag=ds_tag if multi_ds else None,
                rebuild_packed=args.rebuild_packed,
            ))

        if multi_ds:
            train_df = pd.concat([b["train_df"] for b in bundles], ignore_index=True)
            packed_store = MultiPackedStore({b["name"]: b["store"] for b in bundles})
        else:
            train_df = bundles[0]["train_df"]
            packed_store = bundles[0]["store"]

        sample_weights = build_balanced_sample_weights(
            [b["train_df"] for b in bundles], dataset_weights)

        if args.epoch_samples > 0:
            num_samples = args.epoch_samples
        elif args.smoke:
            num_samples = min(256, len(train_df))
        else:
            num_samples = len(train_df)

        print(f"[采样] 总训练行数={len(train_df)}, 每轮采样={num_samples}, "
              f"数据集权重={dict(zip([b['name'] for b in bundles], dataset_weights))}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"设备: {device}")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        use_amp = not args.no_amp
        use_commands = True
        train_ds = t4.DrivingDataset(
            train_df, augment=True, packed_store=packed_store,
            prev_throttle_augment_prob=t4.PREV_THROTTLE_AUGMENT_PROB,
            command_training=use_commands, return_next=True,
            n_future=t4.V4_WM_ROLLOUT_STEPS)
        sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=num_samples, replacement=True)
        # Windows WDDM 下页锁定(pin)内存配额有限：9 通道帧栈 + next/future 帧
        # 全部 pin 会耗尽配额报 "CUDA error: out of memory"（实为 host 侧），
        # 故训练/验证 loader 均不用 pin_memory。
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.num_workers, pin_memory=False,
            persistent_workers=args.num_workers > 0,
            prefetch_factor=args.prefetch_factor)

        val_loaders = []
        for b in bundles:
            v_ds = t4.DrivingDataset(
                b["val_df"], augment=False, packed_store=packed_store,
                command_training=False, return_next=False)
            v_loader = torch.utils.data.DataLoader(
                v_ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=False,
                persistent_workers=args.num_workers > 0,
                prefetch_factor=args.prefetch_factor)
            val_loaders.append((b["name"], v_loader))

        steps_per_epoch = max(1, len(train_loader))
        est_steps = steps_per_epoch * args.max_epochs
        if not args.smoke:
            budget_steps = int(args.hours * 3600 / max(0.12, 8.0 / args.batch_size * 4))
            est_steps = min(est_steps, max(steps_per_epoch, budget_steps))
        ds_label = "+".join(b["name"] for b in bundles)
        fps_label = "/".join(f"{b['fps']:.1f}" for b in bundles)
        stride_label = "/".join(str(b["stride_frames"]) for b in bundles)
        state.update(phase="loading", dataset=ds_label,
                     fps_detected=fps_label if multi_ds else round(bundles[0]["fps"], 2),
                     stride_frames=stride_label if multi_ds else bundles[0]["stride_frames"],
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

        base_params, new_params = [], []
        for name, param in model.named_parameters():
            if param.requires_grad and name.startswith(
                    ("cbam.", "vla.", "vla_attn.", "candidate_head.",
                     "world_model.", "token_proj.")):
                new_params.append(param)
            elif param.requires_grad:
                base_params.append(param)
        optimizer = torch.optim.AdamW([
            {"params": base_params, "lr": args.lr},
            {"params": new_params, "lr": args.lr_new},
        ], weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3)
        criterion = torch.nn.SmoothL1Loss(reduction="none")
        scaler = torch.amp.GradScaler(
            "cuda" if torch.cuda.is_available() else "cpu", enabled=use_amp)

        meta_out = t4.build_meta(steer_map_path=None)
        meta_out["datasets"] = [
            {"name": b["name"], "index_file": os.path.basename(b["index_path"]),
             "fps": round(b["fps"], 2), "stride_frames": b["stride_frames"],
             "weight": float(w)}
            for b, w in zip(bundles, dataset_weights)
        ]
        with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta_out, f, ensure_ascii=False, indent=2)

        # ---- 进度网页与日志（全部在 try/except/finally 保护内）----
        server = StatusServer(state, args.port)
        server.start()
        print(f"[网页] 训练监控: http://127.0.0.1:{server.port}  "
              f"(停止按钮 / 实时损失)", flush=True)

        step_logger = t4._CsvLogger(os.path.join(args.out_dir, "steps.csv"))
        metrics_csv_path = os.path.join(args.out_dir, "metrics.csv")
        if not os.path.exists(metrics_csv_path):
            with open(metrics_csv_path, "w", encoding="utf-8") as f:
                f.write("epoch,time_s,lr,train_loss,val_loss,val_steer_mae,"
                        "val_throttle_mae,val_line_now_mae,val_line_sign_acc\n")

        # ---- 训练主循环（时间预算 + 安全停止 + backbone 冻结热身 + 早停）----
        best_val_loss, best_epoch = float("inf"), 0
        no_improve_epochs = 0
        global_step = 0
        epoch = 0
        stop_reason = None
        backbone_frozen = None
        state.update(phase="training")

        def out_of_time():
            return deadline is not None and datetime.datetime.now() >= deadline

        while epoch < args.max_epochs:
            epoch += 1
            freeze_now = epoch <= args.freeze_backbone_epochs
            if freeze_now != backbone_frozen:
                n_tog = set_backbone_frozen(model, freeze_now)
                backbone_frozen = freeze_now
                tag = "冻结" if freeze_now else "解冻"
                print(f"[热身] epoch {epoch} {tag} backbone (conv.*, {n_tog} 个参数)",
                      flush=True)

            ep_t0 = time.perf_counter()
            seg_size = 25
            n_batches = len(train_loader)
            train_iter = iter(train_loader)
            ep_loss = 0.0
            ep_n = 0
            seen = 0
            stop_mid = False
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

            # 分库验证并取宏观平均，避免多数据集样本量不等偏置选优
            breakdown = {}
            val_losses, steer_maes, thr_maes, line_maes = [], [], [], []
            for ds_name, v_loader in val_loaders:
                ds_vloss, ds_vmae, *_ = run(
                    model, v_loader, device, criterion, optimizer=None,
                    tf_prob=0.0, mono_weight=0.0, use_commands=False, use_amp=use_amp)
                breakdown[ds_name] = {
                    "val_loss": round(float(ds_vloss), 4),
                    "steer_mae": round(float(ds_vmae[0]), 4),
                    "throttle_mae": round(float(ds_vmae[1]), 4),
                }
                val_losses.append(float(ds_vloss))
                steer_maes.append(float(ds_vmae[0]))
                thr_maes.append(float(ds_vmae[1]))
                line_maes.append(float(ds_vmae[2]))

            val_loss = float(np.mean(val_losses))
            val_steer_mae = float(np.mean(steer_maes))
            val_throttle_mae = float(np.mean(thr_maes))
            val_line_mae = float(np.mean(line_maes))

            scheduler.step(val_loss)
            if val_loss < best_val_loss:
                best_val_loss, best_epoch = val_loss, epoch
                no_improve_epochs = 0
                state.save_model(model, "model_v4_best.pt")
            else:
                no_improve_epochs += 1
            state.save_model(model, f"model_v4_{epoch}.pt")
            lr_now = optimizer.param_groups[0]["lr"]
            b_str = " ".join(
                f"{k}={v['val_loss']:.4f}(s={v['steer_mae']:.4f})"
                for k, v in breakdown.items()) if multi_ds else ""
            print(f"[epoch {epoch}] train={train_loss:.4f} val={val_loss:.4f} "
                  f"steer/thr={val_steer_mae:.4f}/{val_throttle_mae:.4f} "
                  f"lr={lr_now:.2e} 用时{ep_time:.0f}s"
                  + (f"  [{b_str}]" if b_str else ""), flush=True)
            with open(metrics_csv_path, "a", encoding="utf-8") as f:
                f.write(f"{epoch},{ep_time:.1f},{lr_now:.3e},{train_loss:.6f},"
                        f"{val_loss:.6f},{val_steer_mae:.6f},{val_throttle_mae:.6f},"
                        f"{val_line_mae:.6f},nan\n")
            state.update(epoch=epoch, step=global_step, val_loss=round(val_loss, 4),
                         val_steer_mae=round(val_steer_mae, 4),
                         val_throttle_mae=round(val_throttle_mae, 4),
                         val_breakdown=breakdown,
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
            if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
                stop_reason = "early-stop"
                state.update(phase="done", stop_reason=stop_reason)
                print(f"[结束] 连续 {no_improve_epochs} 轮验证未改善，触发早停",
                      flush=True)
                break
        else:
            state.update(phase="done", stop_reason="max-epochs")
            print("[结束] 达到最大轮数", flush=True)

        print(f"训练结束 best val_loss={best_val_loss:.4f} (epoch {best_epoch})",
              flush=True)
    except BaseException as exc:
        if state is not None:
            try:
                state.update(phase="failed", stop_reason=f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
        raise
    finally:
        if server is not None:
            server.stop()
        if step_logger is not None:
            step_logger.close()
        dir_lock.release()
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_f.close()


if __name__ == "__main__":
    main()
