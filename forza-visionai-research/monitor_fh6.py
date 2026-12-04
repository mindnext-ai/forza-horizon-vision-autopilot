# -*- coding: utf-8 -*-
"""FH6 训练分析看板 v2：状态卡片 + ETA 进度条 + 实时图表 + GPU 监控 + 滚屏终端。

数据源（不干扰训练进程，只读文件 + 旁路采样）：
  status.json  实时状态（epoch/step/loss/ETA）
  steps.csv    每步损失 + 各任务头损失（训练器逐 batch 写入）
  metrics.csv  逐轮验证指标
  nvidia-smi   GPU 利用率/显存/温度/功耗（3s 缓存采样）

用法: python monitor_fh6.py --run-dir ../data/models/run_fh6 --port 8781
"""

import argparse
import json
import os
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None
_LAST_STATUS = {}
_STEPS_CACHE = {"mtime": None, "steps": [], "header": []}
_EPOCHS_CACHE = {"mtime": None, "rows": [], "header": []}
_SPEED_HIST = deque(maxlen=900)      # (t, samples_per_s) 采样历史
_GPU_HIST = deque(maxlen=600)        # (t, util, mem, temp, power)
_GPU_LOCK = threading.Lock()


def tail_lines(path, n):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()[-n:]
    except Exception:
        return []


def read_status():
    global _LAST_STATUS
    try:
        with open(os.path.join(ARGS.run_dir, "status.json"), encoding="utf-8") as f:
            _LAST_STATUS = json.load(f)
    except Exception:
        pass
    return _LAST_STATUS


def _parse_csv(path, cache):
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return cache
    if cache["mtime"] == mt:
        return cache
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            rows = [ln.split(",") for ln in f.read().splitlines() if ln.strip()]
        if rows:
            cache["header"] = rows[0]
            cache["rows"] = rows[1:]
        cache["mtime"] = mt
    except Exception:
        pass
    return cache


def steps_data(max_pts=800):
    c = _parse_csv(os.path.join(ARGS.run_dir, "steps.csv"), _STEPS_CACHE)
    rows, header = c["rows"], c["header"]
    if not rows:
        return {"header": header, "rows": []}
    if len(rows) > max_pts:
        k = len(rows) / max_pts
        rows = [rows[int(i * k)] for i in range(max_pts)]
    return {"header": header, "rows": rows}


def epochs_data():
    c = _parse_csv(os.path.join(ARGS.run_dir, "metrics.csv"), _EPOCHS_CACHE)
    return {"header": c["header"], "rows": c["rows"]}


def gpu_sample():
    """nvidia-smi 采样，3s 缓存；追加进历史。"""
    now = time.time()
    if _GPU_HIST and now - _GPU_HIST[-1][0] < 3:
        return _GPU_HIST[-1]
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().split("\n")[0]
        util, mem, temp, power = [float(x.strip()) for x in out.split(",")]
        _GPU_HIST.append((now, util, mem, temp, power))
    except Exception:
        pass
    return _GPU_HIST[-1] if _GPU_HIST else None


def log_api(n=50):
    lines = []
    for ln in tail_lines(os.path.join(ARGS.run_dir, "train.log"), 8):
        lines.append(["log", ln])
    s = read_status()
    if s:
        rem = s.get("remaining_s")
        rem_s = f"{int(rem // 60)}m{int(rem % 60):02d}s" if rem is not None else "--"
        lines.append(["live",
                      f"→ epoch {s.get('epoch')} | step {s.get('step')} | "
                      f"loss {s.get('train_loss') if s.get('train_loss') is not None else '--'} | "
                      f"{s.get('samples_per_s')} samp/s | 剩余 {rem_s} | phase={s.get('phase')}"])
    rows = tail_lines(os.path.join(ARGS.run_dir, "steps.csv"), n)
    out = []
    for r in rows:
        if r.startswith("step,"):
            continue
        p = r.split(",")
        if len(p) >= 3:
            out.append(["step", f"step {p[0]:>6} | epoch {p[1]:>2} | loss {p[2]}"])
    out.extend(lines)
    return out[-n:]


# ---------------- 页面 ----------------

PAGE = r"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FH6 训练分析看板</title><style>
:root{--bg:#0a0e14;--panel:#11161f;--bd:#263040;--tx:#c9d6e3;--dim:#6b7c92;
--grn:#4ade80;--cyn:#39c5cf;--red:#f85149;--ylw:#facc15;--org:#fb923c;--pur:#a78bfa}
*{margin:0;box-sizing:border-box}
body{background:var(--bg);color:var(--tx);font-family:"Segoe UI","Microsoft YaHei",sans-serif;padding:16px}
.wrap{max-width:1180px;margin:0 auto}
h1{font-size:18px;font-weight:800;margin-bottom:10px}
h1 .a{color:var(--cyn)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(128px,1fr));gap:9px;margin-bottom:10px}
.card{background:var(--panel);border:2px solid var(--bd);border-radius:8px;padding:9px 12px}
.card .k{color:var(--dim);font-size:11px}
.card .v{font-family:Consolas,monospace;font-size:18px;font-weight:700;color:var(--grn)}
.v.c{color:var(--cyn)}.v.o{color:var(--org)}.v.y{color:var(--ylw)}.v.p{color:var(--pur)}.v.r{color:var(--red)}
.bar{background:var(--panel);border:2px solid var(--bd);border-radius:8px;padding:10px 14px;margin-bottom:10px}
.bar .row{display:flex;justify-content:space-between;font-size:12px;color:var(--dim);margin-bottom:5px}
.track{height:12px;background:#05070a;border-radius:7px;overflow:hidden;border:1px solid var(--bd)}
.fill{height:100%;width:0%;transition:width .8s}
.f1{background:linear-gradient(90deg,var(--cyn),var(--grn))}
.f2{background:linear-gradient(90deg,var(--org),var(--ylw))}
.chart{background:var(--panel);border:2px solid var(--bd);border-radius:8px;padding:10px 12px;margin-bottom:10px}
.chart h3{font-size:12px;color:var(--dim);margin-bottom:6px;font-weight:600}
.legend{display:flex;gap:14px;font-size:11px;color:var(--dim);margin-bottom:4px;flex-wrap:wrap}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:4px;vertical-align:middle}
canvas{width:100%;height:190px;display:block}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:10px}
@media(max-width:760px){.duo{grid-template-columns:1fr}}
.term{background:#05070a;border:3px solid var(--bd);border-radius:10px;overflow:hidden;margin-bottom:10px}
.tbar{background:var(--panel);padding:5px 12px;font-family:Consolas,monospace;font-size:12px;color:var(--dim);
display:flex;justify-content:space-between;border-bottom:2px solid var(--bd)}
#out{height:240px;overflow-y:auto;padding:8px 14px;font-family:Consolas,monospace;font-size:12.5px;line-height:1.5}
.l-log{color:#9db2c9}.l-step{color:var(--grn)}.l-live{color:var(--cyn);font-weight:700}.l-sys{color:var(--ylw)}
table{width:100%;border-collapse:collapse;font-size:11.5px;font-family:Consolas,monospace}
td,th{padding:5px 8px;border:1px solid var(--bd);text-align:right}
th{background:#1c2333;color:var(--cyn);font-weight:600}
td:first-child,th:first-child{text-align:left}
.tbl{background:var(--panel);border:2px solid var(--bd);border-radius:8px;padding:10px 12px;margin-bottom:10px;overflow-x:auto}
.tbl h3{font-size:12px;color:var(--dim);margin-bottom:6px}
#stopBtn{width:100%;padding:12px;font-size:15px;font-weight:800;cursor:pointer;
background:rgba(248,81,73,.1);color:var(--red);border:3px solid var(--red);border-radius:10px;font-family:inherit}
#stopBtn:hover{background:rgba(248,81,73,.25)}
#stopBtn:disabled{opacity:.4;cursor:not-allowed}
</style></head><body><div class="wrap">
<h1>FH6 训练分析看板<span class="a">_</span></h1>
<div class="grid">
<div class="card"><div class="k">轮次</div><div class="v c" id="ep">--</div></div>
<div class="card"><div class="k">训练损失</div><div class="v" id="ls">--</div></div>
<div class="card"><div class="k">验证损失</div><div class="v o" id="vl">--</div></div>
<div class="card"><div class="k">最佳验证</div><div class="v p" id="bv">--</div></div>
<div class="card"><div class="k">步数</div><div class="v c" id="st">--</div></div>
<div class="card"><div class="k">样本/s</div><div class="v" id="sp">--</div></div>
<div class="card"><div class="k">GPU 利用率</div><div class="v y" id="gu">--</div></div>
<div class="card"><div class="k">GPU 显存</div><div class="v y" id="gm">--</div></div>
<div class="card"><div class="k">GPU 温度</div><div class="v o" id="gt">--</div></div>
<div class="card"><div class="k">剩余时间</div><div class="v r" id="rm">--</div></div>
</div>
<div class="bar"><div class="row"><span>时间预算</span><span id="tt">--</span></div>
<div class="track"><div class="fill f1" id="tb"></div></div></div>
<div class="bar"><div class="row"><span>步数进度</span><span id="stt">--</span></div>
<div class="track"><div class="fill f2" id="sb"></div></div></div>
<div class="chart"><h3>损失曲线（训练逐步 · 验证逐轮）</h3>
<div class="legend"><span><i style="background:var(--grn)"></i>train_loss</span>
<span><i style="background:var(--org)"></i>val_loss</span></div>
<canvas id="c1"></canvas></div>
<div class="duo">
<div class="chart"><h3>分头损失：steer / ctrl_steer / line / waypoint</h3>
<div class="legend"><span><i style="background:var(--grn)"></i>steer</span>
<span><i style="background:var(--cyn)"></i>ctrl_steer</span>
<span><i style="background:var(--ylw)"></i>line</span>
<span><i style="background:var(--pur)"></i>waypoint</span></div>
<canvas id="c2"></canvas></div>
<div class="chart"><h3>系统：样本速率 / GPU 利用率 / GPU 显存</h3>
<div class="legend"><span><i style="background:var(--grn)"></i>样本/s</span>
<span><i style="background:var(--ylw)"></i>GPU %</span>
<span><i style="background:var(--cyn)"></i>GPU MB</span></div>
<canvas id="c3"></canvas></div>
</div>
<div class="duo">
<div class="tbl"><h3>逐轮验证指标（metrics.csv）</h3><div style="max-height:230px;overflow-y:auto"><table id="et"></table></div></div>
<div class="term"><div class="tbar"><span>MindNext FH6 · live log</span><span id="clock">--</span></div>
<div id="out"></div></div>
</div>
<button id="stopBtn" onclick="doStop()">■ 安全停止（保存当前模型并结束）</button>
</div>
<script>
const $=id=>document.getElementById(id);
function fmt(s){if(s==null)return'--';s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;
return h?h+'h'+m+'m':(m?m+'m'+x+'s':x+'s');}
function draw(id,series,fmtX){
 const cv=$(id),dpr=window.devicePixelRatio||1;
 const w=cv.clientWidth,h=cv.clientHeight;cv.width=w*dpr;cv.height=h*dpr;
 const g=cv.getContext('2d');g.scale(dpr,dpr);g.clearRect(0,0,w,h);
 let xmin=1e18,xmax=-1e18,ymin=1e18,ymax=-1e18;
 for(const s of series)for(const[x,y]of s.pts){if(!isFinite(y))continue;
  xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y);}
 if(xmin>xmax){g.fillStyle='#6b7c92';g.font='12px Consolas';g.fillText('暂无数据',20,h/2);return;}
 if(ymin===ymax){ymin-=.1;ymax+=.1;}
 const py=(ymax-ymin)*.08;xmin-= (xmax-xmin)*.01;xmax+=(xmax-xmin)*.01;ymin-=py;ymax+=py;
 const X=x=>18+(x-xmin)/(xmax-xmin)*(w-58),Y=y=>h-16-(y-ymin)/(ymax-ymin)*(h-30);
 g.strokeStyle='#1c2333';g.lineWidth=1;g.font='10px Consolas';g.fillStyle='#6b7c92';
 for(let i=0;i<=4;i++){const yy=16+i*(h-30)/4;g.beginPath();g.moveTo(18,yy);g.lineTo(w-40,yy);g.stroke();
  g.fillText((ymax-(i/4)*(ymax-ymin)).toPrecision(4),0,yy+3);}
 for(let i=0;i<=4;i++){const xx=18+i*(w-58)/4;g.beginPath();g.moveTo(xx,16);g.lineTo(xx,h-16);g.stroke();
  g.fillText(fmtX?fmtX(xmin+i/4*(xmax-xmin)):Math.round(xmin+i/4*(xmax-xmin)),xx-14,h-3);}
 for(const s of series){g.strokeStyle=s.color;g.lineWidth=1.6;g.beginPath();let first=true;
  for(const[x,y]of s.pts){if(!isFinite(y))continue;const px=X(x),pyy=Y(y);
   if(first){g.moveTo(px,pyy);first=false;}else g.lineTo(px,pyy);}g.stroke();
  if(s.dots){g.fillStyle=s.color;for(const[x,y]of s.pts){if(!isFinite(y))continue;
   g.beginPath();g.arc(X(x),Y(y),2.5,0,7);g.fill();}}}
}
let stopping=false;
async function tick(){
 try{
  const s=await(await fetch('/api/status')).json();
  $('ep').textContent=s.epoch||'--';
  $('ls').textContent=s.train_loss!=null?s.train_loss.toFixed(4):'--';
  $('vl').textContent=s.val_loss!=null?s.val_loss.toFixed(4):'--';
  $('bv').textContent=s.best_val_loss!=null?s.best_val_loss.toFixed(4):'--';
  $('st').textContent=s.step||'--';
  $('sp').textContent=s.samples_per_s!=null?s.samples_per_s.toFixed(1):'--';
  const el=s.elapsed_s||0,rem=s.remaining_s,tot=s.deadline?el+rem:el;
  const pct=tot?Math.min(100,el/tot*100):0;
  $('tb').style.width=pct+'%';
  $('tt').textContent=fmt(el)+' / '+fmt(tot)+(rem!=null?' · 剩 '+fmt(rem):'');
  const sp2=s.total_steps_est?Math.min(100,(s.step||0)/s.total_steps_est*100):0;
  $('sb').style.width=sp2+'%';
  $('stt').textContent=(s.step||0)+' / ~'+s.total_steps_est;
  $('rm').textContent=fmt(rem);
  if(s.phase=='stopped'||s.phase=='done'){const b=$('stopBtn');b.disabled=true;
   b.textContent=s.phase=='stopped'?'■ 已安全停止（模型已保存）':'■ 训练完成';
   if(!stopping)push('sys','>>> 训练结束: '+s.phase+' ('+(s.stop_reason||'')+')');}
 }catch(e){}
 try{
  const h=await(await fetch('/api/history')).json();
  const tr=h.steps.header.indexOf('loss')>=0?[]:null;
  const iS=h.steps.header.indexOf('step'),iL=h.steps.header.indexOf('loss');
  const iSt=h.steps.header.indexOf('steer'),iC=h.steps.header.indexOf('ctrl_steer');
  const iLi=h.steps.header.indexOf('line'),iW=h.steps.header.indexOf('waypoint');
  const pts=[],ps=[],pc=[],pl=[],pw=[];
  for(const r of h.steps.rows){const st=+r[iS],lo=+r[iL];
   if(isFinite(lo))pts.push([st,lo]);
   if(isFinite(+r[iSt]))ps.push([st,+r[iSt]]);
   if(isFinite(+r[iC]))pc.push([st,+r[iC]]);
   if(isFinite(+r[iLi]))pl.push([st,+r[iLi]]);
   if(isFinite(+r[iW]))pw.push([st,+r[iW]]);}
  const iVt=h.epochs.header.indexOf('val_loss'),iTt=h.epochs.header.indexOf('train_loss');
  const vpts=[];
  for(const r of h.epochs.rows){const e=+r[0];
   if(isFinite(+r[iVt])){vpts.push([e,+r[iVt]]);pts.push([e*1,+r[iVt]]);}}
  draw('c1',[{pts,color:'#4ade80'},{pts:vpts,color:'#fb923c',dots:true}],null);
  draw('c2',[{pts:ps,color:'#4ade80'},{pts:pc,color:'#39c5cf'},
             {pts:pl,color:'#facc15'},{pts:pw,color:'#a78bfa'}],null);
  const et=h.epochs.header.indexOf('epoch'),it=h.epochs.header.indexOf('train_loss'),
        iv=h.epochs.header.indexOf('val_loss'),is=h.epochs.header.indexOf('val_steer_mae'),
        il=h.epochs.header.indexOf('lr'),tm=h.epochs.header.indexOf('time_s');
  let tb='<tr><th>轮</th><th>train</th><th>val</th><th>steer MAE</th><th>lr</th><th>用时</th></tr>';
  for(const r of h.epochs.rows.slice().reverse())
   tb+='<tr><td>'+r[et]+'</td><td>'+(+r[it]).toFixed(4)+'</td><td>'+(+r[iv]).toFixed(4)+
       '</td><td>'+(+r[is]).toFixed(4)+'</td><td>'+(+r[il]).toExponential(1)+'</td><td>'+r[tm]+'s</td></tr>';
  $('et').innerHTML=tb;
 }catch(e){}
 try{
  const g=await(await fetch('/api/gpu')).json();
  if(g.hist&&g.hist.length){
   const last=g.hist[g.hist.length-1];
   $('gu').textContent=last[1].toFixed(0)+'%';
   $('gm').textContent=last[2].toFixed(0)+'MB';
   $('gt').textContent=last[3].toFixed(0)+'°C';
   draw('c3',[{pts:g.hist.map(r=>[r[0]%100000,r[1]]),color:'#facc15'},
              {pts:g.hist.map(r=>[r[0]%100000,r[2]]),color:'#39c5cf'},
              {pts:_sph,color:'#4ade80'}],null);
  }
 }catch(e){}
}
let _sph=[];
setInterval(()=>{
 fetch('/api/status').then(r=>r.json()).then(s=>{
  if(s.samples_per_s!=null){_sph.push([Date.now()/1000%100000,s.samples_per_s]);
   if(_sph.length>600)_sph.shift();}
 }).catch(()=>{});
},2000);
let seen=0;
const out=document.getElementById('out');
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML;}
function push(cls,txt){const d=document.createElement('div');d.className='l-'+cls;
 d.innerHTML=esc(txt);out.appendChild(d);
 while(out.children.length>300)out.removeChild(out.firstChild);out.scrollTop=out.scrollHeight;}
setInterval(async()=>{
 try{const r=await(await fetch('/api/log?n=25')).json();
  for(const[cls,txt]of r)push(cls,txt);
  $('clock').textContent=new Date().toLocaleTimeString('zh-CN',{hour12:false});
 }catch(e){}
},1000);
async function doStop(){if(stopping)return;stopping=true;
 push('sys','>>> 停止请求已发送，等待安全保存…');
 await fetch('/stop',{method:'POST'});}
setInterval(tick,1500);tick();
</script></body></html>"""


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
        elif self.path.startswith("/api/log"):
            n = 40
            if "n=" in self.path:
                try:
                    n = max(5, min(300, int(self.path.split("n=")[1])))
                except Exception:
                    pass
            self._send(200, json.dumps(log_api(n), ensure_ascii=False),
                       "application/json; charset=utf-8")
        elif self.path == "/api/status":
            self._send(200, json.dumps(read_status(), ensure_ascii=False),
                       "application/json; charset=utf-8")
        elif self.path == "/api/history":
            self._send(200, json.dumps({"steps": steps_data(),
                                        "epochs": epochs_data()},
                                       ensure_ascii=False),
                       "application/json; charset=utf-8")
        elif self.path == "/api/gpu":
            s = read_status()
            gpu_sample()
            self._send(200, json.dumps({"hist": list(_GPU_HIST),
                                        "status_ts": s.get("elapsed_s")}),
                       "application/json; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path == "/stop":
            try:
                with open(os.path.join(ARGS.run_dir, "stop.flag"), "w") as f:
                    f.write("web-terminal")
                self._send(200, "ok", "text/plain")
            except Exception as e:
                self._send(500, str(e), "text/plain")
        else:
            self._send(404, "not found", "text/plain")


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--port", type=int, default=8781)
    ARGS = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    ARGS.run_dir = os.path.abspath(ARGS.run_dir)
    print(f"[分析看板] http://127.0.0.1:{ARGS.port}  run-dir={ARGS.run_dir}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
