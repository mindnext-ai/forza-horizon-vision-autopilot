# -*- coding: utf-8 -*-
"""内置网页远程查看。

手机、平板或另一台电脑用浏览器打开一个网址，就能：
  * 看实时画面（MJPEG 视频流）
  * 看实时遥测（速度 / 油门 / 刹车 / 转向 / 挡位 / 引导线）
  * 看采集统计（帧数、帧率、丢帧、源分辨率、遥测与画面延迟）
  * 开始 / 停止采集，切换预览
  * 看运行日志、跑环境自检

刻意只用 Python 标准库（http.server），不引入 Flask 之类的依赖 ——
这个工具的卖点是"拷到任何电脑就能跑"，多一个依赖就多一个装不上的理由。

安全：默认绑定 0.0.0.0（局域网可访问），并自动生成一个访问口令，
口令直接写在打印出来的网址里（`?k=xxxx`），所以复制粘贴即可，
但同一个局域网里不知道口令的人打不开。用 --no-token 可以关掉。
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .branding import INTERNAL_NAME, VERSION

# ---------------------------------------------------------------- 页面

PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="dark">
<meta name="application-name" content="__APP_NAME__">
<meta name="author" content="__PUBLISHER__">
<title>__APP_NAME__ · 远程查看</title>
<style>
  :root{
    --bg:#14161a; --panel:#1c1f25; --panel2:#242830; --line:#2e333c;
    --fg:#e6e8ec; --dim:#9aa1ad; --amber:#ffa62b; --green:#4ec97a;
    --red:#ef5350; --cyan:#4fc3f7;
  }
  *{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:15px/1.5 "Microsoft YaHei UI","PingFang SC",system-ui,sans-serif;
       padding-bottom:84px}
  header{position:sticky;top:0;z-index:10;display:flex;align-items:center;
         justify-content:space-between;gap:10px;padding:12px 14px;
         background:rgba(20,22,26,.92);backdrop-filter:blur(10px);
         border-bottom:1px solid var(--line)}
  h1{margin:0;font-size:16px;font-weight:700;letter-spacing:.5px}
  .badge{padding:4px 12px;border-radius:999px;font-size:13px;font-weight:700;
         background:var(--panel2);color:var(--dim);white-space:nowrap}
  .badge.run{background:#1e3a26;color:var(--green)}
  .badge.wait{background:#3a3320;color:var(--amber)}
  .badge.err{background:#3a2326;color:var(--red)}
  main{padding:12px;display:grid;gap:12px;max-width:1100px;margin:0 auto}
  @media(min-width:880px){ main{grid-template-columns:1.25fr 1fr} .span2{grid-column:1/-1} }
  .card{background:var(--panel);border:1px solid var(--line);border-radius:14px;
        padding:12px}
  .card h2{margin:0 0 10px;font-size:13px;font-weight:600;color:var(--dim);
           letter-spacing:.5px}
  .video{position:relative;padding:0;overflow:hidden;background:#0c0e11;
         border-radius:14px;aspect-ratio:16/9}
  .video img{width:100%;height:100%;object-fit:contain;display:block}
  .video .off{position:absolute;inset:0;display:flex;align-items:center;
              justify-content:center;color:#4a515c;font-size:14px;
              flex-direction:column;gap:6px}
  .speed{display:flex;align-items:baseline;gap:10px}
  .speed b{font:700 46px/1 Consolas,monospace;color:var(--amber)}
  .speed small{color:var(--dim);font-size:14px}
  .speed .ms{margin-left:auto;color:var(--dim);font:600 15px Consolas,monospace}
  .bars{display:grid;gap:9px}
  .bar-row{display:grid;grid-template-columns:44px 1fr;align-items:center;gap:8px}
  .bar-row span{color:var(--dim);font-size:13px}
  .track{height:14px;background:var(--panel2);border-radius:7px;
         overflow:hidden;position:relative}
  .track i{display:block;height:100%;width:0%;background:var(--green);
           transition:width .1s linear}
  .track.brake i{background:var(--red)}
  .track .mid{position:absolute;left:50%;top:0;bottom:0;width:1px;
              background:var(--dim);opacity:.6}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}
  .kv{background:var(--panel2);border-radius:10px;padding:8px 10px}
  .kv label{display:block;color:var(--dim);font-size:12px;margin-bottom:2px}
  .kv b{font:600 15px Consolas,monospace;word-break:break-all}
  .ctl{display:grid;gap:10px}
  .ctl label{color:var(--dim);font-size:13px}
  input,select{width:100%;min-height:44px;padding:10px;border-radius:10px;
    border:1px solid var(--line);background:var(--panel2);color:var(--fg);
    font-size:15px;font-family:inherit}
  .row{display:grid;gap:10px;grid-template-columns:1fr 1fr}
  footer{position:fixed;left:0;right:0;bottom:0;z-index:10;display:flex;gap:10px;
    padding:12px 14px calc(12px + env(safe-area-inset-bottom));
    background:rgba(20,22,26,.95);backdrop-filter:blur(10px);
    border-top:1px solid var(--line)}
  button{flex:1;min-height:50px;border:0;border-radius:12px;font-size:16px;
    font-weight:700;font-family:inherit;cursor:pointer;background:var(--panel2);
    color:var(--fg)}
  button:disabled{opacity:.42;cursor:not-allowed}
  #btnStart{background:var(--amber);color:#14161a}
  #btnStop{background:#3a2326;color:#ff9a95}
  button.ghost{flex:0 0 auto;padding:0 16px;font-size:14px;font-weight:600}
  pre{margin:0;max-height:260px;overflow:auto;font:12px/1.6 Consolas,monospace;
      color:var(--dim);white-space:pre-wrap;word-break:break-all}
  details summary{cursor:pointer;color:var(--dim);font-size:13px;
                  list-style:none;padding:2px 0}
  details summary::-webkit-details-marker{display:none}
  details summary::before{content:"▸ ";}
  details[open] summary::before{content:"▾ ";}
  .msg{margin-top:8px;font-size:13px;color:var(--amber);min-height:18px}
  .brand{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;
         color:var(--dim);font-size:12px;padding:0 4px 8px}
</style>
</head>
<body>
<header>
  <h1>__APP_NAME__</h1>
  <div class="badge" id="badge">连接中…</div>
</header>

<main>
  <div class="card video">
    <img id="stream" alt="实时画面" style="display:none">
    <div class="off" id="off"><span>等待画面…</span>
      <span style="font-size:12px">点下方「预览」或「开始采集」</span></div>
  </div>

  <div>
    <div class="card" style="margin-bottom:12px">
      <div class="speed"><b id="kmh">0</b><small>km/h</small>
        <span class="ms" id="ms">0.0 m/s</span></div>
    </div>
    <div class="card bars">
      <div class="bar-row"><span>油门</span>
        <div class="track"><i id="thr"></i></div></div>
      <div class="bar-row"><span>刹车</span>
        <div class="track brake"><i id="brk"></i></div></div>
      <div class="bar-row"><span>转向</span>
        <div class="track"><span class="mid"></span><i id="str"></i></div></div>
    </div>
  </div>

  <div class="card span2 grid" id="stats">
    <div class="kv"><label>状态</label><b id="s_state">-</b></div>
    <div class="kv"><label>会话</label><b id="s_sess">-</b></div>
    <div class="kv"><label>已记录帧</label><b id="s_frames">0</b></div>
    <div class="kv"><label>记录帧率</label><b id="s_rfps">0.0</b></div>
    <div class="kv"><label>捕获帧率</label><b id="s_cfps">-</b></div>
    <div class="kv"><label>已存图片</label><b id="s_imgs">0</b></div>
    <div class="kv"><label>丢帧 / 错误</label><b id="s_drop">0 / 0</b></div>
    <div class="kv"><label>源分辨率</label><b id="s_src">-</b></div>
    <div class="kv"><label>遥测延迟</label><b id="s_tage">-</b></div>
    <div class="kv"><label>画面延迟</label><b id="s_fage">-</b></div>
    <div class="kv"><label>挡位 / 转速</label><b id="s_gear">-</b></div>
    <div class="kv"><label>引导线偏移</label><b id="s_line">-</b></div>
  </div>

  <div class="card span2 ctl">
    <h2>采集控制</h2>
    <div>
      <label for="session">会话名称（编号自动递增，不会覆盖老数据）</label>
      <input id="session" placeholder="manual_lap">
    </div>
    <div>
      <label for="window">游戏窗口（自动识别）</label>
      <select id="window"><option value="">自动识别</option></select>
    </div>
    <div class="row">
      <button class="ghost" id="btnScan" style="flex:1">重新扫描窗口</button>
      <button class="ghost" id="btnPreview" style="flex:1">预览</button>
    </div>
    <div class="row">
      <button class="ghost" id="btnDoctor" style="flex:1">环境自检</button>
      <button class="ghost" id="btnData" style="flex:1">数据统计</button>
    </div>
    <div class="msg" id="msg"></div>
  </div>

  <details class="card span2">
    <summary>运行日志</summary>
    <pre id="log">（暂无日志）</pre>
  </details>

  <div class="span2 brand">
    <span id="brandLine">__CREDIT__</span>
    <span id="brandDir"></span>
  </div>
</main>

<footer>
  <button id="btnStop" disabled>停止并保存</button>
  <button id="btnStart">开始采集</button>
</footer>

<script>
const K = new URLSearchParams(location.search).get('k') || '';
const q = s => s + (s.includes('?') ? '&' : '?') + 'k=' + encodeURIComponent(K);
const $ = id => document.getElementById(id);
let logSeq = 0, msgTimer = null;

function say(text){
  $('msg').textContent = text || '';
  clearTimeout(msgTimer);
  if(text) msgTimer = setTimeout(()=>{ $('msg').textContent=''; }, 6000);
}

async function api(path, body){
  const opt = body ? {method:'POST', headers:{'Content-Type':'application/json'},
                      body: JSON.stringify(body)} : {};
  const res = await fetch(q('/api/' + path), opt);
  if(res.status === 403){ say('访问口令无效，请用完整网址打开（带 ?k=…）'); throw new Error('403'); }
  if(!res.ok) throw new Error('HTTP ' + res.status);
  const type = res.headers.get('content-type') || '';
  return type.includes('json') ? res.json() : res.text();
}

function setBar(el, v){ el.style.width = Math.max(0, Math.min(1, v)) * 100 + '%'; }

function render(s){
  const badge = $('badge');
  const ages = s.telemetry_age;
  let cls = 'badge', text = s.state_label || '-';
  if(s.state === 'running'){
    if(s.frames > 0 && ages > 2.0){ cls += ' wait'; text = '等待遥测'; }
    else { cls += ' run'; }
  } else if(s.state === 'error'){ cls += ' err'; }
  badge.className = cls; badge.textContent = text;

  $('kmh').textContent = Math.round((s.speed || 0) * 3.6);
  $('ms').textContent = (s.speed || 0).toFixed(1) + ' m/s';
  setBar($('thr'), s.accel || 0);
  setBar($('brk'), s.brake || 0);
  const st = s.steer || 0;
  $('str').style.width = Math.abs(st) * 50 + '%';
  $('str').style.marginLeft = st >= 0 ? '50%' : (50 - Math.abs(st) * 50) + '%';
  $('str').style.background = st >= 0 ? 'var(--amber)' : 'var(--cyan)';

  $('s_state').textContent = s.state_label || '-';
  $('s_sess').textContent = s.session || '-';
  $('s_frames').textContent = (s.frames || 0).toLocaleString();
  $('s_rfps').textContent = (s.record_fps || 0).toFixed(1);
  $('s_cfps').textContent = s.capture_captured ? (s.capture_fps || 0).toFixed(1) : '-';
  $('s_imgs').textContent = (s.images_saved || 0).toLocaleString();
  $('s_drop').textContent = (s.image_queue_dropped||0) + ' / ' + (s.capture_errors||0);
  $('s_src').textContent = s.source_width ? s.source_width + 'x' + s.source_height : '-';
  $('s_tage').textContent = s.telemetry_age >= 0 ? Math.round(s.telemetry_age*1000)+' ms' : '-';
  $('s_fage').textContent = s.frame_age >= 0 ? Math.round(s.frame_age*1000)+' ms' : '-';
  $('s_gear').textContent = (s.gear || 0) + ' 挡 / ' + Math.round(s.rpm || 0);
  $('s_line').textContent = (s.norm_line || 0).toFixed(2);
  $('brandDir').textContent = s.output_dir ? ('输出目录 ' + s.output_dir) : '';

  const running = s.state === 'running' || s.state === 'starting';
  $('btnStart').disabled = running;
  $('btnStop').disabled = !(s.state === 'running' || s.state === 'stopping' || s.state === 'starting');

  const hasFrame = s.frame_age >= 0 && s.frame_age < 3 && (running || s.preview_on);
  $('stream').style.display = hasFrame ? 'block' : 'none';
  $('off').style.display = hasFrame ? 'none' : 'flex';
}

async function tick(){
  try { render(await api('stats')); }
  catch(e){ $('badge').className='badge err'; $('badge').textContent='连接断开'; }
}

async function tickLog(){
  try{
    const r = await api('log?since=' + logSeq);
    if(r.lines && r.lines.length){
      const pre = $('log');
      if(logSeq === 0) pre.textContent = '';
      pre.textContent += r.lines.map(l => l.text).join('\n') + '\n';
      if(pre.textContent.length > 60000) pre.textContent = pre.textContent.slice(-40000);
      pre.scrollTop = pre.scrollHeight;
    }
    logSeq = r.seq || logSeq;
  }catch(e){}
}

async function scanWindows(keep){
  try{
    const r = await api('windows');
    const sel = $('window');
    const cur = keep ? sel.value : '';
    sel.innerHTML = '<option value="">自动识别</option>';
    (r.windows || []).forEach(w => {
      const o = document.createElement('option');
      o.value = String(w.hwnd); o.textContent = w.label;
      sel.appendChild(o);
    });
    if(cur) sel.value = cur;
    say((r.windows||[]).length ? ('发现 ' + r.windows.length + ' 个游戏窗口')
                              : '没找到极限竞速窗口，请先启动游戏并进入比赛');
  }catch(e){ say('扫描失败：' + e.message); }
}

$('btnStart').onclick = async () => {
  $('btnStart').disabled = true;
  try{
    const w = $('window').value;
    const r = await api('start', {session: $('session').value,
                                  window_hwnd: w ? parseInt(w,10) : 0});
    say(r.ok ? ('已开始采集：' + r.session) : ('启动失败：' + r.message));
  }catch(e){ say('启动失败：' + e.message); }
  tick();
};

$('btnStop').onclick = async () => {
  $('btnStop').disabled = true; say('正在保存…');
  try{
    const r = await api('stop', {});
    say('已保存 ' + (r.frames||0).toLocaleString() + ' 帧 / ' +
        (r.images_saved||0).toLocaleString() + ' 张图');
  }catch(e){ say('停止失败：' + e.message); }
  tick();
};

$('btnPreview').onclick = async () => {
  try{
    const w = $('window').value;
    const r = await api('preview', {window_hwnd: w ? parseInt(w,10) : 0});
    say(r.message || (r.ok ? '已开启预览' : '预览失败'));
  }catch(e){ say('预览失败：' + e.message); }
  tick();
};

$('btnScan').onclick = () => scanWindows(true);
$('btnDoctor').onclick = async () => {
  say('正在自检，约需 5 秒…');
  try{ const t = await api('doctor'); say(t.split('\n').slice(-3).join(' ').trim()); }
  catch(e){ say('自检失败：' + e.message); }
};
$('btnData').onclick = async () => {
  try{
    const r = await api('dataset');
    say('index.csv ' + (r.index_rows||0).toLocaleString() + ' 帧 / ' +
        (r.images_on_disk||0).toLocaleString() + ' 张图 / ' +
        Object.keys(r.sessions||{}).length + ' 个会话');
  }catch(e){ say('读取失败：' + e.message); }
};

$('stream').src = q('/stream.mjpg');
scanWindows(false);
tick(); tickLog();
setInterval(tick, 400);
setInterval(tickLog, 1200);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------- 工具

def render_page() -> bytes:
    """把品牌占位符替换成 branding.py 里的值，返回最终页面字节。"""
    from .branding import APP_NAME, PUBLISHER, credit
    html = (PAGE
            .replace("__APP_NAME__", APP_NAME)
            .replace("__PUBLISHER__", PUBLISHER)
            .replace("__CREDIT__", credit()))
    return html.encode("utf-8")


def lan_ip() -> str:
    """取本机在局域网里的地址（不会真的发包）。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        sock.close()


def ascii_qr(text: str) -> str:
    """用终端字符画一个二维码；没装 qrcode 库时返回空串。

    可选增强：手机扫码比手输网址省事得多，但不值得为它增加一个必装依赖。
    """
    try:
        import qrcode
    except Exception:
        return ""
    try:
        code = qrcode.QRCode(border=1)
        code.add_data(text)
        code.make(fit=True)
        matrix = code.get_matrix()
        lines = []
        width = len(matrix[0])
        for y in range(0, len(matrix), 2):
            row = []
            for x in range(width):
                top = matrix[y][x]
                bottom = matrix[y + 1][x] if y + 1 < len(matrix) else False
                if top and bottom:
                    row.append("█")
                elif top:
                    row.append("▀")
                elif bottom:
                    row.append("▄")
                else:
                    row.append(" ")
            lines.append("".join(row))
        return "\n".join(lines)
    except Exception:
        return ""


def _encode_jpeg(image, quality: int = 80) -> bytes | None:
    try:
        import cv2
        import numpy as np
        if not image.flags["C_CONTIGUOUS"]:
            image = np.ascontiguousarray(image)
        ok, buf = cv2.imencode(".jpg", image,
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _placeholder_jpeg(text: str = "NO SIGNAL") -> bytes | None:
    try:
        import cv2
        import numpy as np
        img = np.full((180, 320, 3), 18, dtype=np.uint8)
        cv2.putText(img, text, (60, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (120, 126, 134), 2)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        return buf.tobytes() if ok else None
    except Exception:
        return None


# ---------------------------------------------------------------- 服务器

class _Handler(BaseHTTPRequestHandler):
    server_version = f"{INTERNAL_NAME}/{VERSION}"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # ---- 基础设施 ----

    def log_message(self, *_args):
        """默认会把每个请求打到 stderr，这里静音。"""
        return

    @property
    def service(self):
        return self.server.service

    @property
    def token(self) -> str:
        return self.server.token

    def _authorized(self, query: dict) -> bool:
        if not self.token:
            return True
        supplied = (query.get("k") or [""])[0]
        return supplied == self.token

    def _query(self) -> dict:
        return parse_qs(urlparse(self.path).query)

    def _send(self, code: int, body: bytes, ctype: str,
              extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _json(self, payload, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _text(self, text: str, code: int = 200) -> None:
        self._send(code, text.encode("utf-8"), "text/plain; charset=utf-8")

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8")) or {}
        except Exception:
            return {}

    # ---- 路由 ----

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        query = self._query()

        if not self._authorized(query):
            self._text("访问口令无效。请使用打印出来的完整网址（带 ?k=…）。", 403)
            return

        if path in ("/", "/index.html"):
            self._send(200, render_page(), "text/html; charset=utf-8")
            return
        if path == "/api/stats":
            self._json(self.service.stats())
            return
        if path == "/api/windows":
            try:
                self._json({"windows": self.service.list_windows()})
            except Exception as exc:
                self._json({"windows": [], "error": str(exc)})
            return
        if path == "/api/log":
            try:
                since = int((query.get("since") or ["0"])[0])
            except ValueError:
                since = 0
            lines, seq = self.service.log_since(since)
            self._json({"lines": lines, "seq": seq})
            return
        if path == "/api/dataset":
            self._json(self.service.summary())
            return
        if path == "/api/doctor":
            report, _fail = self.service.doctor_text(deep=True)
            self._text(report)
            return
        if path == "/api/preview.jpg":
            frame = self.service.preview_frame()
            jpeg = _encode_jpeg(frame, 80) if frame is not None else None
            if jpeg is None:
                jpeg = _placeholder_jpeg()
            if jpeg is None:
                self._text("no image", 503)
                return
            self._send(200, jpeg, "image/jpeg")
            return
        if path == "/stream.mjpg":
            self._stream()
            return

        self._text("未找到", 404)

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        if not self._authorized(self._query()):
            self._json({"ok": False, "message": "访问口令无效"}, 403)
            return

        payload = self._read_json()

        if path == "/api/start":
            window_hwnd = int(payload.get("window_hwnd") or 0)
            window_title = ""
            if not window_hwnd:
                win = self.service.pick_window(str(payload.get("window") or ""))
                if win is not None:
                    window_hwnd, window_title = win.hwnd, win.title
            ok, message = self.service.start_recording(
                session_name=str(payload.get("session") or ""),
                window_title=window_title, window_hwnd=window_hwnd)
            self._json({"ok": ok, "message": message,
                        "session": message if ok else ""})
            return

        if path == "/api/stop":
            try:
                summary = self.service.stop_recording()
            except Exception as exc:
                self._json({"ok": False, "message": str(exc)}, 500)
                return
            self._json({"ok": True, **{k: v for k, v in summary.items()
                                       if isinstance(v, (int, float, str))}})
            return

        if path == "/api/preview":
            if self.service.preview_on:
                self.service.stop_preview()
                self._json({"ok": True, "message": "已停止预览"})
                return
            window_hwnd = int(payload.get("window_hwnd") or 0)
            window_title = ""
            if not window_hwnd:
                win = self.service.pick_window("")
                if win is not None:
                    window_hwnd, window_title = win.hwnd, win.title
            ok, message = self.service.start_preview(window_title, window_hwnd)
            self._json({"ok": ok, "message": message})
            return

        self._json({"ok": False, "message": "未知接口"}, 404)

    # ---- MJPEG 视频流 ----

    def _stream(self) -> None:
        boundary = "fhframe"
        self.send_response(200)
        self.send_header("Content-Type",
                         f"multipart/x-mixed-replace; boundary={boundary}")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        # 写阻塞时不要无限期挂住线程
        try:
            self.connection.settimeout(10.0)
        except Exception:
            pass

        placeholder = _placeholder_jpeg("NO SIGNAL")
        try:
            while not self.server.stopping:
                frame = self.service.preview_frame()
                if frame is None:
                    # 没有画面时也按 2fps 重复发占位帧：既让浏览器知道连接
                    # 还活着，也避免长连接被中间设备当成空闲连接掐掉。
                    jpeg, interval = placeholder, 0.5
                else:
                    jpeg, interval = _encode_jpeg(frame, 75), 1 / 15.0
                if jpeg is None:
                    time.sleep(0.1)
                    continue
                header = (f"--{boundary}\r\nContent-Type: image/jpeg\r\n"
                          f"Content-Length: {len(jpeg)}\r\n\r\n").encode()
                self.wfile.write(header + jpeg + b"\r\n")
                self.wfile.flush()
                time.sleep(interval)
        except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
            pass      # 浏览器关掉页面 / 切后台，正常结束
        except Exception:
            pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, service, token):
        super().__init__(addr, handler)
        self.service = service
        self.token = token
        self.stopping = False


class WebDashboard:
    """内置网页服务。start() 后返回可访问的网址。"""

    def __init__(self, service, host: str = "0.0.0.0", port: int = 8777,
                 token: str = ""):
        self.service = service
        self.host = host
        self.port = int(port)
        self.token = token
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None

    # ---- 生命周期 ----

    def start(self) -> tuple[bool, str, str]:
        """返回 (是否成功, 网址, 说明)。"""
        if self._server is not None:
            return True, self.url(), "已在运行"

        try:
            server = _Server((self.host, self.port), _Handler,
                             self.service, self.token)
        except OSError as exc:
            return False, "", f"端口 {self.port} 无法监听：{exc}"

        self._server = server
        self._thread = threading.Thread(target=server.serve_forever,
                                        kwargs={"poll_interval": 0.3},
                                        daemon=True, name="fh-web")
        self._thread.start()
        return True, self.url(), "已启动"

    def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.stopping = True
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    @property
    def running(self) -> bool:
        return self._server is not None

    # ---- 网址 ----

    def _suffix(self) -> str:
        return f"?k={self.token}" if self.token else ""

    def url(self, host: str = "") -> str:
        return f"http://{host or '127.0.0.1'}:{self.port}/{self._suffix()}"

    def urls(self) -> list[tuple[str, str]]:
        """[(说明, 网址)]，本机 + 局域网。"""
        items = [("本机", self.url("127.0.0.1"))]
        ip = lan_ip()
        if ip and ip != "127.0.0.1":
            items.append(("局域网（手机用这个）", self.url(ip)))
        return items

    def banner(self) -> str:
        from .branding import APP_NAME, PUBLISHER
        lines = ["", "=" * 64,
                 f"  {APP_NAME} v{VERSION} —— 网页远程查看已开启",
                 f"  by {PUBLISHER}",
                 "=" * 64]
        for label, url in self.urls():
            # 中文是双宽字符，用 str.ljust 对不齐，这里按显示宽度补空格
            width = sum(2 if ord(ch) > 0x2E80 else 1 for ch in label)
            lines.append(f"  {label}{' ' * max(0, 20 - width)}  {url}")
        lines.append("")
        lines.append("  同一个 Wi-Fi 下，用手机/平板/另一台电脑的浏览器")
        lines.append("  打开上面的「局域网」网址即可查看实时画面并控制采集。")
        if self.token:
            lines.append("  网址里的 ?k=... 是访问口令，请连口令一起复制；")
            lines.append("  没带口令的请求会被拒绝。")
        else:
            lines.append("  [注意] 已关闭访问口令，同一局域网内任何人都能打开。")
        lines.append("  首次使用时 Windows 可能弹出防火墙提示，选择「允许」。")
        lines.append("=" * 64)
        return "\n".join(lines)
