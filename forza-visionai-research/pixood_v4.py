# -*- coding: utf-8 -*-
"""P0 PixOOD：像素级分布外(OOD)检测安全监视层（CVPR'24 PixOOD 思路的轻量落地版）。

原理
----
复用 DrivingNetV4 backbone 中层特征（默认 conv[6] = ResNet-18 layer3，
256ch × 11 × 20），对"分布内(ID)"帧拟合逐通道对角高斯统计量；推理时对每个
空间格子计算归一化偏离度（对角 Mahalanobis 距离），得到 cell 级 OOD 分数图；
帧级分数取最异常 top-k% 格子的均值——对"局部异常"（回放浮层、菜单贴片、
Mod 车辆、极端天气块）敏感，同时对整体光照漂移也有响应。

免训练：不改模型任何权重，只需在 ID 数据上前向一次拟合统计量
（见 calibrate_pixood.py）。推理接入 drive_v4.py 时特征由 forward hook
顺手捕获，评分本身只做一次逐通道 z-score + top-k，约 1~3ms。

接口
----
    mon = PixOODMonitor(model, layer_idx=6)
    mon.fit(feature_batch)              # 校准阶段
    score, cell_map = mon.score_current()   # 推理阶段（hook 已抓特征）
    mon.save(path) / PixOODMonitor.load(model, path)

阈值约定
--------
    score <  warn_thresh          -> NORMAL
    warn <= score < alert_thresh  -> WARN（记录/可视化）
    score >= alert_thresh         -> ALERT（联动安全层）
"""

import json

import numpy as np
import torch


class PixOODMonitor:
    """挂接在 backbone 指定层上的免训练 OOD 监视器。"""

    def __init__(self, model, layer_idx=6, topk_frac=0.10):
        self.model = model
        self.layer_idx = int(layer_idx)
        self.topk_frac = float(topk_frac)
        self._feat = None
        self._hook = model.conv[self.layer_idx].register_forward_hook(self._hook_fn)
        # 统计量 (1, C, 1, 1)，broadcast 到 (1, C, h, w)
        self.mu = None
        self.sd = None
        self.warn_thresh = None
        self.alert_thresh = None
        self.id_mean = None   # ID 帧级分数分布（校准时记录，便于日志）
        self.id_std = None

    # ---- hook ----
    def _hook_fn(self, _module, _inputs, output):
        self._feat = output.detach()

    # ---- 校准 ----
    @torch.no_grad()
    def fit(self, feats, shrink=0.3):
        """feats: (N, C, h, w) tensor 或 numpy。

        拟合**逐空间位置**的逐通道 mean/std（chase cam 视角固定，天空/路面/
        车头各格子分布差异极大，全局池化会把结构性异常淹没在背景里）。
        shrink: 向全局 std 收缩的比例，防小样本 std 噪声（0=纯逐位置）。
        """
        if isinstance(feats, np.ndarray):
            feats = torch.from_numpy(feats)
        x = feats.float()
        mu_loc = x.mean(dim=0, keepdim=True)                    # (1,C,h,w)
        sd_loc = x.std(dim=0, keepdim=True)
        sd_glob = x.std(dim=(0, 2, 3), keepdim=True)            # (1,C,1,1)
        self.mu = mu_loc
        self.sd = (sd_loc + shrink * sd_glob).clamp_min(1e-4)
        return self

    # ---- 评分 ----
    @torch.no_grad()
    def score_feature(self, feat):
        """feat: (1, C, h, w) -> (frame_score: float, cell_map: (h, w) ndarray)"""
        if self.mu is None:
            raise RuntimeError("PixOODMonitor 未校准：先调用 fit() 或 load()")
        f = feat.float().to(self.mu.device)
        z = (f - self.mu) / self.sd
        dmap = torch.sqrt((z * z).mean(dim=1, keepdim=True))  # (1,1,h,w)
        cell = dmap.flatten()
        k = max(1, int(round(cell.numel() * self.topk_frac)))
        frame_score = float(torch.topk(cell, k).values.mean().item())
        return frame_score, dmap[0, 0].cpu().numpy()

    @torch.no_grad()
    def score_batch(self, feats):
        """feats: (N, C, h, w) -> (scores: (N,) ndarray, dmaps: (N,h,w) ndarray)"""
        f = feats.float().to(self.mu.device)
        z = (f - self.mu) / self.sd
        dmap = torch.sqrt((z * z).mean(dim=1, keepdim=True))  # (N,1,h,w)
        n, _, h, w = dmap.shape
        flat = dmap.reshape(n, -1)
        k = max(1, int(round(flat.shape[1] * self.topk_frac)))
        scores = torch.topk(flat, k, dim=1).values.mean(dim=1)
        return (scores.cpu().numpy(),
                dmap[:, 0].cpu().numpy())

    def score_current(self):
        """用最近一次前向 hook 到的特征评分。返回 (score, cell_map) 或 (None, None)。"""
        if self._feat is None or self.mu is None:
            return None, None
        return self.score_feature(self._feat)

    # ---- 持久化 ----
    def save(self, path, extra_meta=None):
        assert self.mu is not None, "未校准，无可保存的统计量"
        meta = {
            "layer_idx": self.layer_idx,
            "topk_frac": self.topk_frac,
            "warn_thresh": self.warn_thresh,
            "alert_thresh": self.alert_thresh,
            "id_mean": self.id_mean,
            "id_std": self.id_std,
        }
        if extra_meta:
            meta.update(extra_meta)
        np.savez_compressed(
            path,
            mu=self.mu.squeeze(0).cpu().numpy(),   # (C,h,w)
            sd=self.sd.squeeze(0).cpu().numpy(),   # (C,h,w)
            meta=json.dumps(meta, ensure_ascii=False),
        )
        print(f"[PixOOD] 统计量已保存: {path}")

    @classmethod
    def load(cls, model, path):
        """从 npz 恢复监视器并重新挂 hook 到 model.conv[layer_idx]。"""
        with np.load(path, allow_pickle=False) as z:
            mu = z["mu"]
            sd = z["sd"]
            meta = json.loads(str(z["meta"]))
        mon = cls(model, layer_idx=meta.get("layer_idx", 6),
                  topk_frac=meta.get("topk_frac", 0.10))
        dev = next(model.parameters()).device
        # mu/sd: (C,h,w) -> (1,C,h,w)
        mu = mu[None].astype(np.float32)
        sd = sd[None].astype(np.float32)
        mon.mu = torch.from_numpy(mu).to(dev)
        mon.sd = torch.from_numpy(sd).to(dev)
        mon.warn_thresh = meta.get("warn_thresh")
        mon.alert_thresh = meta.get("alert_thresh")
        mon.id_mean = meta.get("id_mean")
        mon.id_std = meta.get("id_std")
        if mon.warn_thresh is None or mon.alert_thresh is None:
            raise RuntimeError("stats 文件缺少阈值（先用 calibrate_pixood.py 校准）")
        return mon

    def __repr__(self):
        return (f"PixOODMonitor(layer={self.layer_idx}, topk={self.topk_frac}, "
                f"warn={self.warn_thresh}, alert={self.alert_thresh})")
