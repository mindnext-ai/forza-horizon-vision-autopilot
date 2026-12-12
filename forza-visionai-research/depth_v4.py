# -*- coding: utf-8 -*-
"""P1a 深度辅助头 + 已知位姿自监督光度损失（P1a LDIP 路线）。

组成
----
DepthHead: 从 backbone conv[7] (512,6,10) 上采样解码逆深度 (45x80 sigmoid)。
DrivingNetV4Depth: 继承 DrivingNetV4，zero-refactor 挂头（forward hook 抓
    conv[7] 特征，主输出 40 维与原版完全一致，旧权重无损兼容）。
photometric_loss: Monodepth2 式自监督，但**位姿来自遥测**（pos_x/pos_z/yaw），
    不需要 pose network。min-reprojection(t±Δ) + automask + edge-aware smoothness。

几何约定（已用数据验证，并在 P2 统一为水平 FOV）
------------------------
body 系: X=右, Y=上, Z=前; forward=(sin yaw, cos yaw)（世界 x,z 平面）;
chase cam: 后方 cam_back、高 cam_height、俯角 cam_pitch_deg、水平 FOV
cam_fov_deg（读 data/overlay_cam.json，与 vehicle_geometry / TrajectoryOverlay 一致）。
运动为平面运动假设（忽略俯仰/侧倾变化）—— chase cam 平滑滞后带来的残差
由 automask 吸收。这是估算训练信号，不是精确真值。
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v4 import DrivingNetV4
from vehicle_geometry import focal_length_px, validate_cam_calib

DEFAULT_CAM = {
    "cam_height": 2.8, "cam_back": 6.5,
    "cam_pitch_deg": 8.0, "cam_fov_deg": 75.0,
}
DEPTH_MIN_M = 2.0
DEPTH_MAX_M = 100.0


def load_cam_params(path):
    """读离线标定相机参数（F8 保存的 overlay_cam.json），缺失或越界时安全回退。"""
    cam = dict(DEFAULT_CAM)
    if path and os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                return validate_cam_calib(saved, strict=False)
        except Exception:
            pass
    return cam


class DepthHead(nn.Module):
    """conv[7] 特征 -> 逆深度图。轻量 4 级上采样解码，输出 sigmoid 逆深度。"""

    def __init__(self):
        super().__init__()
        self.dec = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(self, feat):
        """feat: (B,512,6,10) -> invdepth (B,1,45,80) sigmoid 0~1。"""
        return torch.sigmoid(self.dec(feat))


class DrivingNetV4Depth(DrivingNetV4):
    """DrivingNetV4 + 深度辅助头（hook 抓 conv[7]，主 forward 零改动）。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.depth_head = DepthHead()
        self._conv7_feat = None
        self.conv[7].register_forward_hook(self._grab_conv7)

    def _grab_conv7(self, _m, _i, output):
        self._conv7_feat = output

    @torch.no_grad()
    def predict_invdepth(self):
        """需先跑一次 forward；返回 (B,1,45,80) 逆深度。"""
        assert self._conv7_feat is not None, "先调用 forward 再取深度"
        return self.depth_head(self._conv7_feat.detach())


# ---------------- 自监督光度几何 ----------------

def _rot_y(psi):
    """绕 Y 轴旋转矩阵 (B,3,3)：body->world，body forward=(sinψ,·,cosψ)。"""
    c = torch.atleast_1d(torch.cos(psi))
    s = torch.atleast_1d(torch.sin(psi))
    o = torch.zeros_like(c)
    i = torch.ones_like(c)
    return torch.stack([
        torch.stack([c, o, s], -1), torch.stack([o, i, o], -1),
        torch.stack([-s, o, c], -1)], -2)          # (B,3,3)


def _rot_x(theta):
    """绕 X 轴旋转 (B,3,3)：用于相机俯角（X=右, Y=上, Z=前）。"""
    c = torch.atleast_1d(torch.cos(theta))
    s = torch.atleast_1d(torch.sin(theta))
    o = torch.zeros_like(c)
    i = torch.ones_like(c)
    return torch.stack([
        torch.stack([i, o, o], -1), torch.stack([o, c, -s], -1),
        torch.stack([o, s, c], -1)], -2)


def pixel_rays(H, W, cam, device):
    """相机系像素射线 -> body 系（含俯角），按水平 FOV 内参构造。"""
    fx, fy, cx, cy = _intrinsics(H, W, cam)
    u = torch.arange(W, device=device, dtype=torch.float32)
    v = torch.arange(H, device=device, dtype=torch.float32)
    uu, vv = torch.meshgrid(u, v, indexing="xy")   # (H,W)
    d_cam = torch.stack([(uu - cx) / fx, (vv - cy) / fy,
                         torch.ones_like(uu)])     # X右 Y下 Z前
    d_body = torch.stack([d_cam[0], -d_cam[1], d_cam[2]])  # Y 翻成上正
    theta = math.radians(cam["cam_pitch_deg"])
    rx = _rot_x(torch.tensor(theta, device=device))
    return (rx[0] @ d_body.reshape(3, -1)).reshape(3, H, W), (fx, fy, cx, cy)


def reproject(invdepth, pose, rays, H, W, cam, depth_res_hw):
    """把 t0 视角的像素按深度反投影到 t1 视角。

    invdepth: (B,1,h,w) sigmoid
    pose: dict(tensors (B,)) yaw0,yaw1,dx,dz  (世界系位移 dx,dz)
    rays: (3,H,W) t0 相机像素射线（body 系, 单位深度）
    返回: coords (B,2,H,W) 采样网格（目标图像归一化坐标）, valid (B,1,H,W)
    """
    B = invdepth.shape[0]
    device = invdepth.device
    pose = {k: v.float().to(device) if torch.is_tensor(v) else torch.tensor(
                float(v), device=device) for k, v in pose.items()}
    a = F.interpolate(invdepth, size=(H, W), mode="bilinear",
                      align_corners=False)          # (B,1,H,W)
    depth = 1.0 / (a * (1.0 / DEPTH_MIN_M - 1.0 / DEPTH_MAX_M)
                   + 1.0 / DEPTH_MAX_M)             # 米
    P0 = rays.reshape(3, -1).unsqueeze(0) * depth.reshape(B, 1, -1)  # (B,3,HW)

    yaw_rel = pose["yaw1"] - pose["yaw0"]           # body0 -> body1 旋转
    R = _rot_y(-yaw_rel)                            # R_yaw1^T @ R_yaw0
    # T = R_yaw1^T @ (Δp + R_yaw0·off - R_yaw1·off)，off=(0,0,-back) body 系
    off = torch.tensor([0.0, 0.0, -float(cam["cam_back"])],
                       device=device).reshape(3, 1)
    off0 = _rot_y(pose["yaw0"]) @ off.expand(B, 3, 1)        # (B,3,1)
    off1 = _rot_y(pose["yaw1"]) @ off.expand(B, 3, 1)
    dp = torch.stack([pose["dx"], torch.zeros_like(pose["dx"]),
                      pose["dz"]], dim=1).unsqueeze(-1)      # (B,3,1) pos1-pos0
    dcam_w = -dp + off0 - off1     # campos0-campos1（世界系）
    T = _rot_y(pose["yaw1"]).transpose(1, 2) @ dcam_w        # 转到 body1

    P1 = R @ P0 + T                                          # (B,3,HW) cam1 body 系
    # 相机系（含俯角逆变换）：body -> cam（Y 上 -> Y 下）
    theta = math.radians(cam["cam_pitch_deg"])
    rx_inv = _rot_x(torch.tensor(-theta, device=device))
    Pc = rx_inv[0].unsqueeze(0) @ P1
    fx, fy, cx, cy = _intrinsics(H, W, cam)
    Z = Pc[:, 2].clamp_min(1e-3)
    u1 = cx + fx * Pc[:, 0] / Z
    v1 = cy - fy * Pc[:, 1] / Z
    valid = ((Z > 0.5) & (u1 >= 0) & (u1 <= W - 1)
             & (v1 >= 0) & (v1 <= H - 1)).float().reshape(B, 1, H, W)
    # 深度图原分辨率的有效性（供上采样一致性）：低分辨率下也做一次粗判
    grid = torch.stack([u1 / max(W - 1, 1) * 2 - 1,
                        v1 / max(H - 1, 1) * 2 - 1], dim=-1)  # (B,HW,2)
    return grid.reshape(B, H, W, 2), valid, depth


def _intrinsics(H, W, cam):
    f = focal_length_px(cam, W)
    if f <= 1e-6:
        raise ValueError(f"无效相机水平 FOV: {cam.get('cam_fov_deg')!r}")
    return f, f, W / 2.0, H / 2.0


def _avg_pool3(x):
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)


def ssim(x, y):
    """Monodepth2 式 SSIM（3x3 窗口，replicate padding 保持分辨率）。"""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_x = _avg_pool3(x)
    mu_y = _avg_pool3(y)
    sigma_x = _avg_pool3(x * x) - mu_x ** 2
    sigma_y = _avg_pool3(y * y) - mu_y ** 2
    sigma_xy = _avg_pool3(x * y) - mu_x * mu_y
    ssim_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    ssim_d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
    return torch.clamp((1 - ssim_n / ssim_d) / 2, 0, 1)


def _reproj_errs(pred_img, target_imgs, invdepth, poses, rays, cam):
    """min-reprojection 误差图（含 automask）。返回 (err_min, mask, automask)。"""
    B, K, _, H, W = target_imgs.shape
    errors = []
    for k in range(K):
        grid, valid, _ = reproject(invdepth, poses[k], rays, H, W, cam,
                                   invdepth.shape[-2:])
        warped = F.grid_sample(target_imgs[:, k], grid, mode="bilinear",
                               padding_mode="border", align_corners=True)
        err = (pred_img - warped).abs().mean(dim=1, keepdim=True) * 0.85 \
            + ssim(pred_img, warped).mean(dim=1, keepdim=True)
        errors.append(err * valid + 1e6 * (1 - valid))
    err_stack = torch.cat(errors, dim=1)                 # (B,K,1,H,W)
    min_err, _idx = err_stack.min(dim=1)                 # (B,1,H,W)

    id_err = []
    for k in range(K):
        err = (pred_img - target_imgs[:, k]).abs().mean(dim=1, keepdim=True) * 0.85 \
            + ssim(pred_img, target_imgs[:, k]).mean(dim=1, keepdim=True)
        id_err.append(err)
    id_err = torch.cat(id_err, dim=1).min(dim=1, keepdim=True).values
    mask = (min_err < id_err).float()
    return min_err, mask, id_err


def compute_plane_invdepth(rays, cam, depth_hw, v_band=(55, 152),
                           d_range=(2.0, 60.0)):
    """地面平面先验：已知相机高度 -> 地面像素的解析深度。

    rays: (3,H,W) body 系射线（pixel_rays 产物）
    返回 (a_plane, mask)，形状 (1,1,h,w)：地面命中且在 d_range 内的像素为 1。
    平面假设只在世界 Y 方向成立（FH 赛道局部近似平坦），车辆/障碍物像素
    不满足平面 -> 由调用方做共识门控。
    """
    h_d, w_d = depth_hw
    H, W = rays.shape[1], rays.shape[2]
    t_plane = -float(cam["cam_height"]) / rays[1].clamp(max=-1e-4)   # (H,W)
    v = torch.arange(H, device=rays.device).float().unsqueeze(1)
    band = ((v >= v_band[0]) & (v <= v_band[1])).expand(H, W)
    ok = band & (t_plane >= d_range[0]) & (t_plane <= d_range[1])
    a = (1.0 / t_plane - 1.0 / DEPTH_MAX_M) / (1.0 / DEPTH_MIN_M - 1.0 / DEPTH_MAX_M)
    a = a.clamp(0, 1)
    # 池化到深度分辨率：块内 ok 占比过半才算有效，t 取块均值
    pad_h = (H // h_d) * h_d
    pad_w = (W // w_d) * w_d
    a_b = a[:pad_h, :pad_w].reshape(h_d, H // h_d, w_d, W // w_d)
    m_b = ok[:pad_h, :pad_w].float().reshape(h_d, H // h_d, w_d, W // w_d)
    t_b = t_plane[:pad_h, :pad_w].reshape(h_d, H // h_d, w_d, W // w_d)
    frac = m_b.mean(dim=(1, 3))
    t_mean = (t_b * m_b).sum(dim=(1, 3)) / m_b.sum(dim=(1, 3)).clamp_min(1e-6)
    a_out = (1.0 / t_mean - 1.0 / DEPTH_MAX_M) / (1.0 / DEPTH_MIN_M - 1.0 / DEPTH_MAX_M)
    a_out = a_out.clamp(0, 1)
    mask = (frac > 0.5).float()
    return a_out.unsqueeze(0).unsqueeze(0), mask.unsqueeze(0).unsqueeze(0)


def photometric_loss(pred_img, target_imgs, invdepth, poses, rays, cam,
                     smooth_weight=1e-3):
    """min-reprojection 光度损失。返回 (loss, metrics, min_err_map)。"""
    B, K, _, H, W = target_imgs.shape
    min_err, mask, _id = _reproj_errs(pred_img, target_imgs, invdepth,
                                      poses, rays, cam)
    pix_loss = (min_err * mask).sum() / (mask.sum().clamp_min(1.0) * 3 + 1e-8)

    # edge-aware smoothness（在逆深度上，低分辨率即可）
    d = invdepth
    gx = (d[:, :, :, 1:] - d[:, :, :, :-1]).abs().mean()
    gy = (d[:, :, 1:, :] - d[:, :, :-1, :]).abs().mean()
    smooth = gx + gy

    loss = pix_loss + smooth_weight * smooth
    metrics = {"pix": float(pix_loss.item()),
               "smooth": float(smooth.item()),
               "mask_frac": float(mask.mean().item())}
    return loss, metrics, min_err.detach()


def build_pose_pairs(df, stride_frames):
    """由 index.csv 构造 (anchor, t±Δ) 位姿对。

    返回 list of dict(session, fi0, path0, paths_stack, target_{plus,minus}...,
                      yaw0, yaw1, yaw_m1, dx, dz, dxm, dzm)
    仅保留前后 Δ 帧都存在于同 session 的锚点。
    """
    out = []
    for sess, g in df.groupby("session"):
        g = g.sort_values("frame_index")
        fi2row = {int(r.frame_index): r for r in g.itertuples()}
        for fi, r in fi2row.items():
            rp, rm = fi2row.get(fi + stride_frames), fi2row.get(fi - stride_frames)
            if rp is None or rm is None:
                continue
            out.append({
                "session": sess, "fi": fi, "path": r.image_path,
                "yaw0": float(r.yaw), "x0": float(r.pos_x), "z0": float(r.pos_z),
                "path_p": rp.image_path, "yaw1": float(rp.yaw),
                "dx": float(rp.pos_x - r.pos_x), "dz": float(rp.pos_z - r.pos_z),
                "path_m": rm.image_path, "yawm1": float(rm.yaw),
                "dxm": float(rm.pos_x - r.pos_x), "dzm": float(rm.pos_z - r.pos_z),
            })
    return out
