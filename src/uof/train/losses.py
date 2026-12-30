"""uof.train.losses —— 损失合成（UOF v0，契约 §4 train/losses.py）。

总损失（v0 实现，λ 默认值见 configs/smoke.yaml）：
    L_total = λ_fm·L_fm + λ_occ·L_occ + λ_temp·L_temp + λ_geo·L_geo
              + λ_unc·L_unc + λ_cls·L_cls

各分量（v0 口径，README 的"已知限制"一节有完整说明）：
    L_fm   条件流匹配 OT 损失（各 horizon 求和平均；CFMNet.loss_ot 闭式最优输运）
    L_occ  解码 logits（sigmoid）对 future_unknown_gt[k]（区域 mask_local 体素）的
           Dice + BCE（v0 只对当前帧未知区域内的体素做重建监督）
    L_temp 相邻 horizon 解码概率网格的 L1 差（简单时序正则）
    L_geo  0 占位（几何先验留待后续版本）
    L_unc  PerceptionUncertainty.uncertainty_loss（感知不确定性回归，λ_unc 默认 0.1）
    L_cls  UnknownHead 四态分类加权 CE（集成新增：保证 p_unknown 早期即可用于区域
           提取——区域为空时 fm/occ/temp 不产生梯度，链路靠 cls/unc 自举）

条件向量说明：make_cond（forecast/conditioning.py）的"第 3 标量槽=0.0 占位"
按 UOF 训练链路规格改作 `horizon_fraction = k / T_fut`，实现"每个未来时刻一条
条件流"的多未来分布条件化。

S1 数值配方（设计文档 §C3，均为 cfg 开关、默认值保持 v0 基线）：
  - z1_norm=True 时 CFM 起点 z0 取 U(-1,1)（与 RegionEncoder tanh 归一化后的
    z1 ∈ (-1,1)^d 同区间，避免分布错配），否则维持 z0 ~ N(0,1)（基线）。
  - gt_region_bootstrap_epochs=N>0 且 compute_losses(epoch) 的 epoch ∈ [1,N] 时，
    区域提取改用 GT 未来未知区域教师（sc.unknown_gt 连通域，region_source="gt"，
    train/losses.py -> model.perceive）；epoch>N 起切回感知概率提取。
    eval/val 不经 compute_losses，始终走感知概率路径，不受本开关影响。
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from uof.forecast.conditioning import make_cond


# --------------------------------------------------------------------------- #
# 条件构造（占位槽复用为 horizon_fraction）
# --------------------------------------------------------------------------- #
def build_region_context(per: Dict) -> "torch.Tensor | None":
    """P0-2 fix — 区域级 context（给 CFM 条件用）。

    之前 make_horizon_cond 的条件 c = [rho_bar, frac, k/T_fut, motion_feat(34),
    zeros(16)]：per-region 只有 3 个标量，没有区域内容/几何 → CFM 只能学 z 的
    边际分布（平均形状），无法区分不同区域。

    这里给每个区域补 23 维 context（cfg["region_context"]=True 时启用）：
      * feat_mean   : 区域 voxels 上 feat 的均值 (C'=16)
      * size_norm   : (sx/X, sy/Y, sz/Z)                 (3)
      * center_norm : bbox 中心归一化到 [-1,1]^3          (3)
      * mean_unknown_prob : 区域平均未知概率               (1)
    输入 per 需含 "feat"(C',X,Y,Z) torch 与 "crops"（extract_regions 产出）。

    Returns:
        (n_regions, 23) torch.Tensor（带梯度，接在 make_horizon_cond 的 c 末尾）。
    """
    n = int(per.get("n_regions", 0) or 0)
    if n == 0:
        return None
    feat = per["feat"]                # (C', X, Y, Z)
    C, X, Y, Z = feat.shape
    rows = []
    for crop in per["crops"]:
        m_np = np.asarray(crop["mask_local"], dtype=bool)
        m = torch.as_tensor(m_np, device=feat.device).reshape(-1)
        sl = crop["bbox"]
        fb = feat[:, sl[0], sl[1], sl[2]]          # (C', sx, sy, sz)
        fm = fb.reshape(C, -1)[:, m].mean(dim=1)   # (C',) 区域特征均值
        sx, sy, sz = crop["size"]
        sn = torch.tensor([sx / X, sy / Y, sz / Z], device=feat.device, dtype=feat.dtype)
        (x0, x1), (y0, y1), (z0, z1) = crop["bounds"]
        cn = torch.tensor(
            [(x0 + x1) / X * 2.0 - 1.0, (y0 + y1) / Y * 2.0 - 1.0, (z0 + z1) / Z * 2.0 - 1.0],
            device=feat.device, dtype=feat.dtype,
        )
        mu = torch.tensor([float(crop.get("mean_unknown_prob", 0.0) or 0.0)],
                          device=feat.device, dtype=feat.dtype)
        rows.append(torch.cat([fm, sn, cn, mu]))
    return torch.stack(rows)


def make_horizon_cond(
    crops: List[dict],
    motion_feat: np.ndarray,
    k: int,
    T_fut: int,
    d_latent: int,
    device: torch.device,
    region_ctx=None,
) -> torch.Tensor:
    """逐区域构造 horizon 条件向量，形如 (B, d_cond)。

    Args:
        crops: extract_regions 产出（含 mean_percep_unc / size / n_voxels）。
        motion_feat: np.ndarray (L,)，场景级运动统计向量（PerceptionUncertainty 输出）。
        k: horizon 序号（1..T_fut）。
        T_fut: 预测时域长度。
        d_latent: 潜维度（决定条件末段占位长度）。
        device: 输出张量设备。

    Returns:
        c_b: float (B, d_cond)。每行 = make_cond(...) 且第 3 标量槽（下标 2）
            被覆写为 horizon_fraction = k / T_fut（见 make_cond docstring 的占位说明）。
    """
    rows = []
    for crop in crops:
        unc = float(crop["mean_percep_unc"]) if crop.get("mean_percep_unc") is not None else 0.5
        size = crop["size"]
        vol = max(float(size[0] * size[1] * size[2]), 1.0)
        frac = float(crop.get("n_voxels", 0)) / vol  # 区域未知体素占比
        c = make_cond(unc, motion_feat, frac, d_latent)  # (d_cond,) np.float32
        c[2] = float(k) / float(T_fut)  # 占位槽 -> horizon_fraction
        rows.append(c)
    if not rows:
        extra = 0 if region_ctx is None else int(region_ctx.shape[-1])
        return torch.empty(
            0, 3 + int(motion_feat.shape[0]) + int(d_latent) + extra,
            device=device, dtype=torch.float32,
        )
    cb = torch.from_numpy(np.stack(rows)).to(device)  # (B, d_cond 基础)
    if region_ctx is not None:
        # P0-2 fix：条件追加区域 context（feat 池化/几何/mean_unknown_prob）
        rc = torch.as_tensor(region_ctx, device=device, dtype=cb.dtype)
        cb = torch.cat([cb, rc], dim=-1)
    return cb


# --------------------------------------------------------------------------- #
# 分量损失
# --------------------------------------------------------------------------- #
def _occ_loss(logits_k: torch.Tensor, crops: List[dict], gt_fut: np.ndarray,
              device: torch.device) -> torch.Tensor:
    """解码 logits 对未来 GT 的区域级 Dice+BCE（仅 mask_local 体素）。

    Args:
        logits_k: float (B, X, Y, Z)，Decoder 输出（区域 bbox 内有限、
            区域外 -inf；bbox 内非区域体素值不定，不参与损失）。
        crops: extract_regions 产出（含 bbox / mask_local）。
        gt_fut: bool (X, Y, Z)，future_unknown_gt[k]。
        device: 计算设备。

    Returns:
        0 维标量；对 B 个区域取均值。
    """
    total = torch.zeros((), device=device)
    n = 0
    for b, crop in enumerate(crops):
        m_np = np.asarray(crop["mask_local"], dtype=bool)
        if not m_np.any():
            continue
        cell = logits_k[b][crop["bbox"]]  # (sx,sy,sz)
        gt_roi = torch.as_tensor(
            np.asarray(gt_fut[crop["bbox"]], dtype=np.float32), device=device
        )  # (sx,sy,sz)
        m = torch.as_tensor(m_np, device=device)
        pv = cell[m]          # 区域体素 logits（有限）
        tv = gt_roi[m]        # 区域体素目标
        bce = F.binary_cross_entropy_with_logits(pv, tv)  # 数值稳定
        ps = torch.sigmoid(pv)
        inter = (ps * tv).sum()
        dice = 1.0 - 2.0 * inter / (ps.sum() + tv.sum() + 1e-6)
        total = total + bce + dice
        n += 1
    return total / max(n, 1)


def _temp_loss(prob_grids: List[torch.Tensor]) -> torch.Tensor:
    """相邻 horizon 解码概率网格的 L1 差均值（v0 简单时序正则）。

    Args:
        prob_grids: list[float (B, X, Y, Z)]，sigmoid 概率（区域外为 0）。

    Returns:
        0 维标量；无相邻对时返回 0。
    """
    dev = prob_grids[0].device if prob_grids else torch.device("cpu")
    if len(prob_grids) < 2:
        return torch.zeros((), device=dev)
    s = torch.zeros((), device=dev)
    n = 0
    for a, b in zip(prob_grids[:-1], prob_grids[1:]):
        s = s + (a - b).abs().mean()
        n += 1
    return s / n


def _cls_loss(
    logits4: torch.Tensor,
    four_t: torch.Tensor,
    unknown_gt: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """四态分类监督 = 加权 CE + 未知类二值 Dice+BCE（契约 §4"L_occ=Dice+CE on
    unknown_gt"的当前帧口径；集成里 L_occ 指未来解码重建，二值项并入 cls 分量）。

    Args:
        logits4: (4, X, Y, Z) float，UnknownHead 输出（类别维在前）。
        four_t: (X, Y, Z) int64，四态标签（io.loco 口径 0..3）。
        unknown_gt: (X, Y, Z) bool，当前帧未知占据 GT。
        device: 计算设备。

    Returns:
        0 维标量 = CE + (BCE + Dice)。
    """
    n_cls = logits4.shape[0]
    # cross_entropy 期望输入 (N, C)：UnknownHead 输出为 (C, X, Y, Z)，需把类别维移到末尾
    cl = logits4.permute(1, 2, 3, 0).reshape(-1, n_cls)  # (N, C)
    tg = four_t.reshape(-1)  # (N,)
    counts = torch.stack([(tg == c).sum().float() for c in range(n_cls)])
    total = counts.sum().clamp(min=1.0)
    w = (total / (float(n_cls) * counts.clamp(min=1.0))).clamp(max=25.0)
    ce = F.cross_entropy(cl, tg, weight=w)

    # 未知类二值 Dice+BCE：直接驱动 p_unknown，保证区域提取早期即可用
    p = torch.softmax(logits4, dim=0)[3]  # (X,Y,Z) ∈ (0,1)
    t = unknown_gt.float()
    bce = F.binary_cross_entropy(p, t)
    inter = (p * t).sum()
    dice = 1.0 - 2.0 * inter / (p.sum() + t.sum() + 1e-6)
    return ce + bce + dice


# --------------------------------------------------------------------------- #
# 单 scene 损失（带梯度累计，供 compute_losses 复用）
# --------------------------------------------------------------------------- #
def _scene_losses(
    model: torch.nn.Module, sc, cfg: Dict, device: torch.device,
    min_voxels: int, use_gt_regions: bool = False,
) -> Dict:
    """单 scene 的带梯度分量，包含感知自举（unc/cls）与区域预测（fm/occ/temp）。

    Args:
        use_gt_regions: True 时区域提取走 GT 未来未知区域教师（model.perceive
            region_source="gt"，§C3 配方 3 bootstrap 窗口内）。仅训练路径使用；
            eval/val 的 perceive 调用不传 region_source，恒走感知概率。

    Returns:
        dict：带梯度的标量 tensor（fm/occ/temp/geo/unc/cls）
            及统计（n_regions、region+crop 信息供日志）。
    """
    lam = dict(cfg.get("lambda", {}))
    lam_fm = float(lam.get("fm", 1.0))
    lam_occ = float(lam.get("occ", 1.0))
    lam_temp = float(lam.get("temp", 0.1))
    lam_geo = float(lam.get("geo", 0.0))
    lam_unc = float(cfg.get("lambda_unc", 0.1))
    lam_cls = float(cfg.get("lambda_cls", 1.0))
    # 防护 1（§C3 增补）：fm 逐 horizon loss 上限。长训练（~2 万步级）中
    # 个别病态样本/区域 latent 越界会使 OT 损失指数级放大并级联（实测 R2
    # e10 起 0.04->4.5->52->1703->6906），grad_clip 只裁总范数挡不住。
    # 逐 horizon clip 把单样本贡献限制在 fm_loss_clip 内；0=关闭（基线）。
    fm_clip = float(cfg.get("fm_loss_clip", 0.0))
    T_fut = int(cfg["T_fut"])

    per = model.perceive(
        sc, device, min_voxels=min_voxels,
        thresh=float(cfg.get("region_thresh", 0.5)),
        thresh_fallback=float(cfg.get("region_thresh_fallback", 0.3)),
        region_source="gt" if use_gt_regions else "prob",
    )
    Tf = float(T_fut)
    zero = torch.zeros((), device=device)
    # G2 修复：区域级风险监督（unc_risk_weight>0 时启用；默认 0 = 原行为）
    risk_w = float(cfg.get("unc_risk_weight", 0.0))
    unc_risk = zero.clone()

    unc_l = model.uncertainty.uncertainty_loss(
        per["feat"],
        per["logits4"],
        torch.from_numpy(np.asarray(sc.unknown_gt, dtype=bool)).to(device),
        torch.from_numpy(np.asarray(sc.mask_camera, dtype=bool)).to(device),
        mode=str(cfg.get("unc_loss_mode", "mse")),
        tau=float(cfg.get("unc_error_tau", 0.1)),
    )
    cls_l = _cls_loss(
        per["logits4"],
        torch.from_numpy(per["four_state"]).to(device),
        torch.from_numpy(np.asarray(sc.unknown_gt, dtype=bool)).to(device),
        device,
    )

    fm = zero.clone()
    occ = zero.clone()
    temp = zero.clone()
    crops: List[dict] = []
    forecast_mode = str(cfg.get("forecast_mode", "flow"))
    if per["n_regions"] > 0:
        crops = per["crops"]
        grid_cfg = {"grid_size": tuple(sc.semantics.shape), "mask_by_region": False}
        prob_grids: List[torch.Tensor] = []
        for k in range(1, T_fut + 1):
            gt_fut = np.asarray(sc.future_unknown_gt[k - 1], dtype=bool)
            # 目标端：区域 bbox 内未来占据真值 -> z1（端到端可微）
            z1 = model.region_encoder(crops, gt_fut)
            c_b = make_horizon_cond(
                crops, per["motion_feat"], k, T_fut, int(cfg["latent"]), device,
                region_ctx=per.get("region_ctx"),
            )
            if forecast_mode == "regression":
                # G3 确定性回归：z_hat = MLP(c) 直接回归 z1（目标 detach），
                # 解码用 z_hat；替代 flow matching 的 OT 损失（键名沿用 fm）。
                z_hat = model.reg_head(c_b)
                reg = torch.mean((z_hat - z1.detach()) ** 2)
                if fm_clip > 0:
                    reg = torch.clamp(reg, max=fm_clip)
                fm = fm + reg
                logits_k = model.decoder(z_hat, {"crops": crops}, grid_cfg)
            else:
                if bool(cfg.get("z1_norm", False)):
                    # z1 被 tanh 归一化到 (-1,1)^d：z0 同取 U(-1,1) 避免分布错配，
                    # CFM 目标 v_target = z1 - z0 ∈ (-2,2) 保持有界（§C3 配方 1）。
                    z0 = 2.0 * torch.rand_like(z1) - 1.0
                else:
                    z0 = torch.randn_like(z1)
                loss_k = model.cfm.loss_ot(z0, z1, c_b)
                if fm_clip > 0:
                    loss_k = torch.clamp(loss_k, max=fm_clip)
                fm = fm + loss_k
                logits_k = model.decoder(z1, {"crops": crops}, grid_cfg)
            occ = occ + _occ_loss(logits_k, crops, gt_fut, device)
            prob_grids.append(torch.sigmoid(logits_k))
            if risk_w > 0 and k == 1:
                unc_risk = model.uncertainty.region_risk_loss(
                    per["feat"], torch.sigmoid(logits_k), gt_fut, crops
                )
        fm, occ, temp = fm / Tf, occ / Tf, _temp_loss(prob_grids)

    geo = lam_geo * zero
    total = (
        lam_fm * fm + lam_occ * occ + lam_temp * temp
        + geo + lam_unc * unc_l + risk_w * unc_risk + lam_cls * cls_l
    )
    return {
        "fm": fm, "occ": occ, "temp": temp, "geo": geo, "unc": unc_l, "cls": cls_l,
        "unc_risk": unc_risk,
        "total": total, "n_regions": per["n_regions"], "crops": crops,
    }


# --------------------------------------------------------------------------- #
# 批量损失合成（契约 §4：compute_losses(batch, model, cfg) -> dict）
# --------------------------------------------------------------------------- #
def compute_losses(
    batch: List,
    model: torch.nn.Module,
    cfg: Dict,
    device: torch.device = torch.device("cpu"),
    epoch: int | None = None,
) -> Dict:
    """一个 batch（list[SceneData]）的总损失与分量（跨 scene 均值）。

    Args:
        batch: list[SceneData]（每项一个 scene）。
        model: UOFTrainableModel。
        cfg: dict，含 latent / T_fut / min_voxels / lambda / lambda_unc / lambda_cls；
            配方键（§C3）：z1_norm / cfm_lr_scale / gt_region_bootstrap_epochs。
        device: 计算设备。
        epoch: 1 基训练轮次（供 GT 区域 bootstrap 判断窗口：epoch <=
            cfg.gt_region_bootstrap_epochs 时区域提取用 GT 教师）。None 或
            gt_region_bootstrap_epochs=0 时恒走感知概率提取（基线）。

    Returns:
        dict：
            fm / occ / temp / geo / unc / cls: float 分量值（跨 scene 均值；
                区域为空的 scene 不贡献 fm/occ/temp）
            total: 标量 tensor（含梯度，供 backward）
            n_scenes / n_with_regions: int，统计信息

    Notes:
        GT 区域 bootstrap（§C3 配方 3）仅作用于本函数（训练路径）；评测走
        cli/eval 的 evaluate_scene -> model.perceive（region_source 默认 "prob"），
        不受本开关影响。
    """
    if not batch:
        raise RuntimeError("compute_losses 收到空 batch")
    n_boot = int(cfg.get("gt_region_bootstrap_epochs", 0))
    use_gt = 0 < n_boot and epoch is not None and 1 <= int(epoch) <= n_boot
    per_scene = [_scene_losses(model, sc, cfg, device,
                               int(cfg.get("min_voxels", 8)), use_gt_regions=use_gt)
                 for sc in batch]
    n_scenes = len(per_scene)
    n_with_regions = sum(1 for r in per_scene if r["n_regions"] > 0)
    n_valid = max(n_scenes, 1)
    n_region = max(n_with_regions, 1)

    out: Dict = {"fm": 0.0, "occ": 0.0, "temp": 0.0, "geo": 0.0, "unc": 0.0, "cls": 0.0,
                 "unc_risk": 0.0}
    for key in ("fm", "occ", "temp", "unc", "cls", "unc_risk"):
        out[key] = float(sum(r[key].item() for r in per_scene)) / (
            n_region if key in ("fm", "occ", "temp") else n_valid
        )
    total_batch = torch.stack([r["total"] for r in per_scene]).mean()
    out["total"] = total_batch
    out["n_scenes"] = n_scenes
    out["n_with_regions"] = n_with_regions
    return out