"""uof.train.model —— 可训练端到端模型装配（UOF v0）。

把两段子链路串成单个 nn.Module（纯 torch，无 pytorch-lightning）：
    感知段：TemporalEncoder -> feat (C',X,Y,Z)
            UnknownHead(feat) -> logits4 (4,X,Y,Z)（四态分类）
            PerceptionUncertainty(feat) -> percep_unc / motion_feat
    预测段：RegionEncoder（未来占据 -> z1）-> CFMNet（条件流匹配）
            -> Decoder（区域潜 -> bbox 体素 logits）

对外主入口：
    UOFTrainableModel(cfg).perceive(sc, device, min_voxels, thresh) -> dict
感知前向 + 区域提取一次性完成，train/losses.py 与 cli/eval.py 共用。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch import nn

from uof.perception import TemporalEncoder, UnknownHead, PerceptionUncertainty
from uof.perception.uncertainty import UNKNOWN_CLASS_IDX
from uof.forecast import RegionEncoder, CFMNet, Decoder, extract_regions
from uof.io.loco import make_loco_labels


class UOFTrainableModel(nn.Module):
    """UOF 端到端可训练模型（v0 配置装配）。

    Args:
        cfg: dict，需含 keys：
            C（特征通道数）/ T（历史帧数）/ T_fut / latent（潜维度）；
            可选：d_feat（时空特征 C'，默认 16）、cfm_hidden / dec_hidden 等、
            z1_norm（RegionEncoder 输出归一化，§C3 配方 1，默认 False）。
    """

    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        C = int(cfg["C"])
        T = int(cfg["T"])
        self.T_fut = int(cfg["T_fut"])
        self.d_latent = int(cfg["latent"])
        # 防护 4（§C3 增补）：motion_feat L2 归一化。区域特征/运动统计
        # 是无界量，长训练中可能被推到极大尺度并放大 CFM 速度场；归一化
        # 固定范数（保留方向）后条件向量尺度稳定。默认 False（基线）。
        self.motion_feat_norm = bool(cfg.get("motion_feat_norm", False))
        self.d_feat = int(cfg.get("d_feat", 16))

        # 感知段
        self.temporal_encoder = TemporalEncoder(d_in=C, d_out=self.d_feat, T_in=T)
        self.unknown_head = UnknownHead(d_feat=self.d_feat, n_state=4)
        self.uncertainty = PerceptionUncertainty(d_feat=self.d_feat)

        # 条件维度：make_cond 的 3 标量槽 + motion_feat(L=2*C'+2) + d_latent 占位段
        # P0-2 fix: cfg["region_context"]=True 时追加 23 维区域 context (C'+7)
        self.use_region_context = bool(cfg.get("region_context", False))
        L = 2 * self.d_feat + 2
        self.d_ctx = (self.d_feat + 7) if self.use_region_context else 0
        self.d_cond = 3 + L + self.d_latent + self.d_ctx

        # 预测段
        self.region_encoder = RegionEncoder(
            d_latent=self.d_latent, z1_norm=bool(cfg.get("z1_norm", False))
        )
        self.cfm = CFMNet(
            self.d_latent,
            self.d_cond,
            d_hidden=int(cfg.get("cfm_hidden", 128)),
            n_hidden=int(cfg.get("cfm_hidden_layers", 3)),
        )
        self.decoder = Decoder(
            self.d_latent,
            d_hidden=int(cfg.get("dec_hidden", 64)),
            n_hidden=int(cfg.get("dec_hidden_layers", 2)),
            pos_enc_freqs=int(cfg.get("pos_enc_freqs", 3)),
        )
        # G3 判死实验（§5）：确定性回归基线。forecast_mode="regression" 时用
        # MLP(c 条件) 直接回归 z1（L2），推理单次前向、无采样随机性；
        # 与 flow matching 共享感知/区域/解码，仅替换「潜变量生成机制」。
        self.forecast_mode = str(cfg.get("forecast_mode", "flow"))
        if self.forecast_mode == "regression":
            self.reg_head = nn.Sequential(
                nn.Linear(self.d_cond, int(cfg.get("reg_hidden", 64))),
                nn.GELU(),
                nn.Linear(int(cfg.get("reg_hidden", 64)), self.d_latent),
            )
            if bool(cfg.get("z1_norm", False)):
                # 目标 z1 在 (-1,1)^d（tanh 后）：零初始化输出 = 先验中心（无偏起点）
                nn.init.zeros_(self.reg_head[-1].weight)
                nn.init.zeros_(self.reg_head[-1].bias)
        else:
            self.reg_head = None

    # ------------------------------------------------------------------ #
    # 感知前向 + 区域提取（train / eval 共用）
    # ------------------------------------------------------------------ #
    def perceive(
        self,
        sc,
        device: torch.device,
        min_voxels: int = 8,
        thresh: float = 0.5,
        thresh_fallback: float = 0.3,
        region_source: str = "prob",
    ) -> Dict:
        """单 scene 感知前向 + 区域提取，返回可供损失/评测使用的 dict。

        Args:
            sc: SceneData（io.scene）。
            device: 计算设备。
            min_voxels: 区域最小体素数（extract_regions）。
            thresh: 未知判定阈值（extract_regions，默认 0.5，契约口径）。
            thresh_fallback: 主阈值无区域时的兜底阈值（v0 链路可用性兜底，
                默认 0.3；0.3 仍无区域则返回空区域，评测侧"掉点不崩"）。
            region_source: 区域提取的区域来源：
                "prob"（默认）——感知概率 p_unknown 三级阈值链，train/eval 共用（基线）；
                "gt"——GT 未来未知区域教师（sc.unknown_gt 转 0/1 网格后 26 邻域
                连通域 + min_voxels 过滤，thresh=0.5），仅训练 bootstrap 窗口使用
                （§C3 配方 3）；eval/val 不传该参数，恒走 "prob"。

        Returns:
            dict，含 keys：
                feat        (C',X,Y,Z) tensor
                logits4     (4,X,Y,Z) tensor
                p_unknown   np.float32 (X,Y,Z)（未知类 softmax 概率，detached）
                percep_unc  np.float32 (X,Y,Z)（detached）
                motion_feat np.float32 (L,)（detached）
                four_state  np.int64 (X,Y,Z) 四态标签（io.loco 口径）
                unknown_gt  bool (X,Y,Z) 当前未知 GT
                mask_np     bool (X,Y,Z) 可见性掩膜
                region_ids  int64 (X,Y,Z)
                n_regions   int
                crops       list[dict]（extract_regions 产出）
        """
        X, Y, Z = sc.semantics.shape
        features = torch.from_numpy(np.asarray(sc.features, dtype=np.float32)).to(device)
        mask_np = np.asarray(sc.mask_camera, dtype=bool)
        mask_t = torch.from_numpy(mask_np).to(device)

        feat = self.temporal_encoder(features, mask_t)          # (C',X,Y,Z)
        logits4 = self.unknown_head(feat)                       # (4,X,Y,Z)
        unc_t, motion_t = self.uncertainty(feat)                # (1,X,Y,Z), (L,)

        p_unknown = (
            torch.softmax(logits4, dim=0)[UNKNOWN_CLASS_IDX]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )                                                       # (X,Y,Z)
        unc_np = unc_t.detach().cpu().numpy()[0].astype(np.float32)
        motion_np = motion_t.detach().cpu().numpy().astype(np.float32)
        if self.motion_feat_norm:
            _n = float(np.linalg.norm(motion_np)) + 1e-6
            motion_np = (motion_np / _n).astype(np.float32)
        four_state, unknown_gt = make_loco_labels(
            sc.semantics, sc.meta.get("held_out_class", 9)
        )

        if region_source not in ("prob", "gt"):
            raise ValueError(f"region_source 必须为 'prob' 或 'gt'，got {region_source!r}")
        if region_source == "gt":
            # GT 区域教师（§C3 配方 3）：unknown_gt 转 0/1 网格，26 邻域连通域 +
            # min_voxels 过滤；mean_percep_unc 仍取感知不确定性图（条件向量需要）。
            region_ids, n_regions, crops = extract_regions(
                np.asarray(sc.unknown_gt, dtype=np.float32),
                min_voxels=min_voxels,
                thresh=0.5,
                region_meta={"percep_unc": unc_np},
            )
        else:
            region_ids, n_regions, crops = extract_regions(
                p_unknown,
                min_voxels=min_voxels,
                thresh=thresh,
                region_meta={"percep_unc": unc_np},
            )
            if n_regions == 0 and float(thresh_fallback) < float(thresh):
                # v0 兜底 1：弱分类器早期 p_unknown 未过 0.5 时用较低阈值让
                # 区域 -> CFM 链路真正转起来（契约口径仍是 0.5，见 README）。
                region_ids, n_regions, crops = extract_regions(
                    p_unknown,
                    min_voxels=min_voxels,
                    thresh=thresh_fallback,
                    region_meta={"percep_unc": unc_np},
                )
            if n_regions == 0:
                # v0 兜底 2：四态 argmax 投票——未知类(3)赢的体素作 0/1 图，
                # 仍以 thresh=0.5 交给 extract_regions（链路可用性保证：pred/gt 逐
                # horizon 非空；分类器置信后自然迁移到 p_unknown>0.5 主路径）。
                vote = (logits4.detach().cpu().numpy().argmax(0) == UNKNOWN_CLASS_IDX)
                region_ids, n_regions, crops = extract_regions(
                    vote.astype(np.float32),
                    min_voxels=min_voxels,
                    thresh=0.5,
                    region_meta={"percep_unc": unc_np},
                )
        out = {
            "feat": feat,
            "logits4": logits4,
            "p_unknown": p_unknown,
            "percep_unc": unc_np,
            "motion_feat": motion_np,
            "four_state": four_state,
            "unknown_gt": unknown_gt,
            "mask_np": mask_np,
            "region_ids": region_ids,
            "n_regions": n_regions,
            "crops": crops,
        }
        if self.use_region_context and n_regions > 0:
            from uof.train.losses import build_region_context
            out["region_ctx"] = build_region_context(out)
        return out