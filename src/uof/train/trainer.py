"""uof.train.trainer —— 最小训练循环（契约 §4，禁引入 pytorch-lightning）。

SceneLoader：把 list[SceneData] 按 batch_size 分批，每轮 __iter__ 重排
（固定 seed，确定性）。fit()：逐 batch compute_losses -> backward -> Adam step，
返回逐 epoch 的损失日志。

S1 数值配方（设计文档 §C3）：
  - cfm_lr_scale != 1.0 时 Adam 采用双参数组：CFM 臂（v_θ，参数名前缀 cfm.，
    见 CFM_PARAM_PREFIX）lr = base_lr * cfm_lr_scale，其余参数 base_lr；
    =1.0（默认）时单参数组，与旧版 Adam(model.parameters(), lr) 行为一致。
  - gt_region_bootstrap_epochs>0 时向 compute_losses 传当前 epoch（1 基），
    bootstrap 窗口内区域提取用 GT 教师，N+1 起切回感知概率（见 train/losses.py）。
"""

from __future__ import annotations

import math
import os
from typing import Dict, Iterator, List

import numpy as np
import torch

from .losses import compute_losses

# CFM 臂（v_θ 速度场）参数名前缀：UOFTrainableModel.cfm = CFMNet 注册在该名前，
# named_parameters() 的键均以 "cfm." 开头；cfm_lr_scale 参数分组按此前缀匹配。
# 若 CFMNet 被改名/移动，同步更新本常量即可（train/losses 不受影响）。
CFM_PARAM_PREFIX = "cfm."


def build_param_groups(model, base_lr, cfm_lr_scale):
    """按参数名构造 Adam 参数组（S1 配方 2：CFM 臂独立学习率）。

    Args:
        model: UOFTrainableModel。
        base_lr: 全局学习率。
        cfm_lr_scale: CFM 臂学习率缩放；== 1.0 时返回单参数组（与旧版
            Adam(model.parameters(), lr=base_lr) 一致，基线行为）。

    Returns:
        list[dict]：每组 {"params": [...], "lr": ...}。
            cfm_lr_scale == 1.0 —— 单组，lr=base_lr（基线，参数组数不变）。
            cfm_lr_scale != 1.0 —— 两组：非 CFM 参数 lr=base_lr；
            CFM 臂（参数名以 CFM_PARAM_PREFIX 开头）lr=base_lr*cfm_lr_scale。
            仅收集 requires_grad=True 参数（等价于 Adam 忽略冻结参数）。
    """
    scale = float(cfm_lr_scale)
    if scale == 1.0:
        return [{"params": [p for p in model.parameters() if p.requires_grad],
                 "lr": float(base_lr)}]
    cfm_params, rest_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (cfm_params if name.startswith(CFM_PARAM_PREFIX) else rest_params).append(p)
    groups = []
    if rest_params:
        groups.append({"params": rest_params, "lr": float(base_lr)})
    if cfm_params:
        groups.append({"params": cfm_params, "lr": float(base_lr) * scale})
    return groups


class SceneLoader:
    """简易 scene 批量加载器（内存场景列表，确定性重排）。

    Args:
        scenes: list[SceneData]。
        batch_size: 每批 scene 数。
        seed: 重排随机种子（每轮 __iter__ 使用同一 seed，保证确定性）。
    """

    def __init__(self, scenes: List, batch_size: int, seed: int = 0,
                 feature_cache=None, sample_per_epoch=None) -> None:
        self.scenes = list(scenes)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.feature_cache = feature_cache
        # 扩子集训练（防过拟合）：每 epoch 从全训练池随机抽 sample_per_epoch 帧。
        # None/0 = 每 epoch 遍历全量（基线行为）。
        self.sample_per_epoch = (
            int(sample_per_epoch) if sample_per_epoch else None
        )
        self._epoch = 0  # __iter__ 每轮自增，保证各 epoch 抽样不同（防固定子集过拟合）

    def __len__(self) -> int:
        return max(1, math.ceil(len(self.scenes) / self.batch_size))

    def __iter__(self) -> Iterator[List]:
        # 关键：每轮 epoch 用不同随机种子。若固定 seed，sample_per_epoch 会在
        # 每个 epoch 抽到完全相同的帧子集（固定子集上反复训练 -> 过拟合 ->
        # logits/分类损失爆炸，guard2b 实测 cls 2.1->133）。seed+epoch 让各轮
        # 抽样不同，覆盖全训练池。
        self._epoch += 1
        rng = np.random.default_rng(self.seed + self._epoch)
        idxs = rng.permutation(len(self.scenes))
        if self.sample_per_epoch:
            idxs = idxs[: self.sample_per_epoch]
        for i in range(0, len(idxs), self.batch_size):
            sub = idxs[i : i + self.batch_size]
            if self.feature_cache is not None:
                # 按需构建 + LRU（真实全量内存保护；合成模式 features 已存在，
                # ensure 只做 touch，零构建开销）
                for j in sub:
                    self.feature_cache.ensure(self.scenes[j])
            yield [self.scenes[j] for j in sub]


def fit(
    model: torch.nn.Module,
    train_loader,
    cfg: Dict,
    device: torch.device = torch.device("cpu"),
    save_dir=None,
    save_every: int = 0,
) -> Dict:
    """最小训练循环：逐 batch 取损失 -> backward -> Adam step。

    Args:
        model: UOFTrainableModel（compute_losses 兼容）。
        train_loader: 可迭代的可重放对象，每次迭代 yield list[SceneData]。
        cfg: dict，含 epochs / lr / lambda 等（透传给 compute_losses）。
            配方键（§C3）：cfm_lr_scale（CFM 臂学习率缩放，默认 1.0）、
            gt_region_bootstrap_epochs（GT 区域 bootstrap 窗口，默认 0）、
            z1_norm（透传给 compute_losses，默认 False）。
        device: 计算设备。

    Returns:
        log: dict（epochs / steps / losses[逐 epoch {epoch,fm,occ,temp,unc,cls,total}] /
            final）。
    """
    device = torch.device(device)
    model.to(device)
    model.train()
    epochs = max(1, int(cfg.get("epochs", 3)))
    lr = float(cfg.get("lr", 1e-3))
    cfm_lr_scale = float(cfg.get("cfm_lr_scale", 1.0))
    grad_clip = float(cfg.get("grad_clip", 5.0))
    # CFM 臂独立学习率（§C3 配方 2）：cfm_lr_scale==1.0（默认）时单参数组，与旧版
    # 一致；<1.0 时 CFM 参数 lr=lr*scale、其余 lr=lr（单一 Adam 多参数组，非双优化器）。
    opt = torch.optim.Adam(build_param_groups(model, lr, cfm_lr_scale))
    # 防护 2（§C3 增补）：LR 余弦衰减。恒 LR 在长训练后期易动荡（R2 晚发
    # 爆炸的伴生因素之一）。lr_cosine=True 时按 epoch 余弦退火到 eta_min；
    # 双参数组（CFM 臂）按各自 lr 等比衰减。默认 False（基线）。
    lr_cosine = bool(cfg.get("lr_cosine", False))
    eta_ratio = float(cfg.get("lr_cosine_eta_ratio", 0.1))
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=lr * eta_ratio)
        if lr_cosine else None
    )
    # 防护 3（§C3 增补）：异常 batch 跳过。单 batch total 非有限或超过阈值
    # （正常 ~1.9，explode 级 56+）时不做 backward/step，避免一次巨梯度
    # 把所有参数拽向病态；0=关闭（基线）。
    skip_thr = float(cfg.get("loss_skip_threshold", 0.0))

    step = 0
    epoch_logs: List[Dict] = []
    n_skipped_total = 0
    for ep in range(epochs):
        acc = {"fm": 0.0, "occ": 0.0, "temp": 0.0, "unc": 0.0, "cls": 0.0,
               "unc_risk": 0.0, "total": 0.0}
        n_batch = 0
        n_reg = 0
        n_skipped = 0
        for batch in train_loader:
            opt.zero_grad()
            # epoch（1 基）供 GT 区域 bootstrap 窗口判断（§C3 配方 3；
            # cfg gt_region_bootstrap_epochs=0 时无任何影响）。
            losses = compute_losses(batch, model, cfg, device, epoch=ep + 1)
            total_t = losses["total"]
            if not torch.isfinite(total_t).all() or (
                    skip_thr > 0 and total_t.detach().item() > skip_thr):
                n_skipped += 1
                n_skipped_total += 1
                if n_skipped <= 5 or n_skipped % 20 == 0:
                    print(f"[fit] 跳过异常 batch total={float(total_t):.2f} "
                          f"(epoch {ep + 1} skipped={n_skipped})")
                continue
            total_t.backward()
            # 梯度裁剪：防止早期 CFM 速度场偶发爆炸导致 NaN（CPU 冒烟稳健性）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            opt.step()
            step += 1
            n_batch += 1
            n_reg += int(losses.get("n_with_regions", 0))
            for k in ("fm", "occ", "temp", "unc", "cls", "unc_risk"):
                acc[k] += float(losses.get(k, 0.0))
            acc["total"] += float(losses["total"].item())

        if sched is not None:
            sched.step()  # 防护 2：每 epoch 一次余弦退火
        # 早停选优配套：每 save_every 个 epoch 存中间 checkpoint（train.py 训练后
        # 按训练 total 最低 epoch 回载，规避末段过拟合拖累最终指标）
        if save_dir is not None and int(save_every) > 0 and (ep + 1) % int(save_every) == 0:
            os.makedirs(str(save_dir), exist_ok=True)
            _ck_path = os.path.join(str(save_dir), f"epoch_{ep + 1:02d}.pt")
            torch.save(
                {"state_dict": model.state_dict(), "config": dict(cfg),
                 "epoch": ep + 1, "losses": epoch_logs[-1] if epoch_logs else {}},
                _ck_path,
            )
            print(f"[fit] checkpoint -> {_ck_path}")
        if n_batch == 0:
            continue
        for k in acc:
            acc[k] /= n_batch
        epoch_logs.append({"epoch": ep + 1, **acc, "scenes_with_regions": n_reg,
                           "skipped": n_skipped,
                           "lr": float(opt.param_groups[0]["lr"])})
        print(
            f"[fit] epoch {ep + 1}/{epochs} total={acc['total']:.4f} "
            f"fm={acc['fm']:.4f} occ={acc['occ']:.4f} temp={acc['temp']:.4f} "
            f"unc={acc['unc']:.4f} cls={acc['cls']:.4f} "
            f"unc_risk={acc.get('unc_risk', 0.0):.4f}"
        )

    return {
        "epochs": epochs,
        "steps": step,
        "skipped_total": n_skipped_total,
        "losses": epoch_logs,
        "final": epoch_logs[-1] if epoch_logs else {},
    }