"""uof.train —— 训练层：可训练模型装配、损失合成与最小训练循环。

对外接口：
    UOFTrainableModel(cfg)       端到端可训练模型（perception + forecast 串接）
    compute_losses(batch, model, cfg, device) -> dict    批量损失合成（契约 §4）
    fit(model, train_loader, cfg, device) -> dict        最小训练循环（契约 §4）
    SceneLoader(scenes, batch_size, seed)                确定性批量加载器
"""

from .model import UOFTrainableModel
from .losses import compute_losses, make_horizon_cond
from .trainer import fit, SceneLoader

__all__ = [
    "UOFTrainableModel",
    "compute_losses",
    "make_horizon_cond",
    "fit",
    "SceneLoader",
]