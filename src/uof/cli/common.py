"""uof.cli.common —— cli 三入口共享的小工具（配置加载 / 数据集 / 路径 / 网格配置）。"""

from __future__ import annotations

import pathlib
import time
from typing import List

import numpy as np
import yaml

from uof.io.synthetic import make_synthetic_scene


def load_config(path: str) -> dict:
    """读 YAML 配置（configs/smoke.yaml 等），缺省空 dict。"""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def results_dir(cfg: dict) -> pathlib.Path:
    """结果根目录（cfg.get("results_dir", "results")，相对于运行 cwd）。"""
    return pathlib.Path(cfg.get("results_dir", "results"))


def build_dataset(cfg: dict) -> List:
    """构建合成数据集：n_scenes 个 scene，seed = cfg.seed .. seed+n-1。"""
    n = int(cfg.get("n_scenes", 2))
    seed0 = int(cfg.get("seed", 0))
    return [make_synthetic_scene(seed=seed0 + i, cfg=cfg) for i in range(n)]


def make_run_id(prefix: str = "run") -> str:
    """生成运行 id：<prefix>_<yyyyMMdd_HHmmss>。"""
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"


def scene_grid_cfg(sc) -> dict:
    """从 SceneData.meta 构造 stratified_report 的 grid_cfg（体素中心世界坐标换算）。"""
    meta = sc.meta
    vs = meta.get("voxel_size", 0.2)
    rc = meta.get("range_cfg", {})
    origin = (rc["x"][0], rc["y"][0], rc["z"][0]) if rc else (0.0, 0.0, 0.0)
    return {"voxel_size": vs, "origin": origin, "dist": "xy"}


def set_seed(seed: int) -> None:
    """固定 torch / numpy 随机种子（CPU 冒烟可复现）。"""
    import torch

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))