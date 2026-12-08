"""uof.forecast.regions —— 未知占据区域提取（v0：区域级，无实例化）。

输入当前帧未知占据概率体素网格 unknown_prob (X, Y, Z)：阈值（默认 0.5）得到
未知掩膜，经 26 邻域连通域（uof.io.cc.label_components）聚类，剔除体素数
< min_voxels 的小区域。返回：
  - region_ids (X, Y, Z) int64：0 = 无区域；区域 i 的值为 i+1
    （与 crops 对齐：crops[i] 对应 id == i+1）
  - n_regions：保留区域个数
  - crops：区域元数据列表，每项 dict 含
      id / bbox（3 个 slice，numpy 轴序 X,Y,Z）/ bounds / size / n_voxels
      / mean_unknown_prob / mean_percep_unc（region_meta 提供 percep_unc 时）
      / mask_local（区域在 bbox 内的局部掩膜，供解码端可选门控）
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from uof.io import cc

# crops 字典字段名（供解码/上层统一引用）
K_ID = "id"
K_BBOX = "bbox"          # tuple[slice, slice, slice]，numpy 轴序 (X, Y, Z)
K_BOUNDS = "bounds"      # ((x0,x1),(y0,y1),(z0,z1)) 开区间，便于序列化
K_SIZE = "size"          # (sx, sy, sz)
K_N_VOXELS = "n_voxels"
K_MEAN_PROB = "mean_unknown_prob"
K_MEAN_UNC = "mean_percep_unc"
K_MASK_LOCAL = "mask_local"


def _to_numpy(a: Any) -> np.ndarray:
    """容忍 torch.Tensor / np.ndarray / 类数组输入，统一转 numpy。"""
    if hasattr(a, "detach"):  # torch.Tensor
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def extract_regions(
    unknown_prob: np.ndarray,
    min_voxels: int,
    thresh: float = 0.5,
    region_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, int, List[Dict[str, Any]]]:
    """从未知占据概率体素网格提取区域（连通域 + 小区域过滤 + 区域级统计）。

    Args:
        unknown_prob: float (X, Y, Z)，未知占据概率（0~1）。
        min_voxels: int，区域最小体素数，小于该值的小区域被丢弃。
        thresh: float，未知判定阈值 unknown_prob > thresh（默认 0.5）。
        region_meta: 可选 dict，调用方附带的信息；目前支持
            region_meta["percep_unc"]: float (X, Y, Z) 感知不确定性图，
            用于计算区域级 mean_percep_unc。

    Returns:
        region_ids: int64 (X, Y, Z)，0=无区域，区域 i 的值为 i+1。
        n_regions: int，保留的区域个数。
        crops: list[dict]，长度 n_regions，与 region_ids 值对齐（crops[i].id == i+1）；
            每项含 bbox 切片 / size / n_voxels / mean_unknown_prob /
            mean_percep_unc（未提供时 None）/ mask_local。
    """
    prob = _to_numpy(unknown_prob).astype(np.float32, copy=False)
    if prob.ndim != 3:
        raise ValueError(f"unknown_prob 需为 3D (X,Y,Z)，实际 shape={prob.shape}")
    min_voxels = int(min_voxels)

    region_ids = np.zeros(prob.shape, dtype=np.int64)
    if not np.any(prob > thresh):
        return region_ids, 0, []

    comps = cc.label_components(prob > thresh)  # int64 (X,Y,Z)，0=背景

    # 感知不确定性图（可选）—— 供区域级 mean_percep_unc 统计
    unc = None
    if region_meta is not None:
        raw_unc = region_meta.get("percep_unc")
        if raw_unc is not None:
            unc = _to_numpy(raw_unc).astype(np.float32, copy=False)
            if unc.shape != prob.shape:
                raise ValueError(
                    f"region_meta['percep_unc'] shape {unc.shape} 与 unknown_prob "
                    f"shape {prob.shape} 不一致"
                )

    crops: List[Dict[str, Any]] = []
    n_regions = 0
    n_comp = int(comps.max())
    for cid in range(1, n_comp + 1):
        sub = comps == cid  # bool (X,Y,Z)
        n = int(sub.sum())
        if n < min_voxels:
            continue
        n_regions += 1
        region_ids[sub] = n_regions

        xs, ys, zs = np.nonzero(sub)  # 轴序 0,1,2 = X,Y,Z
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        z0, z1 = int(zs.min()), int(zs.max()) + 1
        bbox = (slice(x0, x1), slice(y0, y1), slice(z0, z1))

        crop: Dict[str, Any] = {
            K_ID: n_regions,
            K_BBOX: bbox,
            K_BOUNDS: ((x0, x1), (y0, y1), (z0, z1)),
            K_SIZE: (x1 - x0, y1 - y0, z1 - z0),
            K_N_VOXELS: n,
            K_MEAN_PROB: float(np.mean(prob[sub], dtype=np.float64)),
            K_MEAN_UNC: (
                float(np.mean(unc[sub], dtype=np.float64)) if unc is not None else None
            ),
            K_MASK_LOCAL: sub[bbox].copy(),  # bool (sx, sy, sz)
        }
        crops.append(crop)

    return region_ids, n_regions, crops