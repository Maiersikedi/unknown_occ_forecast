"""26 邻域连通域标记 —— 纯 numpy（禁止 scipy），契约 §4。

并查集实现：仅向前景体素传播标签，背景体素不参与（避免"搭桥"合并）。
对 200³ 网格（~64 万体素）也足够快（v0）。
"""
from __future__ import annotations

import numpy as np


def label_components(mask: np.ndarray) -> np.ndarray:
    """把二值掩膜标记为连通域。

    Args:
        mask: bool (X,Y,Z)，前景为 True。

    Returns:
        labels: int64 (X,Y,Z)，0=背景；第 i 个连通域标号为 i+1。
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"mask 应为 3 维，got {mask.ndim}")
    X, Y, Z = mask.shape
    idx = np.argwhere(mask)
    n = len(idx)
    labels = np.zeros(mask.shape, dtype=np.int64)
    if n == 0:
        return labels

    pos2n = {tuple(p): i for i, p in enumerate(idx)}
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 26 邻域：只处理 q 的编号 > p 的编号，每条边只并一次
    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)]
    for i, p in enumerate(idx):
        px, py, pz = int(p[0]), int(p[1]), int(p[2])
        for dx, dy, dz in offs:
            q = pos2n.get((px + dx, py + dy, pz + dz))
            if q is not None and q > i:
                union(i, q)

    labmap: dict = {}
    for i, p in enumerate(idx):
        r = find(i)
        if r not in labmap:
            labmap[r] = len(labmap) + 1
        labels[p[0], p[1], p[2]] = labmap[r]
    return labels
