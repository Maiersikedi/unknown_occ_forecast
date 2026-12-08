"""uof.io.pose —— 体素场 ego 对齐（t0-ego 系统一，Cam4DOcc/契约口径）。

把某帧"自身 ego 系"下的体素语义网格 warp 到 t0 ego 系：
  对 t0 网格每个体素中心 c：world = R0·c + T0；再投回源帧：c_src = R_s⁻¹(world − T_s)，
  取就近体素标签（最近邻，v1；抗锯齿留待改进）。
纯 numpy 向量化（200³ ≈ 640k 体素，一次 4 帧对齐 <1s）。
"""
from __future__ import annotations

import numpy as np


def quat_to_rotmat(q) -> np.ndarray:
    """[w,x,y,z] -> (3,3) body->global。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def align_grid_to_frame(
    sem_src: np.ndarray,
    pose_src,
    pose_t0,
    grid_cfg: dict,
    fill: int,
    out_grid: np.ndarray | None = None,
) -> np.ndarray:
    """把源帧语义体素（源 ego 系）重采样到 t0 ego 系网格。

    Args:
        sem_src: int (X,Y,Z)，源帧自身 ego 系的语义标签。
        pose_src: (translation(3), rotation(4))，源帧 ego 位姿（global 系）。
        pose_t0: (translation(3), rotation(4))，t0 帧 ego 位姿。
        grid_cfg: {"grid_size":(X,Y,Z), "voxel_size":float, "origin":(x,y,z)}。
        fill: 无对应体素（网格外）的填充值。
        out_grid: 可选，就地写入的 (X,Y,Z) 输出数组。

    Returns:
        int (X,Y,Z)，t0 ego 系下的语义标签。
    """
    X, Y, Z = grid_cfg["grid_size"]
    vs = float(grid_cfg["voxel_size"])
    ox, oy, oz = grid_cfg["origin"]
    xs = ox + (np.arange(X) + 0.5) * vs
    ys = oy + (np.arange(Y) + 0.5) * vs
    zs = oz + (np.arange(Z) + 0.5) * vs

    R0 = quat_to_rotmat(pose_t0[1])
    T0 = np.asarray(pose_t0[0], dtype=np.float64)
    Rs = quat_to_rotmat(pose_src[1])
    Ts = np.asarray(pose_src[0], dtype=np.float64)

    # t0 网格体素中心 -> world -> 源帧坐标
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    centers = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)  # (N,3)
    world = centers @ R0.T + T0
    src = (world - Ts) @ Rs  # R_s^T (world - T_s)

    # 就近体素索引
    i = np.floor((src[:, 0] - ox) / vs).astype(np.int64)
    j = np.floor((src[:, 1] - oy) / vs).astype(np.int64)
    k = np.floor((src[:, 2] - oz) / vs).astype(np.int64)
    valid = (i >= 0) & (i < X) & (j >= 0) & (j < Y) & (k >= 0) & (k < Z)
    # 读索引来自源帧坐标 floor；写入位置必须是 t0 网格行号（两者不同！）
    rows = np.flatnonzero(valid)
    i0, j0, k0 = np.unravel_index(rows, (X, Y, Z))
    vals = sem_src[i[valid], j[valid], k[valid]]

    out = np.full((X, Y, Z), fill, dtype=np.int64) if out_grid is None else out_grid
    out[i0, j0, k0] = vals
    return out