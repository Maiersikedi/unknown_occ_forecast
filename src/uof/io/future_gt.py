"""未来未知占据 GT（契约 §1/§4）。

两条路径：
- 合成路径：build_future_unknown() 取 meta['future_unknown_world']（夹具直给）。
- 真实路径：build_future_unknown_nuscenes() —— 无外部依赖，直接解析 nuScenes
  官方 JSON（category/sample/sample_data/sample_annotation/ego_pose），把未来
  keyframe 中 held-out 类 box 经 t=0 ego 逆变换后体素化（Cam4DOcc 口径）；
  GO 块无 box，按世界静止近似（static_go_voxels 平移复制）。
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .scene import SceneData

# Occ3D 类名 -> nuScenes category 前缀（LOCO 可行性依据数据审计）
OCC3D_TO_NUSCENES_CATEGORY: dict = {
    "trailer": ("vehicle.trailer",),
    "construction_vehicle": ("vehicle.construction",),
    "bicycle": ("vehicle.bicycle",),
    "motorcycle": ("vehicle.motorcycle",),
}

_JSON_CACHE: dict = {}


def _load_json(root: str, fname: str) -> dict:
    key = (root, fname)
    if key not in _JSON_CACHE:
        import json
        with open(f"{root}/{fname}", "r", encoding="utf-8") as f:
            _JSON_CACHE[key] = json.load(f)
    return _JSON_CACHE[key]


def _quat_to_rotmat(q) -> np.ndarray:
    """nuScenes 四元数 [w,x,y,z] -> 3x3 旋转矩阵（body->global）。"""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _voxelize_box(center: np.ndarray, size: np.ndarray, q: np.ndarray,
                  T0: np.ndarray, R0: np.ndarray,
                  xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """全局系 box（center,size,q）-> t=0 ego 系（R0,T0）-> 轴上包围盒体素化。

    v1 简化：8 角点变换后取轴对齐包围盒（Cam4DOcc GMO 的 inflated 口径），
    旋转完整利用（角点变换），docstring 注明。
    """
    R = _quat_to_rotmat(q)
    half = np.asarray(size, dtype=np.float64) / 2.0
    corners = np.array([[sx * half[0], sy * half[1], sz * half[2]]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    world = (R @ corners.T).T + np.asarray(center, dtype=np.float64)
    local = (world - T0) @ R0  # 等价 R0^T (world - T0)
    lo = local.min(axis=0)
    hi = local.max(axis=0)
    m = (
        (xs[:, None, None] >= lo[0]) & (xs[:, None, None] <= hi[0])
        & (ys[None, :, None] >= lo[1]) & (ys[None, :, None] <= hi[1])
        & (zs[None, None, :] >= lo[2]) & (zs[None, None, :] <= hi[2])
    )
    return m


def build_future_unknown(sc: SceneData, ego_transforms: Optional[list] = None) -> list:
    """合成路径：取 meta['future_unknown_world'] 并校验形状。"""
    fut = sc.meta.get("future_unknown_world")
    if fut is None:
        raise NotImplementedError(
            "合成夹具请通过 meta['future_unknown_world'] 提供；真实数据用 "
            "build_future_unknown_nuscenes()"
        )
    out = [np.asarray(f, dtype=bool) for f in fut]
    sh = tuple(sc.semantics.shape)
    for i, f in enumerate(out):
        if tuple(f.shape) != sh:
            raise ValueError(f"future_unknown_world[{i}] 形状 {f.shape} != {sh}")
    return out


def build_future_unknown_nuscenes(
    nusc_root: str,
    t0_sample_token: str,
    held_out_categories: set,
    grid_cfg: dict,
    n_fut: int = 4,
    static_go_voxels: Optional[np.ndarray] = None,
) -> list:
    """真实路径：nuScenes 未来 keyframe 的 held-out 类 box -> t=0 ego 系体素。

    Args:
        nusc_root: nuScenes v1.0 目录（含 sample.json 等 5 个 JSON）。
        t0_sample_token: 当前 keyframe 的 sample token。
        held_out_categories: 视为未知的 nuScenes category 名集合
            （如 {"vehicle.trailer"}，来自 OCC3D_TO_NUSCENES_CATEGORY）。
        grid_cfg: 含 grid_size / voxel_size / origin。
        n_fut: 未来 keyframe 数（沿 sample['next'] 链）。
        static_go_voxels: bool (X,Y,Z) t=0 GO 体素（无 box，按世界静止复制到每帧）。

    Returns:
        list[bool (X,Y,Z)]，长度 n_fut，t=0 ego(LiDAR) 系。
    """
    samples = _load_json(nusc_root, "sample.json")
    sample_data = _load_json(nusc_root, "sample_data.json")
    annotations = _load_json(nusc_root, "sample_annotation.json")
    ego_poses = _load_json(nusc_root, "ego_pose.json")
    ego_by_token = {e["token"]: e for e in ego_poses}

    sample_by_token = {s["token"]: s for s in samples}
    sd_by_token = {s["token"]: s for s in sample_data}
    ann_by_sample: dict = {}
    for a in annotations:
        ann_by_sample.setdefault(a["sample_token"], []).append(a)

    G = grid_cfg["grid_size"]
    vs = grid_cfg["voxel_size"]
    ox, oy, oz = grid_cfg["origin"]
    xs = ox + (np.arange(G[0]) + 0.5) * vs
    ys = oy + (np.arange(G[1]) + 0.5) * vs
    zs = oz + (np.arange(G[2]) + 0.5) * vs

    # t=0 ego pose（LIDAR_TOP 通道）
    t0 = sample_by_token[t0_sample_token]
    t0_sd = sd_by_token[t0["data"]["LIDAR_TOP"]]
    t0_pose = ego_by_token[t0_sd["ego_pose_token"]]
    T0 = np.asarray(t0_pose["translation"], dtype=np.float64)
    R0 = _quat_to_rotmat(t0_pose["rotation"])

    fut_tokens = []
    cur = t0
    for _ in range(n_fut):
        nxt = cur.get("next")
        if not nxt or nxt == "":
            break
        cur = sample_by_token[nxt]
        fut_tokens.append(cur["token"])

    out = []
    sh = tuple(G)
    for ft in fut_tokens:
        grid = np.zeros(sh, dtype=bool)
        for a in ann_by_sample.get(ft, []):
            if a.get("category_name", "") not in held_out_categories:
                continue
            m = _voxelize_box(
                np.asarray(a["translation"]), np.asarray(a["size"]),
                np.asarray(a["rotation"]), T0, R0, xs, ys, zs,
            )
            grid |= m
        if static_go_voxels is not None:
            grid |= np.asarray(static_go_voxels, dtype=bool)
        out.append(grid)
    return out
