"""合成场景夹具 —— 让全链路无需真实数据即可冒烟（契约 §1/§4）。

设计：所有体素坐标系 = t=0 ego(LiDAR) 系（x 前、y 左）。含：
    - 3 个 held_out（trailer）运动目标：直行 / 变道 / 先遮挡后出现并减速停止；
    - 1 个 GO（类外）静态块；
    - 2 个已知类（car / pedestrian）；
    - 地面 stuff（driveable_surface）。
确定性：除细碎噪声外全为闭式计算，同 seed 同输出。
"""
from __future__ import annotations

import numpy as np

from .scene import SceneData
from .occ3d_loader import GO_IDX, STUFF_CLASSES, THING_CLASSES, FREE_IDX
from .loco import make_loco_labels, UNKNOWN
from .future_gt import build_future_unknown

DEFAULT_CFG = {
    "grid_size": (32, 32, 8),
    "voxel_size": 0.2,
    "origin": (-3.2, -3.2, -0.8),
    "T": 4,
    "T_fut": 4,
    "C": 6,
    "held_out": 9,  # trailer
}


def _box_mask(cx, cy, cz, size, xs, ys, zs) -> np.ndarray:
    sx, sy, sz = size
    m = (
        (xs[:, None, None] >= cx - sx / 2) & (xs[:, None, None] <= cx + sx / 2)
        & (ys[None, :, None] >= cy - sy / 2) & (ys[None, :, None] <= cy + sy / 2)
        & (zs[None, None, :] >= cz - sz / 2) & (zs[None, None, :] <= cz + sz / 2)
    )
    return m


def _agent_centers(t: int, cfg: dict):
    """t（帧号）∈ [0, T-1+T_fut]。返回 held/known/go 三类目标的 (class, center) 列表。"""
    out = []
    # held-out A：直行
    out.append((cfg["held_out"], (-1.2 + 0.35 * t, 0.0, 0.2), (1.6, 0.6, 0.8)))
    # held-out B：变道（y 渐变）
    out.append((cfg["held_out"], (-1.0 + 0.3 * t, -0.6 + 0.2 * t, 0.2), (1.6, 0.6, 0.8)))
    # held-out C：t>=2 才出现（先遮挡），且减速停止（t>=3 后速度≈0）
    if t >= 2:
        xc = 0.4 + 0.35 * t - max(0.0, 0.18 * (t - 2) ** 2)
        out.append((cfg["held_out"], (xc, 0.5, 0.2), (1.2, 0.5, 0.8)))
    # GO 块：静态类外物体
    out.append((GO_IDX, (1.2, -0.9, 0.3), (0.4, 0.4, 0.4)))
    # 已知类
    out.append((4, (1.5 + 0.15 * t, 0.6, 0.2), (1.2, 0.5, 0.5)))     # car
    out.append((7, (-1.9, 1.1, 0.2), (0.3, 0.3, 0.6)))               # pedestrian
    return out


def _frame_semantics(t: int, cfg: dict, xs, ys, zs) -> np.ndarray:
    X, Y, Z = cfg["grid_size"]
    sem = np.full((X, Y, Z), FREE_IDX, dtype=np.int64)
    # 地面 stuff：z 前两层
    zl = np.argwhere(zs <= cfg["origin"][2] + cfg["voxel_size"] * 1.5).ravel()
    if len(zl):
        sem[:, :, zl] = 11  # driveable_surface
    for cls, center, size in _agent_centers(t, cfg):
        m = _box_mask(*center, size, xs, ys, zs)
        sem[m] = cls
    return sem


def make_synthetic_scene(seed: int = 0, cfg: dict | None = None) -> SceneData:
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    rng = np.random.default_rng(seed)
    X, Y, Z = cfg["grid_size"]
    vs = cfg["voxel_size"]
    ox, oy, oz = cfg["origin"]
    xs = ox + (np.arange(X) + 0.5) * vs
    ys = oy + (np.arange(Y) + 0.5) * vs
    zs = oz + (np.arange(Z) + 0.5) * vs

    T, T_fut, C = cfg["T"], cfg["T_fut"], cfg["C"]
    all_sem = [_frame_semantics(t, cfg, xs, ys, zs) for t in range(T + T_fut)]
    sem_t0 = all_sem[0]

    # 未来未知 GT（t=0 系）：未来帧的 held_out+GO 体素
    future_world = []
    for t in range(T, T + T_fut):
        f = (all_sem[t] == cfg["held_out"]) | (all_sem[t] == GO_IDX)
        future_world.append(f)

    # 逐帧四态（用于 features 的逐帧 one-hot + 未知 ramp）
    features = np.zeros((T, C, X, Y, Z), dtype=np.float32)
    for t in range(T):
        four_t, unk_t = make_loco_labels(all_sem[t], cfg["held_out"])
        for c in range(4):
            features[t, c] = four_t == c
        features[t, 4] = np.where(unk_t, 0.2 * (t + 1) / T, 0.0)   # 未知体素的时序斜坡
        features[t, 5] = rng.uniform(0.0, 0.01, (X, Y, Z)).astype(np.float32)  # 细碎噪声

    four_t0, unk_t0 = make_loco_labels(sem_t0, cfg["held_out"])
    ego_v = 0.2
    ego_poses = np.zeros((T + T_fut, 7), dtype=np.float64)
    for i in range(T + T_fut):
        ego_poses[i] = (ego_v * i, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)  # 沿 +x 匀速（信息性占位）

    sc = SceneData(
        semantics=sem_t0,
        mask_camera=np.ones((X, Y, Z), dtype=bool),
        unknown_gt=unk_t0,
        future_unknown_gt=[f.copy() for f in future_world],
        features=features,
        ego_poses=ego_poses,
        meta={
            "scene_id": f"synth_seed{seed}",
            "ts": 0,
            "voxel_size": vs,
            "range_cfg": {
                "x": (ox, ox + X * vs), "y": (oy, oy + Y * vs), "z": (oz, oz + Z * vs),
            },
            "held_out_class": cfg["held_out"],
            "T": T,
            "T_fut": T_fut,
            "C": C,
            "future_unknown_world": future_world,
            "ego_vel": ego_v,
        },
    )
    return sc
