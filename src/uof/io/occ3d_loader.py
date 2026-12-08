"""Occ3D-nuScenes 标签加载（契约 §1/§2）。"""
from __future__ import annotations

import numpy as np

from .scene import SceneData

# 契约 §2：18 类索引表（索引即类号）
OCC3D_CLASSES: tuple = (
    "others",              # 0  General Objects（类外物体，并入未知）
    "barrier",             # 1
    "bicycle",             # 2
    "bus",                 # 3
    "car",                 # 4
    "construction_vehicle",# 5
    "motorcycle",          # 6
    "pedestrian",          # 7
    "traffic_cone",        # 8
    "trailer",             # 9
    "truck",               # 10
    "driveable_surface",   # 11
    "other_flat",          # 12
    "sidewalk",            # 13
    "terrain",             # 14
    "manmade",             # 15
    "vegetation",          # 16
    "free",                # 17
)

GO_IDX = 0
FREE_IDX = 17
THING_CLASSES = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
STUFF_CLASSES = frozenset({11, 12, 13, 14, 15, 16})
LOCO_HELD_OUT_CANDIDATES = (2, 5, 6, 9)  # bicycle / construction_vehicle / motorcycle / trailer


def load_occ3d(path: str, grid_cfg: dict | None = None) -> SceneData:
    """加载 Occ3D-nuScenes labels.npz。

    Args:
        path: labels.npz，含键 semantics / mask_lidar / mask_camera。
        grid_cfg: 可选，含 voxel_size/origin 等（写入 meta）。

    Returns:
        SceneData：semantics/mask_camera 就绪；unknown_gt 初始为 GO 体素
        （LOCO 留出类由 io.loco.make_loco_labels 计算）；
        features/ego_poses/future_unknown_gt 为 None（真实数据后续管道填充）。
    """
    try:
        data = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        raise FileNotFoundError(f"Occ3D labels.npz 不存在：{path}（需 nuScenes 学术许可与 Occ3D gts）")
    for key in ("semantics", "mask_camera"):
        if key not in data:
            raise KeyError(f"labels.npz 缺少键 {key}，实际键：{list(data.keys())}")
    semantics = np.asarray(data["semantics"], dtype=np.int64)
    mask = np.asarray(data["mask_camera"], dtype=bool)
    grid_cfg = grid_cfg or {"voxel_size": 0.4, "origin": (-40.0, -40.0, -1.0)}
    sc = SceneData(
        semantics=semantics,
        mask_camera=mask,
        unknown_gt=(semantics == GO_IDX),  # 占位：GO；LOCO 由 make_loco_labels 重算
        meta={
            "scene_id": str(path).split("/")[-1],
            "ts": 0,
            "voxel_size": grid_cfg.get("voxel_size", 0.4),
            "range_cfg": grid_cfg.get("range_cfg", {}),
            "held_out_class": grid_cfg.get("held_out_class", 9),
            "T": 1,
            "T_fut": 0,
            "C": 0,
        },
    )
    return sc
