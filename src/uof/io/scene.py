"""SceneData —— UOF 全链路统一数据交换格式（契约 §1，唯一真源）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class SceneData:
    """一帧（含历史）场景的全部监督与输入。

    字段（契约 §1）：
        semantics:       int (X,Y,Z) Occ3D 类索引 0..17
        mask_camera:     bool (X,Y,Z) 评测可见性掩膜
        unknown_gt:      bool (X,Y,Z) 未知占据 GT = held_out 类 ∪ GO(0)
        future_unknown_gt: list[bool (X,Y,Z)] 长 T_fut，未来时刻未知占据 GT（t=0 ego 系）
        features:        float (T,C,X,Y,Z) | None 感知特征
        ego_poses:       float (T+T_fut,7) | None (x,y,z,qw,qx,qy,qz)，t=0 为原点
        meta:            dict scene_id/ts/voxel_size/range_cfg/held_out_class/T/T_fut/C
    """

    semantics: np.ndarray
    mask_camera: np.ndarray
    unknown_gt: np.ndarray
    future_unknown_gt: Optional[list] = None
    features: Optional[np.ndarray] = None
    ego_poses: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        sh = tuple(self.semantics.shape)
        if len(sh) != 3:
            raise ValueError(f"semantics 应为 3 维 (X,Y,Z)，got {sh}")
        for name, arr in (("mask_camera", self.mask_camera), ("unknown_gt", self.unknown_gt)):
            if tuple(np.shape(arr)) != sh:
                raise ValueError(f"{name} 形状 {np.shape(arr)} != semantics {sh}")
        if self.future_unknown_gt is not None:
            for i, f in enumerate(self.future_unknown_gt):
                if tuple(np.shape(f)) != sh:
                    raise ValueError(f"future_unknown_gt[{i}] 形状 {np.shape(f)} != {sh}")
        if self.features is not None:
            if self.features.ndim != 5 or tuple(self.features.shape[2:]) != sh:
                raise ValueError(f"features 应为 (T,C,X,Y,Z) 且尾三维={sh}，got {self.features.shape}")
        if self.ego_poses is not None:
            if self.ego_poses.ndim != 2 or self.ego_poses.shape[1] != 7:
                raise ValueError(f"ego_poses 应为 (N,7)，got {self.ego_poses.shape}")

    @property
    def grid_size(self) -> tuple:
        return tuple(self.semantics.shape)

    def astype_safe(self):
        """确保 dtype 规范（numpy 2.x）：int64 / bool / float32。"""
        self.semantics = np.asarray(self.semantics, dtype=np.int64)
        self.mask_camera = np.asarray(self.mask_camera, dtype=bool)
        self.unknown_gt = np.asarray(self.unknown_gt, dtype=bool)
        if self.future_unknown_gt is not None:
            self.future_unknown_gt = [np.asarray(f, dtype=bool) for f in self.future_unknown_gt]
        if self.features is not None:
            self.features = np.asarray(self.features, dtype=np.float32)
        if self.ego_poses is not None:
            self.ego_poses = np.asarray(self.ego_poses, dtype=np.float64)
        return self
