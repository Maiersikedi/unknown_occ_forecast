"""io 数据层包入口。"""
from .scene import SceneData
from .occ3d_loader import (OCC3D_CLASSES, GO_IDX, FREE_IDX, THING_CLASSES,
                           STUFF_CLASSES, LOCO_HELD_OUT_CANDIDATES, load_occ3d)
from .loco import make_loco_labels, FREE, BACKGROUND, KNOWN, UNKNOWN
from .future_gt import build_future_unknown
from .synthetic import make_synthetic_scene, DEFAULT_CFG
from .cc import label_components

__all__ = [
    "SceneData", "OCC3D_CLASSES", "GO_IDX", "FREE_IDX", "THING_CLASSES",
    "STUFF_CLASSES", "LOCO_HELD_OUT_CANDIDATES", "load_occ3d",
    "make_loco_labels", "FREE", "BACKGROUND", "KNOWN", "UNKNOWN",
    "build_future_unknown", "make_synthetic_scene", "DEFAULT_CFG",
    "label_components",
]
