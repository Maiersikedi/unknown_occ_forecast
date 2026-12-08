# -*- coding: utf-8 -*-
"""annotations.json 驱动的 M1 real 升级（Occ3D 官方 annotations）。

结构（已对官方 150MB 文件核实）：
    {
      "train_split": [scene 名 x 700],
      "val_split":   [scene 名 x 150],
      "scene_infos": {scene: {frame_token: {
          "ego_pose": {"translation": [x,y,z], "rotation": [w,x,y,z]},
          "next": token 或 "EOF"（链尾）, "prev": token 或 "EOF"（链头）,
          "gt_path": "gts/<scene>/<frame>/labels.npz",
          "timestamp": ... , "camera_sensor": {...}}}}}
    }

用途：
  - 未来未知 GT：沿 next 链取未来帧自己的 labels.npz 语义，
    unknown = (sem == held_out) | (sem == 0)，经 ego_pose 对齐到 t0 ego 系
    （io.pose.align_grid_to_frame, fill=0）——取代 nuScenes-box 体素化：
    少一层近似、GO 不再静态复制，与 history 对齐机制对称。
  - history（cli.dataset._history_aligned_annotations）：沿 prev 链 + ego_pose。
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from .pose import align_grid_to_frame

# next/prev 链尾哨兵：官方 annotations 首帧 prev="EOF"、末帧 next="EOF"；
# "" / None 兼容旧假数据。
_SENTINELS = ("", "EOF", None)


def load_annotations(path) -> dict:
    """读取 annotations.json。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def frame_semantics(gts_root, scene: str, token: str, sem_cache: dict | None = None):
    """帧 labels.npz 语义；sem_cache 提供时直接取（IO 优化，避免逐帧解压小 npz）。

    Args:
        gts_root: Occ3D gts 根（内含 <scene>/<frame>/labels.npz）。
        scene / token: 帧定位。
        sem_cache: 可选，scene 级预加载缓存 {token: 语义数组}；提供时不再读盘。

    Returns:
        np.ndarray 语义，或 None（labels 缺失；调用方按缺帧处理）。
    """
    if sem_cache is not None:
        return sem_cache.get(token)
    p = pathlib.Path(gts_root) / scene / token / "labels.npz"
    if not p.exists():
        return None
    return np.asarray(np.load(p)["semantics"], dtype=np.int64)


def scene_ego_pose(ann: dict, scene: str, token: str) -> tuple:
    """annotations ego_pose -> (translation(3), rotation(4))；rotation=[w,x,y,z]。"""
    ep = ann["scene_infos"][scene][token]["ego_pose"]
    return (
        np.asarray(ep["translation"], dtype=np.float64),
        [float(v) for v in ep["rotation"]],
    )


def _chain_token(ann: dict, scene: str, token: str, field: str) -> str:
    info = ann["scene_infos"].get(scene, {}).get(token)
    if info is None:
        return ""
    v = info.get(field)
    if v in _SENTINELS:
        return ""
    return str(v)


def prev_token(ann: dict, scene: str, token: str) -> str:
    """token 在场景内的 prev 帧 token；链头返回 ""。"""
    return _chain_token(ann, scene, token, "prev")


def next_token(ann: dict, scene: str, token: str) -> str:
    """token 在场景内的 next 帧 token；链尾返回 ""。"""
    return _chain_token(ann, scene, token, "next")


def build_future_unknown_annotations(
    ann: dict,
    gts_root,
    scene: str,
    token: str,
    held_out_class: int,
    grid_cfg: dict,
    n_fut: int = 4,
    t0_pose=None,
    sem_cache: dict | None = None,
) -> list:
    """沿 annotations next 链，把未来帧 gts 语义的未知体素对齐到 t0 ego 系。

    Args:
        ann: annotations.json 顶层 dict。
        gts_root: Occ3D gts 根（内含 <scene>/<frame>/labels.npz）。
        scene / token: 当前 keyframe。
        held_out_class: Occ3D 类号（OCC3D_CLASSES 索引）。
        grid_cfg: {"grid_size","voxel_size","origin"}（与 io.pose 同口径）。
        n_fut: 未来 keyframe 数。
        t0_pose: 可选，t0 ego 位姿 (translation, rotation)；缺省从 ann 取。
        sem_cache: 可选，scene 级语义预加载缓存 {token: 语义数组}；提供时未来帧
            语义走 cache 不再 np.load；token 不在 cache（gts 树缺帧）与无 cache 的
            np.load 失败一致（该 slot None）。

    Returns:
        list[bool (X,Y,Z) | None]，长度 n_fut。某 slot 缺帧（链断 / labels.npz
        缺失 / ego_pose 缺失）为 None——调用方应跳过该 keyframe。
    """
    gts = pathlib.Path(gts_root)
    if t0_pose is None:
        t0_pose = scene_ego_pose(ann, scene, token)

    fut_tokens: list = []
    cur = token
    for _ in range(n_fut):
        nxt = next_token(ann, scene, cur)
        if not nxt:
            break
        fut_tokens.append(nxt)
        cur = nxt

    out: list = []
    for ft in fut_tokens:
        try:
            pose_f = scene_ego_pose(ann, scene, ft)
            sem = frame_semantics(gts, scene, ft, sem_cache)
            if sem is None:
                raise FileNotFoundError(ft)  # cache 缺帧/文件缺失：与无 cache 加载失败一致
        except (KeyError, FileNotFoundError, OSError):
            out.append(None)
            continue
        unk = ((sem == held_out_class) | (sem == 0)).astype(np.int64)
        aligned = align_grid_to_frame(unk, pose_f, t0_pose, grid_cfg, fill=0)
        out.append(aligned.astype(bool))
    while len(out) < n_fut:  # 链断补 None
        out.append(None)
    return out