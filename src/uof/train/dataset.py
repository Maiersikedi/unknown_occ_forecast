"""uof.train.dataset —— M1 数据集目录加载与训练/验证切分（S1 真数据框架）。

约定（M1 产物：`cli.dataset` 输出目录内每 scene 一个 <id>.npz）：
  semantics (X,Y,Z) int16、mask_camera bool、unknown_gt bool、
  four_state (X,Y,Z) uint8、future_unknown_gt (T_fut,X,Y,Z) uint8、
  features (T,C,X,Y,Z) float32（合成/dry-run 有；真实数据无）、
  history_semantics (T,X,Y,Z) int16（真实数据 S1 输入，加载时 one-hot）、
  ego_poses (N,7)。
val 切分：目录下 `val_split.json`（scene id 列表，或纯 scene 名前缀，如 "scene-0003"）
前缀匹配该 scene 全部帧）或 `val_split.txt`（每行一 id）；
也可显式传 --val-split 路径。

S1 特征（GT-history-as-input）：sc.features 存在则直接用；否则由
`history_semantics` one-hot 成 (T,n_classes,X,Y,Z)——注意这是"oracle 特征"，
其成绩为上界性质（docs/MODEL_DESIGN_M3M4.md §2/§7 已声明）。
"""
from __future__ import annotations

import json
import pathlib
from typing import List, Optional, Tuple

import numpy as np

from uof.io.scene import SceneData


def _load_val_ids(dataset_dir: pathlib.Path, val_split: Optional[str]) -> set:
    p = None
    if val_split:
        p = pathlib.Path(val_split)
    else:
        for cand in (dataset_dir / "val_split.json", dataset_dir / "val_split.txt"):
            if cand.exists():
                p = cand
                break
    if p is None or not p.exists():
        return set()
    if p.suffix == ".json":
        ids = json.loads(p.read_text(encoding="utf-8"))
        return set(ids) if isinstance(ids, list) else set()
    ids = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return set(ids)


def _scene_id_from_name(fname: str) -> str:
    """npz 文件名 -> scene_id：real 产物 '<scene>__<token>.npz' -> '<scene>/<token>'；
    dry-run 'scene_000.npz'（无 '__'）-> 'scene_000'。"""
    stem = pathlib.Path(fname).stem
    if "__" in stem:
        scene, token = stem.split("__", 1)
        return f"{scene}/{token}"
    return stem


def _is_val_frame(scene_id: str, val_entries) -> bool:
    """val 列表项支持完整 id（'scene-0003/tok'）或纯 scene 名前缀（'scene-0003'）。"""
    for e in val_entries:
        if not e:
            continue
        if scene_id == e or scene_id.startswith(e + "/") or scene_id.startswith(e + "__"):
            return True
    return False


def _manifest_held_out(d: pathlib.Path):
    """从 manifest.json 读 held-out 类名（meta.held_out 或顶层 held_out）。"""
    import json as _json
    mp = d / "manifest.json"
    if not mp.exists():
        return None
    try:
        m = _json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None
    h = m.get("held_out") or (m.get("meta", {}) or {}).get("held_out")
    return h if isinstance(h, str) and h else None


def load_dataset_dir(
    dataset_dir: str,
    val_split: Optional[str] = None,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
) -> Tuple[List[SceneData], List[SceneData]]:
    """扫描 M1 产物目录，返回 (train_scenes, val_scenes)。

    Raises:
        FileNotFoundError: 目录不存在或无 npz。
    """
    d = pathlib.Path(dataset_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"数据集目录不存在：{d}")
    files = sorted(d.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"{d} 下没有 *.npz（先跑 cli.dataset 构建）")
    scenes: List[SceneData] = []
    for f in files:
        z = np.load(f)
        fut = None
        if "future_unknown_gt" in z:
            fut = [np.asarray(z["future_unknown_gt"][k], dtype=bool)
                   for k in range(int(len(z["future_unknown_gt"])))]
        sc = SceneData(
            semantics=np.asarray(z["semantics"], dtype=np.int64),
            mask_camera=np.asarray(z["mask_camera"], dtype=bool),
            unknown_gt=np.asarray(z["unknown_gt"], dtype=bool),
            future_unknown_gt=fut,
            features=np.asarray(z["features"], dtype=np.float32) if "features" in z else None,
            ego_poses=np.asarray(z["ego_poses"], dtype=np.float64) if "ego_poses" in z else None,
        )
        sc.meta["scene_id"] = _scene_id_from_name(f.name)
        if "history_semantics" in z:
            sc.meta["history_semantics"] = np.asarray(z["history_semantics"])
        scenes.append(sc)

    # BUGFIX: 把数据集的 held-out 类写进每个 scene 的 meta（perceive 需要用它
    # 重算 four_state / unknown_gt；此前 load_dataset_dir 从不设置 → model.perceive
    # 的 sc.meta.get("held_out_class", 9) 永远拿到默认 9=trailer）。
    _ho = _manifest_held_out(d)
    if _ho is not None:
        from uof.io.occ3d_loader import OCC3D_CLASSES
        _hidx = OCC3D_CLASSES.index(_ho)
        for _s in scenes:
            _s.meta["held_out_class"] = _hidx
    val_ids = _load_val_ids(d, val_split)
    train = [s for s in scenes if not _is_val_frame(s.meta["scene_id"], val_ids)]
    val = [s for s in scenes if _is_val_frame(s.meta["scene_id"], val_ids)]
    if max_train is not None:
        train = train[: max_train]
    if max_val is not None:
        val = val[: max_val]
    return train, val


def make_history_features(sc: SceneData, t_hist: int, n_classes: int = 18) -> np.ndarray:
    """S1 输入特征：(T,C,X,Y,Z) float32。

    - sc.features 已存在（合成/dry-run）：原样返回。
    - 否则由 meta['history_semantics'] (T,X,Y,Z) one-hot 构造（vectorized）。
    """
    if sc.features is not None:
        return np.asarray(sc.features, dtype=np.float32)
    hist = np.asarray(sc.meta.get("history_semantics"), dtype=np.int64)
    if hist.ndim != 4:
        raise ValueError(
            f"需要 history_semantics (T,X,Y,Z)，got 形状 {hist.shape}；"
            "真实数据请用 cli.dataset --mode real（含历史帧对齐）"
        )
    if hist.shape[0] > int(t_hist):
        # G1 判死实验：T=1 等短历史从已对齐的 4 帧历史取最后 t_hist 帧
        hist = hist[-int(t_hist):]
    elif hist.shape[0] != int(t_hist):
        raise ValueError(
            f"需要 history_semantics (T={t_hist},X,Y,Z)，got 形状 {hist.shape}"
        )
    # one-hot：(X,Y,Z) 类码 -> (T, n_classes, X, Y, Z)，一次广播
    eye = np.eye(n_classes, dtype=np.float32)
    return np.stack([eye[hist[t]].transpose(3, 0, 1, 2) for t in range(hist.shape[0])], axis=0)

class FeatureCache:
    """S1 输入特征按需构建 + LRU 上限缓存（真实全量数据内存保护）。

    features 为 (T,C,X,Y,Z) float32 one-hot，200³×18×4 下约 184MB/场景；
    全量真实数据集（数千场景）一次性预建会 OOM（实测 6419 场景 ≈ 1.2TB）。
    本缓存按场景懒构建：首个 batch 用到才 make_history_features，超过
    max_scenes 上限时逐出最久未用场景并置 sc.features=None 释放内存。
    训练每 epoch 遍历全部场景：LRU 保留近期场景则跨 epoch 复用，命中时零构建。
    """

    def __init__(self, t_hist: int, n_classes: int, max_scenes: int = 64):
        self.t_hist = int(t_hist)
        self.n_classes = int(n_classes)
        self.max_scenes = max(1, int(max_scenes))
        self._order: list = []     # 访问顺序（尾部最新）
        self._holder: dict = {}    # id(sc) -> sc（持有引用，防对象被 GC 导致 key 复用）

    def ensure(self, sc) -> np.ndarray:
        """确保 sc.features 存在并返回；超限按 LRU 逐出最旧场景。"""
        if getattr(sc, "features", None) is not None:
            self._touch(sc)
            return np.asarray(sc.features, dtype=np.float32)
        feats = make_history_features(sc, self.t_hist, self.n_classes)
        sc.features = feats
        key = id(sc)
        if key not in self._holder:
            self._holder[key] = sc
        self._order.append(key)
        while len(self._holder) > self.max_scenes:
            old = self._order.pop(0)
            victim = self._holder.pop(old, None)
            if victim is not None:
                victim.features = None
        return feats

    def _touch(self, sc) -> None:
        key = id(sc)
        if key not in self._holder:
            return
        if self._order and self._order[-1] == key:
            return
        try:
            self._order.remove(key)
        except ValueError:
            return
        self._order.append(key)
