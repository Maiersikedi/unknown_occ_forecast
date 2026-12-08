"""M1：LOCO+GO 数据集构建 CLI（synthetic dry-run / Occ3D-gts real 两模式）。

用法：
  python -m uof.cli.dataset --mode dry-run --out results/dataset_dryrun --n-scenes 4
  python -m uof.cli.dataset --mode real --gts-root <Occ3D gts/> --nusc-root <nuScenes v1.0目录> \\
      --held-out construction_vehicle --out results/dataset_loco_cv [--scene-filter scene-0270] \\
      [--max-frames 50] [--scene-index-start 0] [--scene-index-end 4]

real 模式输入（官方包布局）：
  <gts-root>/<scene_name>/<frame_token>/labels.npz   （labels.npz 含 semantics/mask_lidar/mask_camera）
  <nusc-root>/sample.json 等五个 nuScenes JSON（元数据：token 链/ego 位姿/box）
  - 未来未知 GT：未来 keyframe 的 held-out 类 box -> t=0 ego 系体素（io/future_gt 盒式管线）
  - 历史 S1 输入：prev keyframe 的 labels.npz -> io/pose 对齐到 t0 ego 系，存 history_semantics (T,X,Y,Z)
  - 缺未来帧（场景末尾）或缺历史帧（场景开头）：跳过 / 填充 free(17)，manifest 记录
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from uof.io.occ3d_loader import load_occ3d, OCC3D_CLASSES
from uof.io.synthetic import make_synthetic_scene
from uof.io.loco import make_loco_labels
from uof.io.pose import align_grid_to_frame
from uof.io.annotations import (
    build_future_unknown_annotations,
    frame_semantics,
    load_annotations,
    prev_token,
    scene_ego_pose,
)
from uof.io.future_gt import (
    _load_json,
    build_future_unknown_nuscenes,
    OCC3D_TO_NUSCENES_CATEGORY,
)

FREE_FILL = 17


def _grid_cfg(sh, voxel=0.4, origin=(-40.0, -40.0, -1.0)) -> dict:
    return {"grid_size": tuple(sh), "voxel_size": voxel, "origin": tuple(origin)}


def _range_stats(unknown_gt: np.ndarray, meta: dict) -> dict:
    voxel = float(meta.get("voxel_size", 0.2))
    ox, oy = meta.get("origin", (-3.2, -3.2))[:2]
    idx = np.argwhere(unknown_gt)
    if len(idx) == 0:
        return {"dist_bins": None, "counts": []}
    d = np.sqrt(((ox + (idx[:, 0] + 0.5) * voxel) ** 2) + ((oy + (idx[:, 1] + 0.5) * voxel) ** 2))
    edges = [0, 10, 20, 40, 1e9]
    counts = [int(((d >= edges[i]) & (d < edges[i + 1])).sum()) for i in range(len(edges) - 1)]
    return {"dist_bins": ["0-10", "10-20", "20-40", "40+"], "counts": counts}


def _process_scene(sc, held_out: int, hist: np.ndarray | None = None) -> dict:
    four, unk = make_loco_labels(sc.semantics, held_out)
    fut = [np.asarray(f, dtype=bool) for f in (sc.future_unknown_gt or [])]
    store = {
        "semantics": sc.semantics.astype(np.int16),
        "mask_camera": sc.mask_camera.astype(bool),
        "unknown_gt": unk,
        "four_state": four.astype(np.uint8),
        "future_unknown_gt": np.stack(fut, axis=0).astype(np.uint8) if fut else None,
        "ego_poses": sc.ego_poses,
    }
    if sc.features is not None:  # 合成/dry-run 有感知特征；real（Occ3D 读入）无
        store["features"] = np.asarray(sc.features, dtype=np.float32)
    if hist is not None:
        store["history_semantics"] = hist.astype(np.int16)
    stats = {
        "scene_id": sc.meta.get("scene_id", "?"),
        "grid": list(sc.semantics.shape),
        "n_unknown_t0": int(unk.sum()),
        "n_go": int((sc.semantics == 0).sum()),
        "n_held_out": int((sc.semantics == held_out).sum()),
        "unknown_frac": float(unk.mean()),
        "range_stats": _range_stats(unk, sc.meta),
        "n_future_frames": len(fut),
        "future_unknown_counts": [int(f.sum()) for f in fut],
        "history_frames": None if hist is None else int(hist.shape[0]),
    }
    return store, stats


def run_dry(out_dir: pathlib.Path, n_scenes: int, held_out: int, cfg: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = []
    for i in range(n_scenes):
        sc = make_synthetic_scene(seed=i, cfg=cfg)
        four, _ = make_loco_labels(sc.semantics, held_out)
        store, stats = _process_scene(sc, held_out)
        np.savez_compressed(out_dir / f"scene_{i:03d}.npz", **store)
        scenes.append(stats)
    _write_manifest(out_dir, scenes, {"mode": "dry-run", "held_out": OCC3D_CLASSES[held_out]})


def _history_aligned(nusc_root: pathlib.Path, gts_root: pathlib.Path, scene: str,
                     token: str, sh, t_hist: int, grid_cfg: dict) -> np.ndarray:
    """收集 prev keyframe 的 labels.npz 并对齐到 t0 ego 系；缺帧填 free(17)。

    返回 (t_hist,X,Y,Z)，chronological：索引 0=最远历史 ... 索引 t_hist-1=t0。
    """
    samples = _load_json(str(nusc_root), "sample.json")
    sample_data = _load_json(str(nusc_root), "sample_data.json")
    ego_poses = _load_json(str(nusc_root), "ego_pose.json")
    by_token = {s["token"]: s for s in samples}
    sd_by_token = {s["token"]: s for s in sample_data}
    ego_by_token = {e["token"]: e for e in ego_poses}

    chain = []  # 最近在前
    cur = token
    for _ in range(t_hist):
        cur = by_token.get(cur, {}).get("prev")
        if not cur:
            break
        chain.append(cur)

    hist = np.full((t_hist,) + tuple(sh), FREE_FILL, dtype=np.int64)
    # t0 槽位：自身语义（t0 ego 系，无需变换）
    try:
        t0_sd = sd_by_token[by_token[token]["data"]["LIDAR_TOP"]]
        t0_pose = (np.asarray(ego_by_token[t0_sd["ego_pose_token"]]["translation"]),
                   ego_by_token[t0_sd["ego_pose_token"]]["rotation"])
    except KeyError:
        hist[-1] = 0  # 无位姿信息时 t0 槽置 0（GO），避免误导
        return hist
    # t0 槽：当前帧自身语义（t0 ego 系，无需变换）
    plt0 = gts_root / scene / token / "labels.npz"
    if plt0.exists():
        hist[-1] = np.asarray(np.load(plt0)["semantics"], dtype=np.int64)

    for j, tok in enumerate(chain):  # j=0 最近(t-1) ... 
        plt = gts_root / scene / tok / "labels.npz"
        if not plt.exists():
            continue
        sem_src = np.asarray(np.load(plt)["semantics"], dtype=np.int64)
        try:
            sd_src = sd_by_token[by_token[tok]["data"]["LIDAR_TOP"]]
            pose_src = (np.asarray(ego_by_token[sd_src["ego_pose_token"]]["translation"]),
                        ego_by_token[sd_src["ego_pose_token"]]["rotation"])
        except KeyError:
            continue
        hist[t_hist - 1 - (j + 1)] = align_grid_to_frame(
            sem_src, pose_src, t0_pose, grid_cfg, fill=FREE_FILL).astype(np.int64)
    return hist


def _history_aligned_annotations(ann: dict, gts_root: pathlib.Path, scene: str,
                                 token: str, sh, t_hist: int, grid_cfg: dict,
                                 sem_cache: dict | None = None) -> np.ndarray:
    """annotations 版历史对齐：沿 prev 链取历史 labels.npz 对齐到 t0 ego 系；缺帧填 free(17)。

    sem_cache: 可选，scene 级语义预加载缓存 {token: 语义}；提供时历史帧语义走
        cache 不再 np.load；token 不在 cache（缺帧）与无 cache 的跳过行为一致。
    """
    chain = []
    cur = token
    for _ in range(t_hist):
        cur = prev_token(ann, scene, cur)
        if not cur:
            break
        chain.append(cur)
    hist = np.full((t_hist,) + tuple(sh), FREE_FILL, dtype=np.int64)
    try:
        t0_pose = scene_ego_pose(ann, scene, token)
    except KeyError:
        hist[-1] = 0  # 无位姿信息时 t0 槽置 0（GO），避免误导
        return hist
    sem0 = frame_semantics(gts_root, scene, token, sem_cache)
    if sem0 is not None:
        hist[-1] = sem0
    for j, tok in enumerate(chain):  # j=0 最近(t-1) ...
        sem_src = frame_semantics(gts_root, scene, tok, sem_cache)
        if sem_src is None:
            continue
        try:
            pose_src = scene_ego_pose(ann, scene, tok)
        except KeyError:
            continue
        hist[t_hist - 1 - (j + 1)] = align_grid_to_frame(
            sem_src, pose_src, t0_pose, grid_cfg, fill=FREE_FILL).astype(np.int64)
    return hist


def _preload_scene_semantics(scene_dir: pathlib.Path) -> dict:
    """scene 级语义预加载（IO 优化）：一次性读入该 scene 全部帧 labels.npz 的 semantics。

    Returns:
        {token: int16 (X,Y,Z)}；缺 labels.npz 的帧不入 cache（与 build_future /
        _history_aligned_annotations 的缺帧处理一致）。逐 scene 用完即弃
        （run_real 内 per-scene 作用域自然释放）。
    """
    cache = {}
    for fr in scene_dir.iterdir():
        if not fr.is_dir():
            continue
        npz = fr / "labels.npz"
        if npz.exists():
            cache[fr.name] = np.asarray(np.load(npz)["semantics"], dtype=np.int16)
    return cache


def _slice_scene_dirs(scene_dirs: list, start: int, end: int | None) -> list:
    """按 [start, end)（start 闭、end 开）对已排序 scene 目录列表切片，越界自动截断。

    Raises:
        ValueError: start 为负、end 为负、start 超出列表长度（零产出）、
            end <= start（空区间）。
    """
    n = len(scene_dirs)
    if start < 0:
        raise ValueError(f"--scene-index-start 不能为负：{start}")
    if end is not None and end < 0:
        raise ValueError(f"--scene-index-end 不能为负：{end}")
    if start >= n:
        raise ValueError(
            f"--scene-index-start={start} 超出 scene 列表长度 {n}（零产出）"
            "；如要取到尾部请省略 --scene-index-end（None=全部）")
    if end is not None and end <= start:
        raise ValueError(
            f"切片区间无效：--scene-index-start={start} >= --scene-index-end={end}"
            "（空区间，零产出）")
    return scene_dirs[start:end]


def run_real(gts_root: pathlib.Path, nusc_root: pathlib.Path | None, held_out: int,
             out_dir: pathlib.Path, split: str, scene_filter: str | None,
             max_frames: int | None, t_hist: int, t_fut: int,
             annotations: str | None = None,
             scene_index_start: int = 0, scene_index_end: int | None = None) -> None:
    """real 模式构建（M1）。

    annotations（Occ3D 官方 annotations.json）给定时：future/history/切分走
    annotations（ego_pose + next/prev 链 + 未来帧自身 gts 语义；val_split 写
    scene 名前缀）；缺省走原 nuScenes-box 路径（行为不变）。

    scene 切片（供多进程并行全量构建；各进程写各自的 out_dir，母进程不合并）：
      有 --annotations 时，待处理 scene 列表 = scene_infos keys ∩ gts_root 下
      实际存在的 scene 目录，按名字排序后取 [scene_index_start, scene_index_end)
      （start 闭、end 开，越界自动截断）。start>=列表长度（零产出）、end<=start
      （空区间）、负索引均报 ValueError；无 --annotations 时传入非默认 slice
      参数报 ValueError（保持原 gts_root scene_dirs 顺序处理）。

    IO 优化（annotations 分支）：逐 scene 预加载该 scene 全部帧 semantics 到内存
    （sem_cache，scene ~40 帧 × 1.3MB ≈ 50MB），build_future_unknown_annotations /
    _history_aligned_annotations 带 cache 直取、不再重复 np.load labels.npz；t0 帧
    本体仍经 load_occ3d 读取一次。scene 处理完 cache 在作用域内自然释放。
    """
    if not gts_root.is_dir():
        raise FileNotFoundError(f"Occ3D gts 目录不存在：{gts_root}（应为 <root>/<scene>/<frame>/labels.npz）")
    ann = None
    if annotations:
        ann = load_annotations(annotations)
    elif not nusc_root.is_dir():
        raise FileNotFoundError(f"nuScenes 目录不存在：{nusc_root}（现有 /mnt/disk3/hezhh/datasets/nuscenes 可复用）")
    held_name = OCC3D_CLASSES[held_out]
    cats = set(OCC3D_TO_NUSCENES_CATEGORY.get(held_name, ()))
    if not cats:
        raise ValueError(f"类 {held_name} 无 nuScenes category 映射（可选：{list(OCC3D_TO_NUSCENES_CATEGORY)}）")
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(p for p in gts_root.iterdir() if p.is_dir())
    if ann is not None:
        scene_dirs = [p for p in scene_dirs if p.name in ann.get("scene_infos", {})]
        # 切片：scene 列表 = scene_infos keys ∩ gts 实际目录（已排序），取 [start, end)
        if scene_dirs:
            scene_dirs = _slice_scene_dirs(scene_dirs, scene_index_start, scene_index_end)
    elif scene_index_start != 0 or scene_index_end is not None:
        raise ValueError(
            "--scene-index-start/--scene-index-end 仅支持 --annotations 模式"
            "（无 annotations 时保持原 gts_root scene_dirs 顺序处理）")
    if scene_filter:
        scene_dirs = [p for p in scene_dirs if scene_filter in p.name]
    if not scene_dirs:
        raise FileNotFoundError(f"{gts_root} 下没有 scene 目录（scene_filter={scene_filter}）")

    grid_cfg = {"grid_size": (200, 200, 16), "voxel_size": 0.4, "origin": (-40.0, -40.0, -1.0)}
    scenes, n = [], 0
    for sd in scene_dirs:
        frames = sorted(p for p in sd.iterdir() if p.is_dir())
        # IO 优化：scene 级语义预加载（避免每帧重复解压 labels.npz）；逐 scene 用完即弃
        sem_cache = _preload_scene_semantics(sd) if ann is not None else None
        for fr in frames:
            token = fr.name
            npz_path = fr / "labels.npz"
            if not npz_path.exists():
                continue
            sc = load_occ3d(str(npz_path), grid_cfg)
            sc.meta["scene_id"] = f"{sd.name}/{token}"
            if ann is not None:
                try:
                    t0_pose = scene_ego_pose(ann, sd.name, token)
                except KeyError:
                    continue  # annotations 无该帧 ego_pose
                fut = build_future_unknown_annotations(
                    ann, gts_root, sd.name, token, held_out, grid_cfg,
                    n_fut=t_fut, t0_pose=t0_pose, sem_cache=sem_cache)
                if not fut or any(f is None for f in fut):
                    continue  # 未来缺帧（链断 / 缺 labels）-> 跳过
                hist = _history_aligned_annotations(
                    ann, gts_root, sd.name, token, sc.semantics.shape, t_hist, grid_cfg,
                    sem_cache=sem_cache)
            else:
                try:
                    fut = build_future_unknown_nuscenes(
                        str(nusc_root), token, cats, grid_cfg, n_fut=t_fut,
                        static_go_voxels=(sc.semantics == 0))
                except (KeyError, FileNotFoundError):
                    continue
                if len(fut) == 0:
                    continue  # 场景末尾无未来
                hist = _history_aligned(nusc_root, gts_root, sd.name, token,
                                        sc.semantics.shape, t_hist, grid_cfg)
            sc.future_unknown_gt = fut
            sc.meta["T_fut"] = t_fut
            store, stats = _process_scene(sc, held_out, hist=hist)
            # real 模式 ego_poses/features 为 None：不落盘（savez 不能存 None）
            np.savez_compressed(
                out_dir / f"{sd.name}__{token}.npz",
                **{k: v for k, v in store.items() if v is not None})
            scenes.append(stats)
            n += 1
            if n % 50 == 0:
                print(f"[real] 已处理 {n} 帧")
            if max_frames and n >= max_frames:
                break
        if max_frames and n >= max_frames:
            break
    if n == 0:
        raise RuntimeError("real 模式零产出：检查 gts 树/(annotations|nuScenes) token 匹配（Occ3D 帧 token = sample token）")
    if ann is not None:
        # val_split：annotations 的 scene 名 ∩ 实际产出 scene；load_dataset_dir 前缀匹配
        val_scenes = set(ann.get("val_split", []) or [])
        val_ids = sorted({s["scene_id"].split("/", 1)[0] for s in scenes} & val_scenes)
        (out_dir / "val_split.json").write_text(json.dumps(val_ids), encoding="utf-8")
    _write_manifest(out_dir, scenes, {"mode": "real", "split": split, "held_out": held_name,
                                      "n_frames": n, "t_hist": t_hist, "grid_cfg": grid_cfg})


def _write_manifest(out_dir: pathlib.Path, scenes: list, meta: dict) -> None:
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "meta": meta,
        "n_scenes": len(scenes),
        "scenes": scenes,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    _write_card(out_dir, manifest)


def _write_card(out_dir: pathlib.Path, manifest: dict) -> None:
    import collections
    lines = [
        "# Dataset Card — LOCO+GO 未知占据数据集（v0 自动生成）",
        "",
        f"- 模式：{manifest['meta'].get('mode')}",
        f"- 留出类：{manifest['meta'].get('held_out')}",
        f"- keyframe 数：{manifest['meta'].get('n_frames', manifest['n_scenes'])}",
        "",
        "## 逐 scene 统计",
        "",
        "| scene | grid | unknown@t0 | GO | held_out | unknown_frac | future 帧数 | future 未知量 | 历史帧 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    dist_agg = collections.Counter()
    for s in manifest["scenes"]:
        lines.append(
            f"| {s['scene_id']} | {s['grid']} | {s['n_unknown_t0']} | {s['n_go']} | "
            f"{s['n_held_out']} | {s['unknown_frac']:.4f} | {s['n_future_frames']} | "
            f"{s['future_unknown_counts']} | {s['history_frames']} |")
        rs = s.get("range_stats") or {}
        bins, cnts = rs.get("dist_bins") or [], rs.get("counts") or []
        for b, c in zip(bins, cnts):
            dist_agg[b] += c
    lines += ["", "## 未知体素按 xy 距离分箱（全体）", "", "| bin | 体素数 |", "|---|---|"]
    for b in ["0-10", "10-20", "20-40", "40+"]:
        lines.append(f"| {b} | {dist_agg.get(b, 0)} |")
    lines += ["", "## 说明", "",
              "- LOCO 四态口径：0=free 1=background 2=known_thing 3=unknown_thing（held_out ∪ GO）。",
              "- 未来 GT：t=0 ego 系（盒式管线 v1：8 角点旋转 + 轴对齐膨胀 + GO 静态近似）。",
              "- 历史 S1 输入：prev keyframe 语义经 ego 位姿对齐到 t0 系（io/pose），缺帧填 free(17)。",
              "- 评测可见性统一用 mask_camera。"]
    (out_dir / "dataset_card.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="LOCO+GO 数据集构建")
    p.add_argument("--mode", choices=["dry-run", "real"], default="dry-run")
    p.add_argument("--out", default="results/dataset_dryrun")
    p.add_argument("--n-scenes", type=int, default=4)
    p.add_argument("--held-out", choices=("bicycle", "construction_vehicle", "motorcycle", "trailer"),
                   default="construction_vehicle")
    p.add_argument("--gts-root", default=None, help="Occ3D gts 根（内含 <scene>/<frame>/labels.npz）")
    p.add_argument("--nusc-root", default=None, help="nuScenes v1.0 目录（含 sample.json 等）")
    p.add_argument("--split", default="val")
    p.add_argument("--scene-filter", default=None, help="scene 子串过滤（如 scene-0270）")
    p.add_argument("--max-frames", type=int, default=None, help="real 模式处理帧数上限（首验用）")
    p.add_argument("--scene-index-start", type=int, default=0,
                   help="real+--annotations 模式 scene 切片起点（闭）；scene 列表 = scene_infos keys ∩ gts 实际目录、按名排序")
    p.add_argument("--scene-index-end", type=int, default=None,
                   help="real+--annotations 模式 scene 切片终点（开，None=全部）；越界自动截断；无 --annotations 时不可用")
    p.add_argument("--annotations", default=None,
                   help="Occ3D annotations.json（给定时 future/history/val_split 走 annotations；缺省走 nuScenes）")
    args = p.parse_args()
    held = OCC3D_CLASSES.index(args.held_out)
    out_dir = pathlib.Path(args.out)
    cfg = {"grid_size": (32, 32, 8), "voxel_size": 0.2, "origin": (-3.2, -3.2, -0.8),
           "T": 4, "T_fut": 4, "C": 6, "held_out": held}
    if args.mode == "dry-run":
        run_dry(out_dir, args.n_scenes, held, cfg)
    else:
        if not args.gts_root:
            p.error("--mode real 需要 --gts-root")
        if not args.nusc_root and not args.annotations:
            p.error("--mode real 需要 --nusc-root（或 --annotations）")
        run_real(pathlib.Path(args.gts_root),
                 pathlib.Path(args.nusc_root) if args.nusc_root else None,
                 held, out_dir, args.split, args.scene_filter, args.max_frames,
                 t_hist=int(cfg["T"]), t_fut=int(cfg["T_fut"]),
                 annotations=args.annotations,
                 scene_index_start=args.scene_index_start,
                 scene_index_end=args.scene_index_end)
    print(f"[dataset] 完成 -> {out_dir}（manifest.json + dataset_card.md）")


if __name__ == "__main__":
    main()