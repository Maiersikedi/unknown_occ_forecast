# -*- coding: utf-8 -*-
"""UOF 危险窗口挖掘：未知占据 vs 自车未来轨迹（occupancy-based clearance/侵入）。

危险定义（空间层，与 ThreatFlow 的轨迹层区分）：
  - clearance_k = 自车未来路径（t0 系）到 future_unknown_gt[k] 体素的最小 xy 距离（米）
  - intrusion_k = 路径安全边距（默认 1.5m）内的未知体素数
  - 危险窗口 = 任一 horizon clearance < 阈值（默认 2.0m）或 intrusion > 0

自车未来轨迹：从 annotations.json 的 ego_pose（世界系）转到 t0 ego 系：
  p_k^t0 = R_t0^T (p_k^world − p_t0^world)，取 (x, y)

输出：danger_windows.json（逐帧指标 + is_danger）+ 控制台分布统计。

用法：
  python3 scripts/mine_danger.py --annotations /home/hezhh/datasets/annotations.json \
      --dataset-dir /mnt/disk2/hezhh/dataset_s1_val --out results/danger_val.json --limit 50
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def quat_to_R(q):
    """四元数 [w,x,y,z] -> 3x3 旋转矩阵。"""
    w, x, y, z = [float(v) for v in q]
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def ego_future_xy(ann, scene, token, n_fut=4):
    """自车未来 n_fut 帧在 t0 ego 系下的 (x,y) 列表（沿 next 链）。"""
    frames = ann["scene_infos"][scene]
    cur = frames[token]
    p0 = np.asarray(cur["ego_pose"]["translation"], dtype=np.float64)
    R0 = quat_to_R(cur["ego_pose"]["rotation"])
    pts = [(0.0, 0.0)]
    tok = cur.get("next", "EOF")
    for _ in range(n_fut):
        if tok == "EOF" or tok not in frames:
            break
        fr = frames[tok]
        p = np.asarray(fr["ego_pose"]["translation"], dtype=np.float64)
        rel = R0.T @ (p - p0)
        pts.append((float(rel[0]), float(rel[1])))
        tok = fr.get("next", "EOF")
    return pts  # 长度 1..n_fut+1


def path_points_dense(pts, step=0.1):
    """把自车路径折线插值为稠密点（默认 0.1m 间距）。"""
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        d = float(np.hypot(x1 - x0, y1 - y0))
        n = max(1, int(np.ceil(d / step)))
        for i in range(n):
            t = i / n
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


def voxel_xy(future_unknown_gt, origin, voxel_size):
    """未知体素中心 xy 坐标（t0 系）。future_unknown_gt: (X,Y,Z) bool。"""
    idx = np.nonzero(future_unknown_gt)
    if idx[0].size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    xs = origin[0] + (idx[0] + 0.5) * voxel_size[0]
    ys = origin[1] + (idx[1] + 0.5) * voxel_size[1]
    zs = origin[2] + (idx[2] + 0.5) * voxel_size[2]
    return np.stack([xs, ys], axis=-1), zs


def clearances(path_xy, vox_xy, margin=1.5):
    """返回 (min clearance m, 侵入体素数) —— 路径点周围 margin 内的未知体素。"""
    if vox_xy.shape[0] == 0:
        return float("inf"), 0
    # (N_path, N_vox) 距离
    d = np.sqrt(((path_xy[:, None, :] - vox_xy[None, :, :]) ** 2).sum(-1))
    return float(d.min()), int((d < margin).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--limit", type=int, default=0, help=">0 时只跑前 N 帧（调试）")
    ap.add_argument("--clear-thresh", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--origin", type=float, nargs=3, default=[-40.0, -40.0, -1.0])
    ap.add_argument("--voxel-size", type=float, nargs=3, default=[0.4, 0.4, 0.4])
    args = ap.parse_args()

    ann = json.load(open(args.annotations))
    split = set(ann[f"{args.split}_split"]) if args.split in ("val", "train") else None
    origin = np.asarray(args.origin, dtype=np.float64)
    vs = np.asarray(args.voxel_size, dtype=np.float64)

    files = sorted(pathlib.Path(args.dataset_dir).glob("*.npz"))
    if split is not None:
        files = [p for p in files if p.name.split("__")[0] in split]
    if args.limit > 0:
        files = files[: args.limit]
    print(f"[mine] frames={len(files)} split={args.split}")

    recs = []
    for i, fp in enumerate(files):
        scene, token = fp.stem.split("__")[0], fp.stem.split("__")[1]
        if scene not in ann["scene_infos"] or token not in ann["scene_infos"][scene]:
            continue
        if i % 500 == 0:
            print(f"[mine] {i}/{len(files)}")
        try:
            fut_xy = ego_future_xy(ann, scene, token, n_fut=4)
        except Exception:
            continue
        path = path_points_dense(fut_xy)
        z = np.load(fp)
        fut = z["future_unknown_gt"].astype(bool)  # (4,X,Y,Z)
        per_h = []
        for k in range(fut.shape[0]):
            vox = voxel_xy(fut[k], origin, vs)
            vox_xy = vox[0] if isinstance(vox, tuple) else vox
            clr, intr = clearances(path, vox_xy, margin=args.margin)
            per_h.append({"h": k + 1, "clearance": clr, "intrusion": intr})
        min_clr = min(x["clearance"] for x in per_h)
        max_intr = max(x["intrusion"] for x in per_h)
        danger = (min_clr < args.clear_thresh) or (max_intr > 0)
        recs.append({
            "scene": scene, "token": token, "n_fut": len(fut_xy) - 1,
            "path_len": float(np.sum(np.hypot(*np.diff(path, axis=0).T))) if len(path) > 1 else 0.0,
            "per_h": per_h, "min_clearance": min_clr, "max_intrusion": max_intr,
            "is_danger": bool(danger),
        })
        if args.limit and i + 1 >= args.limit:
            break

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
    n = len(recs)
    n_d = sum(r["is_danger"] for r in recs)
    clr = np.array([r["min_clearance"] for r in recs])
    intr = np.array([r["max_intrusion"] for r in recs])
    print(f"[mine] frames={n} danger={n_d} ({100.0*n_d/max(n,1):.1f}%)")
    for q in (50, 75, 90, 95, 99):
        print(f"[mine] clearance p{q}: {np.percentile(clr, q):.2f} m")
    print(f"[mine] intrusion>0: {(intr>0).mean()*100:.1f}%  max={intr.max()}")
    print(f"[mine] -> {out}")


if __name__ == "__main__":
    main()