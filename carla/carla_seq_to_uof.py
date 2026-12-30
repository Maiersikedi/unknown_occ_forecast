# -*- coding: utf-8 -*-
"""CARLA 序列 -> UOF 格式（200³@0.4 四态 + 未来未知 GT）。

输入：C:\\carla\\seq\\frame_XXXX.npz（6 相机 sem/dep/T + ego_T），0.1s/帧
输出：C:\\carla\\uof\\uof_<t0>.npz（6 键 + ego_poses）+ manifest.json
      manifest: {"held_out": "construction_vehicle", "n_frames": N}

约定（与 nuScenes/Occ3D 的 UOF 数据一致）：
  * semantics: int16 (200,200,16)，Occ3D 17 类 index 0..16 + free=17（18 类）
  * unknown = GO(0, "others") ∪ held_out(5, construction_vehicle)。
    CARLA 没有 construction_vehicle 语义类 → 把 CARLA 的 Static(20)/Dynamic(21)
    映射到 **0 (others=GO)** → 它们就是 unknown 体素。
    （不要把 unknown 写成 18：make_history_features 的 one-hot 只接受 0..17！）
  * four_state = make_loco_labels(semantics, held_out=5)：
      0 free (sem=17) / 1 background (11..16) / 2 known_thing (1..10 除 5) / 3 unknown (0 或 5)
  * future_unknown_gt: t0 后 4 个 2Hz 帧的 (four_state==3)
  * history_semantics: t0 前 4 个 2Hz 帧的 semantics（对齐 t0 ego 系）
  * mask_camera: 这里全 True（CARLA 六路相机；没点投影到的体素 = free）
  * ego_poses: t0 的 ego->world 4x4
"""
import argparse
import json
import pathlib

import numpy as np

# CARLA 0.9.16 CityObjectLabel -> Occ3D 17-class index (0..16), free=17
CARLA_TO_OCC3D = {
    0: 17,   # NONE -> free
    1: 11,   # roads -> driveable_surface
    2: 13,   # sidewalks -> sidewalk
    3: 15,   # buildings -> manmade
    4: 15,   # walls -> manmade
    5: 1,    # fences -> barrier
    6: 15,   # poles -> manmade
    7: 15,   # trafficlight -> manmade
    8: 15,   # trafficsigns -> manmade
    9: 16,   # vegetation -> vegetation
    10: 14,  # terrain -> terrain
    11: 17,  # sky -> free
    12: 7,   # pedestrians -> pedestrian
    13: 7,   # rider -> pedestrian
    14: 4,   # car -> car
    15: 10,  # truck -> truck
    16: 3,   # bus -> bus
    17: 15,  # train -> manmade
    18: 6,   # motorcycle -> motorcycle
    19: 2,   # bicycle -> bicycle
    20: 0,   # static  -> others (GO) -> UNKNOWN
    21: 0,   # dynamic -> others (GO) -> UNKNOWN
    22: 15,  # other -> manmade
    23: 15,  # water -> manmade
    24: 11,  # roadlines -> driveable_surface
    25: 11,  # ground -> driveable_surface
    26: 15,  # bridge -> manmade
    27: 15,  # railtrack -> manmade
    28: 1,   # guardrail -> barrier
}
HELD_OUT = 5  # construction_vehicle


def four_state_of(sem):
    """Occ3D semantics (0..17) -> UOF four_state (0 free/1 bg/2 known/3 unknown)."""
    fs = np.full(sem.shape, 1, dtype=np.uint8)        # background (stuff)
    fs[sem == 17] = 0                                 # free
    fs[(sem >= 1) & (sem <= 10) & (sem != HELD_OUT)] = 2  # known thing
    fs[(sem == 0) | (sem == HELD_OUT)] = 3            # unknown = GO ∪ held_out
    return fs


def _prio(c):
    """体素冲突时的优先级：unknown(GO) > thing > stuff > free."""
    if c == 0 or c == HELD_OUT:
        return 5
    if 1 <= c <= 10:
        return 4
    if 11 <= c <= 16:
        return 2
    return 1


def backproject_frame(rec, cams, width=400, height=300, fov_deg=90.0):
    """单帧 6 相机 -> 世界系点云 (N,3) + Occ3D 类 (N,)。"""
    all_pts, all_cls = [], []
    fx = width / (2.0 * np.tan(np.deg2rad(fov_deg) / 2.0))
    fy = fx
    cx, cy = width / 2.0, height / 2.0
    uu, vv = np.meshgrid(np.arange(width), np.arange(height))
    lut = np.zeros(256, dtype=np.int64)
    for k, v in CARLA_TO_OCC3D.items():
        lut[k] = v
    for name in cams:
        sem = rec[f"{name}_sem"]
        dep = rec[f"{name}_dep"]
        T = rec[f"{name}_T"]
        valid = (sem > 0) & (dep > 0.5) & (dep < 150.0) & np.isfinite(dep)
        if not valid.any():
            continue
        u = uu[valid].astype(np.float64)
        v = vv[valid].astype(np.float64)
        d = dep[valid].astype(np.float64)
        s = sem[valid].astype(np.int64)
        # 相机系（UE）: x 前, y 右, z 上
        xc = d
        yc = (u - cx) * d / fx
        zc = -(v - cy) * d / fy
        pc = np.stack([xc, yc, zc, np.ones_like(xc)], axis=1)
        pw = (T @ pc.T).T[:, :3]
        all_pts.append(pw)
        all_cls.append(lut[s])
    if not all_pts:
        return np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)
    return np.concatenate(all_pts), np.concatenate(all_cls)


def voxelize(pts, cls, T_ego_t0_inv, grid=(200, 200, 16), origin=(-40.0, -40.0, -1.0), vs=0.4):
    """世界系点云 -> t0 ego 系体素网格 (X,Y,Z) Occ3D 类（空处 free=17）。"""
    if pts.shape[0] == 0:
        return np.full(grid, 17, dtype=np.int16)
    ph = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
    p = (T_ego_t0_inv @ ph.T).T[:, :3]
    idx = np.floor((p - np.asarray(origin)) / vs).astype(np.int64)
    ok = ((idx >= 0) & (idx < np.asarray(grid))).all(axis=1)
    idx, cls = idx[ok], cls[ok]
    if idx.shape[0] == 0:
        return np.full(grid, 17, dtype=np.int16)
    flat = (idx[:, 0] * grid[1] + idx[:, 1]) * grid[2] + idx[:, 2]
    out = np.full(grid[0] * grid[1] * grid[2], 17, dtype=np.int16)
    prio = np.array([_prio(int(c)) for c in cls], dtype=np.int8)
    for o in np.argsort(prio):  # 低优先级先写
        f, c = flat[o], int(cls[o])
        if _prio(c) >= _prio(int(out[f])):
            out[f] = c
    return out.reshape(grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default=r"C:\carla\seq")
    ap.add_argument("--out", default=r"C:\carla\uof")
    ap.add_argument("--t0", type=int, default=5, help="t0 帧索引（0.1s 索引）")
    ap.add_argument("--future-step", type=int, default=5, help="2Hz 间隔（0.1s 帧数）")
    ap.add_argument("--held-out", default="construction_vehicle")
    args = ap.parse_args()

    frames = sorted(pathlib.Path(args.seq).glob("frame_*.npz"))
    n = len(frames)
    print(f"[conv] frames={n}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = ["FRONT", "FRONT_RIGHT", "FRONT_LEFT", "BACK", "BACK_RIGHT", "BACK_LEFT"]
    step = args.future_step
    hz_idx = list(range(args.t0, n, step))
    print(f"[conv] 2Hz frames: {hz_idx}")
    if len(hz_idx) < 5:
        print("!! need >=5 2Hz frames (t0 + 4 future)"); return

    cache = {}
    for i in hz_idx:
        rec = np.load(frames[i])
        pts, cls = backproject_frame(rec, cams)
        cache[i] = (pts, cls, rec["ego_T"])
        print(f"[conv] backproject frame {i}: pts={pts.shape[0]}")

    i0 = hz_idx[0]
    pts0, cls0, T0 = cache[i0]
    T0_inv = np.linalg.inv(T0)
    sem0 = voxelize(pts0, cls0, T0_inv)
    fs = four_state_of(sem0)

    hist_idx = [i0 - step * k for k in range(4, 0, -1)]
    hist = []
    for hi in hist_idx:
        if hi >= 0 and hi in cache:
            hpts, hcls, _ = cache[hi]
            hist.append(voxelize(hpts, hcls, T0_inv))
        else:
            hist.append(sem0)
    hist = np.stack(hist)

    fut = []
    for k in range(1, 5):
        fi = hz_idx[k]
        fpts, fcls, _ = cache[fi]
        fgrid = voxelize(fpts, fcls, T0_inv)
        fut.append((four_state_of(fgrid) == 3).astype(np.uint8))
    fut = np.stack(fut)

    rec0 = np.load(frames[i0])
    np.savez_compressed(
        out / f"uof_{i0:04d}.npz",
        semantics=sem0.astype(np.int16),
        four_state=fs.astype(np.uint8),
        unknown_gt=(fs == 3).astype(np.uint8),
        future_unknown_gt=fut.astype(np.uint8),
        history_semantics=hist.astype(np.int16),
        mask_camera=np.ones(sem0.shape, dtype=bool),
        # 注意: 不要写 ego_poses —— SceneData 要求 (N,7) 位姿格式，4x4 会炸 load_dataset_dir
    )
    (out / "manifest.json").write_text(json.dumps({"held_out": args.held_out, "n_frames": 1}))
    print(f"[conv] saved uof_{i0:04d}.npz  unknown_t0={int((fs==3).sum())} "
          f"future_unknown={[int(f.sum()) for f in fut]}")
    print("[conv] class histogram:", {int(k): int(v) for k, v in zip(*np.unique(sem0, return_counts=True))})


if __name__ == "__main__":
    main()
