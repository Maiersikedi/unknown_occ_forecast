# -*- coding: utf-8 -*-
"""CARLA 序列采集（6 相机语义+深度，同步模式）→ 供 UOF 体素化转换。

每帧保存一个 npz：frame_XXXX.npz，含
  {CAM}_sem  uint8  (H,W)   语义类别 id（CARLA CityObjectLabel 0..28）
  {CAM}_dep  float32(H,W)   深度（米）
  {CAM}_T    float64(4,4)   相机 -> 世界 变换矩阵（actor.get_transform().get_matrix()）
  ego_T      float64(4,4)   ego -> 世界
  ego_translation float64(3)
meta.json: cams 信息 + frames 的 idx/ego 记录 + dt

用法（server 已启动，CARLA 0.9.16，Windows 本机）:
  python carla_capture_seq.py --frames 60 --dt 0.1 --out C:\\carla\\seq
  （默认加载当前 world，不 load_world——load_world 会超时/很慢）
"""
import argparse
import json
import pathlib

import numpy as np

CAMS = {
    "FRONT": (1.7, 0.0, 1.6, 0.0),
    "FRONT_RIGHT": (1.5, -0.5, 1.6, -90.0),
    "FRONT_LEFT": (1.5, 0.5, 1.6, 90.0),
    "BACK": (-1.9, 0.0, 1.6, 180.0),
    "BACK_RIGHT": (-1.5, -0.5, 1.6, -135.0),
    "BACK_LEFT": (-1.5, 0.5, 1.6, 135.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--out", default=r"C:\carla\seq")
    ap.add_argument("--spawn", type=int, default=10)
    ap.add_argument("--map", default="Town01")
    ap.add_argument("--load-map", action="store_true", help="重载地图（默认用当前 world）")
    ap.add_argument("--no-autopilot", action="store_true", help="不启用 autopilot（默认启用）")
    args = ap.parse_args()

    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.load_world(args.map) if args.load_map else client.get_world()

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = args.dt
    settings.max_substep_delta_time = 0.01
    settings.max_substeps = 10
    world.apply_settings(settings)

    bp_veh = world.get_blueprint_library().find("vehicle.tesla.model3")
    spawns = world.get_map().get_spawn_points()
    ego = None
    for off in range(len(spawns)):
        idx = (args.spawn + off) % len(spawns)
        try:
            ego = world.spawn_actor(bp_veh, spawns[idx])
            print(f"[capture] spawned at point {idx}")
            break
        except RuntimeError:
            continue
    if ego is None:
        raise RuntimeError("所有 spawn 点均失败")

    if not args.no_autopilot:
        ego.set_autopilot(True)
        print("[capture] autopilot enabled")

    sensors = {}
    bp_sem = world.get_blueprint_library().find("sensor.camera.semantic_segmentation")
    bp_dep = world.get_blueprint_library().find("sensor.camera.depth")
    for name, (x, y, z, yaw) in CAMS.items():
        tf = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw))
        for kind, bp in (("sem", bp_sem), ("dep", bp_dep)):
            b = bp
            b.set_attribute("image_size_x", str(args.width))
            b.set_attribute("image_size_y", str(args.height))
            b.set_attribute("fov", "90")
            sensors[(name, kind)] = world.spawn_actor(b, tf, attach_to=ego)

    frames = {(n, k): {} for n in CAMS for k in ("sem", "dep")}

    def make_cb(name, kind):
        def cb(img):
            frames[(name, kind)][img.frame] = img
        return cb

    for (name, kind), actor in sensors.items():
        actor.listen(make_cb(name, kind))

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"cams": {n: {"width": args.width, "height": args.height, "fov": 90} for n in CAMS},
            "frames": [], "dt": args.dt}

    done = 0
    ticks = 0
    while done < args.frames and ticks < args.frames * 20:
        world.tick()
        ticks += 1
        any_img = next(iter(frames[(list(CAMS)[0], "sem")].values()), None)
        if any_img is None:
            continue
        fid = any_img.frame
        if not all(fid in frames[(n, k)] for n in CAMS for k in ("sem", "dep")):
            continue
        rec = {}
        for name in CAMS:
            sem_img = frames[(name, "sem")][fid]
            dep_img = frames[(name, "dep")][fid]
            sem = np.frombuffer(sem_img.raw_data, dtype=np.uint8).reshape(
                (args.height, args.width, 4))[:, :, 2].copy()  # R 通道 = class id
            bgra = np.frombuffer(dep_img.raw_data, dtype=np.uint8).reshape(
                (args.height, args.width, 4)).astype(np.float32)
            norm = (bgra[:, :, 2] + bgra[:, :, 1] * 256.0 + bgra[:, :, 0] * 65536.0) / (256.0 ** 3 - 1)
            rec[f"{name}_sem"] = sem
            rec[f"{name}_dep"] = (1000.0 * norm).astype(np.float32)
            rec[f"{name}_T"] = np.asarray(sensors[(name, "sem")].get_transform().get_matrix(), dtype=np.float64)
        ego_tf = ego.get_transform()
        rec["ego_T"] = np.asarray(ego_tf.get_matrix(), dtype=np.float64)
        rec["ego_translation"] = np.array([ego_tf.location.x, ego_tf.location.y, ego_tf.location.z], dtype=np.float64)
        np.savez_compressed(out / f"frame_{done:04d}.npz", **rec)
        meta["frames"].append({"idx": done, "frame": int(fid), "ego": rec["ego_translation"].tolist()})
        done += 1
        for key in frames:  # 清理旧帧缓存
            frames[key] = {k: v for k, v in frames[key].items() if k >= fid}

    # meta 必须在销毁 actor 之前写（之前版本的坑：destroy 后再 get_transform 会报错）
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    for actor in sensors.values():
        actor.stop()
        actor.destroy()
    ego.destroy()
    settings.synchronous_mode = False
    world.apply_settings(settings)
    print(f"[capture] saved {done} frames -> {out}")


if __name__ == "__main__":
    main()
