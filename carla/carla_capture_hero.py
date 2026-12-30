# -*- coding: utf-8 -*-
"""「手动开 + 同时采样」：给 manual_control 的 hero 车 attach 6 相机，约 2Hz 存帧。

用法：
  1) 另一个终端起 manual_control（pygame window）并手动开车
  2) 再开一个终端：  py C:\\carla\\scripts\\carla_capture_hero.py --out C:\\carla\\seq_manual --seconds 120
  3) 手动开完后 → 转 UOF：
     py C:\\carla\\scripts\\carla_seq_to_uof.py --seq C:\\carla\\seq_manual --out C:\\carla\\uof_manual --t0 5 --future-step 1

说明：
  * 约 2Hz 采样（墙钟每 0.5 s 存一帧完整的 6 相机帧）→ 转换时 --future-step 1
  * 相机偏移按 **hero 车的 bounding box 自适应**（cybertruck 比 model3 大，固定偏移会把相机埋进车体）
  * 输出与 carla_capture_seq.py 同格式：frame_XXXX.npz：{CAM}_sem/{CAM}_dep/{CAM}_T/ego_T/ego_translation
  * 不会 kill 你的车/模拟器；Ctrl+C 退出（只是停止采样）
"""
import argparse
import json
import pathlib
import time

import numpy as np

CAMS_ORDER = ["FRONT", "FRONT_RIGHT", "FRONT_LEFT", "BACK", "BACK_RIGHT", "BACK_LEFT"]


def rig_from_bbox(hero):
    """按车辆 bounding box 算 6 相机挂点 (x,y,z,yaw)。"""
    bb = hero.bounding_box
    cx = bb.location.x
    cz = bb.location.z
    ex, ey, ez = bb.extent.x, bb.extent.y, bb.extent.z
    z = cz + ez + 0.45          # 车顶上方 0.45m
    return {
        "FRONT": (cx + ex + 0.6, 0.0, z, 0.0),
        "FRONT_RIGHT": (cx + ex * 0.4, -(ey + 0.5), z, -90.0),
        "FRONT_LEFT": (cx + ex * 0.4, (ey + 0.5), z, 90.0),
        "BACK": (cx - ex - 0.6, 0.0, z, 180.0),
        "BACK_RIGHT": (cx - ex * 0.4, -(ey + 0.5), z, -90.0),
        "BACK_LEFT": (cx - ex * 0.4, (ey + 0.5), z, 90.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", default=r"C:\carla\seq_manual")
    ap.add_argument("--seconds", type=float, default=0, help="0=直到 Ctrl+C")
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--period", type=float, default=0.5, help="存帧间隔秒（默认 0.5s = 2Hz）")
    args = ap.parse_args()

    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()

    hero = None
    for a in world.get_actors().filter("vehicle.*"):
        if a.attributes.get("role_name") == "hero":
            hero = a
            break
    if hero is None:
        raise RuntimeError("没找到 hero 车 —— 先起 manual_control.py（--rolename 默认 hero），再跑本脚本")

    cams = rig_from_bbox(hero)
    print("[hero-capture] hero:", hero.type_id, "bbox extent:", hero.bounding_box.extent, flush=True)

    sensors = {}
    bp_sem = world.get_blueprint_library().find("sensor.camera.semantic_segmentation")
    bp_dep = world.get_blueprint_library().find("sensor.camera.depth")
    for name in CAMS_ORDER:
        x, y, z, yaw = cams[name]
        tf = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw))
        for kind, bp in (("sem", bp_sem), ("dep", bp_dep)):
            b = bp
            b.set_attribute("image_size_x", str(args.width))
            b.set_attribute("image_size_y", str(args.height))
            b.set_attribute("fov", "90")
            sensors[(name, kind)] = world.spawn_actor(b, tf, attach_to=hero)

    frames = {}

    def make_cb(name, kind):
        def cb(img):
            frames.setdefault(img.frame, {})[f"{name}_{kind}"] = img
        return cb

    for (name, kind), actor in sensors.items():
        actor.listen(make_cb(name, kind))

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"cams": {n: {"width": args.width, "height": args.height, "fov": 90} for n in CAMS_ORDER},
            "frames": [], "dt": args.period, "source": "manual_control_hero", "hero": hero.type_id}
    saved = 0
    t0 = time.time()
    last_save = 0.0
    last_fid = -1
    try:
        while True:
            if args.seconds and time.time() - t0 > args.seconds:
                break
            now = time.time()
            if now - last_save >= args.period:
                complete = [fid for fid, d in frames.items()
                            if fid > last_fid and len(d) == len(CAMS_ORDER) * 2]
                if complete:
                    fid = max(complete)
                    d = frames[fid]
                    rec = {}
                    for name in CAMS_ORDER:
                        sem = np.frombuffer(d[f"{name}_sem"].raw_data, dtype=np.uint8).reshape(
                            (args.height, args.width, 4))[:, :, 2].copy()
                        bgra = np.frombuffer(d[f"{name}_dep"].raw_data, dtype=np.uint8).reshape(
                            (args.height, args.width, 4)).astype(np.float32)
                        norm = (bgra[:, :, 2] + bgra[:, :, 1] * 256.0 + bgra[:, :, 0] * 65536.0) / (256.0 ** 3 - 1)
                        rec[f"{name}_sem"] = sem
                        rec[f"{name}_dep"] = (1000.0 * norm).astype(np.float32)
                        rec[f"{name}_T"] = np.asarray(
                            sensors[(name, "sem")].get_transform().get_matrix(), dtype=np.float64)
                    ego_tf = hero.get_transform()
                    rec["ego_T"] = np.asarray(ego_tf.get_matrix(), dtype=np.float64)
                    rec["ego_translation"] = np.array(
                        [ego_tf.location.x, ego_tf.location.y, ego_tf.location.z], dtype=np.float64)
                    np.savez_compressed(out / f"frame_{saved:04d}.npz", **rec)
                    meta["frames"].append({"idx": saved, "frame": int(fid),
                                           "ego": rec["ego_translation"].tolist(),
                                           "timestamp": float(d[f"{list(CAMS_ORDER)[0]}_sem"].timestamp)})
                    saved += 1
                    last_save = now
                    last_fid = fid
                    print(f"[hero-capture] saved {saved} frames (frame {fid})", flush=True)
                    for k in list(frames.keys()):
                        if k <= fid:
                            del frames[k]
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass

    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    for a in sensors.values():
        a.stop()
        a.destroy()
    print(f"[hero-capture] saved {saved} frames -> {out}")


if __name__ == "__main__":
    main()
