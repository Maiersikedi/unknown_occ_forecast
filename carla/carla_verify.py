# -*- coding: utf-8 -*-
"""CARLA 同步模式连通性 + 相机验证（Windows 本机）。

用法（先启动 server）:
  python carla_verify.py --out C:\\carla\\verify_sync.npz

关键点:
  * 必须用同步模式 (synchronous_mode=True) —— 否则相机帧与 world.tick 不同步，
    读到半帧/撕裂（曾出现全黑 + 条纹）。
  * max_substeps 必须在 [1,16]；dt=0.1, substep=0.01 -> substeps=10。
"""
import argparse
import pathlib
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", default=r"C:\carla\verify_sync.npz")
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--height", type=int, default=300)
    args = ap.parse_args()

    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    print("[verify] server:", client.get_server_version(), "| map:", world.get_map().name)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    settings.max_substep_delta_time = 0.01
    settings.max_substeps = 10
    world.apply_settings(settings)

    bp_veh = world.get_blueprint_library().find("vehicle.tesla.model3")
    ego = None
    for sp in world.get_map().get_spawn_points():
        try:
            ego = world.spawn_actor(bp_veh, sp)
            break
        except RuntimeError:
            continue
    if ego is None:
        raise RuntimeError("no free spawn point")

    bp_rgb = world.get_blueprint_library().find("sensor.camera.rgb")
    bp_dep = world.get_blueprint_library().find("sensor.camera.depth")
    for bp in (bp_rgb, bp_dep):
        bp.set_attribute("image_size_x", str(args.width))
        bp.set_attribute("image_size_y", str(args.height))
        bp.set_attribute("fov", "90")

    tf = carla.Transform(carla.Location(x=1.4, z=1.6), carla.Rotation())
    cam_rgb = world.spawn_actor(bp_rgb, tf, attach_to=ego)
    cam_dep = world.spawn_actor(bp_dep, tf, attach_to=ego)

    store = {"rgb": None, "depth": None}

    def on_rgb(img):
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
        store["rgb"] = arr[:, :, 2::-1].copy()  # BGRA -> RGB

    def on_dep(img):
        bgra = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4)).astype(np.float32)
        norm = (bgra[:, :, 2] + bgra[:, :, 1] * 256.0 + bgra[:, :, 0] * 65536.0) / (256.0 ** 3 - 1)
        store["depth"] = (1000.0 * norm).astype(np.float32)

    cam_rgb.listen(on_rgb)
    cam_dep.listen(on_dep)

    for _ in range(40):
        world.tick()
        if store["rgb"] is not None and store["depth"] is not None:
            break
        time.sleep(0.02)

    cam_rgb.stop()
    cam_dep.stop()
    for a in (cam_rgb, cam_dep, ego):
        a.destroy()
    settings.synchronous_mode = False
    world.apply_settings(settings)

    if store["rgb"] is None:
        raise RuntimeError("no rgb frame received (sync mode not working?)")
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **store)
    print("[verify] rgb mean %.1f std %.1f | depth median %.2f m" % (
        store["rgb"].mean(), store["rgb"].std(), float(np.median(store["depth"]))))
    print("[verify] saved", out)


if __name__ == "__main__":
    main()
