# -*- coding: utf-8 -*-
"""CARLA 窗口的「旁观者」相机跟随脚本（不需要 pygame）。

用法（CARLA 必须是以“带窗口”方式启动的，不是 -RenderOffScreen）：
  python carla_watch.py                # 找现有车；没有则 spawn 一辆 autopilot 车
  python carla_watch.py --seconds 120  # 跑 120 秒后退出（车/窗口保留）
  python carla_watch.py --view top     # 俯视
  python carla_watch.py --no-spawn     # 只跟已有车辆（不 spawn）

CARLA 窗口自带的自由视角：按住鼠标右键 + WASD/QE 移动、移动鼠标转视角。
"""
import argparse
import time

import carla


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--seconds", type=float, default=0, help="0 = 一直跟随（Ctrl+C 退出）")
    ap.add_argument("--view", choices=["chase", "top"], default="chase")
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.05)
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    print("[watch] map:", world.get_map().name, "| sync:", world.get_settings().synchronous_mode)

    veh = list(world.get_actors().filter("vehicle.*"))
    ego = None
    for a in veh:
        if a.attributes.get("role_name") == "ego":
            ego = a
            break
    if ego is None and veh:
        ego = veh[0]
    if ego is None and not args.no_spawn:
        bp = world.get_blueprint_library().find("vehicle.tesla.model3")
        for sp in world.get_map().get_spawn_points():
            try:
                ego = world.spawn_actor(bp, sp)
                ego.set_autopilot(True)
                print("[watch] spawned autopilot vehicle", ego.id)
                break
            except RuntimeError:
                continue
    if ego is None:
        raise RuntimeError("no vehicle; run without --no-spawn or use a spawn script first")

    spec = world.get_spectator()
    sync = world.get_settings().synchronous_mode
    t0 = time.time()
    try:
        while True:
            if sync:
                world.tick()
            tr = ego.get_transform()
            if args.view == "top":
                loc = carla.Location(x=tr.location.x, y=tr.location.y, z=tr.location.z + 25)
                rot = carla.Rotation(pitch=-90, yaw=tr.rotation.yaw, roll=0)
            else:
                loc = tr.transform(carla.Location(x=-8, y=0, z=4))
                rot = carla.Rotation(pitch=-15, yaw=tr.rotation.yaw)
            spec.set_transform(carla.Transform(loc, rot))
            time.sleep(args.sleep)
            if args.seconds and time.time() - t0 > args.seconds:
                break
    except KeyboardInterrupt:
        pass
    print("[watch] done")


if __name__ == "__main__":
    main()
