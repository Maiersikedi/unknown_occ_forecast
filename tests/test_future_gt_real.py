import json
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from uof.io.future_gt import build_future_unknown_nuscenes

GRID = {"grid_size": (32, 32, 8), "voxel_size": 0.2, "origin": (-3.2, -3.2, -0.8)}


def _make_fake_nusc(root: pathlib.Path):
    n_fut = 2
    sd_toks = [f"sd{i}" for i in range(3)]
    egos = [{"token": f"ego{i}", "translation": [0.2 * i, 0.0, 0.0],
             "rotation": [1.0, 0.0, 0.0, 0.0]} for i in range(3)]
    samples, prev = [], ""
    for i in range(3):
        samples.append({"token": f"s{i}", "timestamp": i * 500000, "prev": prev,
                        "next": f"s{i+1}" if i < 2 else "", "scene_token": "scene0",
                        "data": {"LIDAR_TOP": sd_toks[i]}})
        prev = f"s{i}"
    sample_data = [{"token": sd_toks[i], "sample_token": f"s{i}", "channel": "LIDAR_TOP",
                    "ego_pose_token": f"ego{i}"} for i in range(3)]
    anns = []
    for i in (1, 2):
        anns.append({"token": f"a{i}", "sample_token": f"s{i}", "category_token": "ct",
                     "translation": [-1.2 + 0.4 * (i - 1), 0.0, 0.2],
                     "size": [1.6, 0.6, 0.8], "rotation": [1.0, 0.0, 0.0, 0.0],
                     "category_name": "vehicle.trailer"})
    json.dump([{"token": "ct", "name": "vehicle.trailer"}], open(root / "category.json", "w"))
    json.dump(samples, open(root / "sample.json", "w"))
    json.dump(sample_data, open(root / "sample_data.json", "w"))
    json.dump(anns, open(root / "sample_annotation.json", "w"))
    json.dump(egos, open(root / "ego_pose.json", "w"))


def test_real_path_motion(tmp_path):
    _make_fake_nusc(tmp_path)
    fut = build_future_unknown_nuscenes(str(tmp_path), "s0", {"vehicle.trailer"}, GRID, n_fut=2)
    assert len(fut) == 2
    for g in fut:
        assert g.shape == (32, 32, 8) and g.dtype == bool and g.sum() > 0
    x1 = np.argwhere(fut[0])[:, 0].mean()
    x2 = np.argwhere(fut[1])[:, 0].mean()
    assert x2 > x1  # trailer 向右前移动


def test_real_path_static_go_copied(tmp_path):
    _make_fake_nusc(tmp_path)
    go = np.zeros((32, 32, 8), dtype=bool)
    go[10:12, 20:22, 2] = True
    fut = build_future_unknown_nuscenes(str(tmp_path), "s0", {"vehicle.trailer"}, GRID,
                                        n_fut=2, static_go_voxels=go)
    for g in fut:
        assert g[10:12, 20:22, 2].all()  # GO 块保持
