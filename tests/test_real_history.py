"""real 模式 history 对齐测试：伪造 nuScenes JSON 树 + gts 树，验证 t0-ego 对齐。

位姿设定（voxel=0.4m）：
  T(s0)=1.7, T(s1)=1.1, T(t0=s2)=0.5（各帧 ego 沿 x 位移；R 恒等）
  → 前向采样（io/pose）：t0 体素 i_t 中心经 world 投回源帧，源索引 floor((srcX+40)/0.4)
    s1: 标记 100 -> t0 索引 101；s0: 标记 80 -> t0 索引 83
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402

GRID = {"grid_size": (200, 200, 16), "voxel_size": 0.4, "origin": (-40.0, -40.0, -1.0)}


def _make_fake(root: pathlib.Path):
    # nuScenes JSON
    toks = ["s0", "s1", "s2"]
    poses = {"s0": 1.7, "s1": 1.1, "s2": 0.5}
    samples, sd, egos = [], [], []
    for i, t in enumerate(toks):
        samples.append({"token": t, "prev": toks[i - 1] if i > 0 else "",
                        "next": toks[i + 1] if i < 2 else "",
                        "data": {"LIDAR_TOP": f"sd_{t}"}})
        sd.append({"token": f"sd_{t}", "sample_token": t, "channel": "LIDAR_TOP",
                   "ego_pose_token": f"ego_{t}"})
        egos.append({"token": f"ego_{t}", "translation": [poses[t], 0.0, 0.0],
                     "rotation": [1.0, 0.0, 0.0, 0.0]})
    json.dump({"samples": False}, open(root / "placeholder.json", "w"))  # 防误用
    json.dump(samples, open(root / "sample.json", "w"))
    json.dump(sd, open(root / "sample_data.json", "w"))
    json.dump(egos, open(root / "ego_pose.json", "w"))
    json.dump([], open(root / "sample_annotation.json", "w"))
    json.dump([], open(root / "category.json", "w"))

    # gts 树：每帧一组标记
    gts = root / "gts"
    markers = {"s0": (80, 5, 2), "s1": (100, 5, 2), "s2": (120, 5, 2)}
    for t, (ix, iy, iz) in markers.items():
        sem = np.full(GRID["grid_size"], 17, dtype=np.int16)
        sem[ix, iy, iz] = 9
        d = gts / "scene-x" / t
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "labels.npz", semantics=sem,
                            mask_lidar=np.ones_like(sem, dtype=bool),
                            mask_camera=np.ones_like(sem, dtype=bool))
    return gts


def test_history_aligned():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        gts = _make_fake(root)
        hist = ds._history_aligned(root, gts, "scene-x", "s2",
                                   GRID["grid_size"], t_hist=4, grid_cfg=GRID)
    assert hist.shape == (4, 200, 200, 16)
    assert hist[3, 120, 5, 2] == 9      # t0 自身
    assert hist[2, 101, 5, 2] == 9      # s1: 100 -> 101（前向采样）
    assert hist[1, 83, 5, 2] == 9       # s0: 80 -> 83
    assert np.all(hist[0] == 17)        # 最远历史缺帧 -> free 整槽
    assert hist[2, 100, 5, 2] == 17     # s1 移位后原位置 100 为空（背景 17，非标记）
    # t0 自身未被动过
    assert hist[3, 102, 5, 2] == 17