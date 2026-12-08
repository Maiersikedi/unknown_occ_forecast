# -*- coding: utf-8 -*-
"""run_real --annotations scene 切片测试（供多进程并行全量构建）+ train.py eval payload。

a) 有 --annotations 时 scene 列表 = scene_infos keys ∩ gts_root 实际目录、按名排序，
   再按 [scene_index_start, scene_index_end)（start 闭 / end 开）切片；
b) 三个"进程"切片 [0,2) / [2,4) / [4,6)：产物 scene 覆盖恰为 s0..s5 全部、
   互不重叠、各自 out 目录 npz 数正确（每帧 future 链完整、未来未知取
   (sem==held_out)|(sem==0)，held_out 用 OCC3D_CLASSES 中存在的类索引 2=bicycle）；
c) 越界/非法区间（start>=len、end<=start、负索引）报清晰错误；
   无 --annotations 时非默认 slice 参数报错；
d) train.py 新增 _write_eval_payload：eval.json 写全 evaluate() 返回的
   aggregate + per_scene（val 评估块回归；不经 train.py main）。
"""
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402
from uof.cli.train import _write_eval_payload  # noqa: E402
from uof.io.occ3d_loader import OCC3D_CLASSES  # noqa: E402

# run_real real 模式内部硬编码的网格（io.pose 对齐按此生成 t0 网格，语义须同尺寸）
GRID = {"grid_size": (200, 200, 16), "voxel_size": 0.4, "origin": (-40.0, -40.0, -1.0)}
HELD = OCC3D_CLASSES.index("bicycle")  # 2：OCC3D_CLASSES 中存在的类索引
ASSERT_HELD = 2


def _fake_ann(root: pathlib.Path, scenes: dict, poses: dict,
              val=()) -> pathlib.Path:
    """小型 annotations.json；scenes: {scene: [token 链]}，next/prev 由链推导（EOF 结尾）。"""
    scene_infos = {}
    for sc, toks in scenes.items():
        info = {}
        for idx, t in enumerate(toks):
            info[t] = {
                "ego_pose": {"translation": [poses[t], 0.0, 0.0],
                             "rotation": [1.0, 0.0, 0.0, 0.0]},
                "prev": toks[idx - 1] if idx > 0 else "EOF",
                "next": toks[idx + 1] if idx < len(toks) - 1 else "EOF",
                "gt_path": f"gts/{sc}/{t}/labels.npz",
                "timestamp": idx * 500000,
                "camera_sensor": {"sensor_token": "STOP"},
            }
        scene_infos[sc] = info
    ann = {"train_split": list(scenes), "val_split": list(val), "scene_infos": scene_infos}
    p = root / "annotations.json"
    p.write_text(json.dumps(ann), encoding="utf-8")
    return p


def _fake_gts(root: pathlib.Path, scenes: dict, markers: dict) -> pathlib.Path:
    """gts 树：每帧 labels.npz（semantics 17 背景 + markers）。

    markers: {scene: {token: {体素索引: 类号}}}；labels.npz 含
    semantics / mask_lidar / mask_camera。
    """
    g = root / "gts"
    for sc, toks in scenes.items():
        for t in toks:
            sem = np.full(GRID["grid_size"], 17, dtype=np.int16)
            for (ix, iy, iz), cls in (markers.get(sc, {}).get(t) or {}).items():
                sem[ix, iy, iz] = cls
            d = g / sc / t
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "labels.npz", semantics=sem,
                                mask_lidar=np.ones_like(sem, dtype=bool),
                                mask_camera=np.ones_like(sem, dtype=bool))
    return g


def _run_slice(tmp_path, ann_p, gts, start, end, out_name):
    out = tmp_path / out_name
    ds.run_real(gts, None, HELD, out, split="val", scene_filter=None,
                max_frames=None, t_hist=4, t_fut=1, annotations=str(ann_p),
                scene_index_start=start, scene_index_end=end)
    return out


def test_scene_slice_covers_all_disjoint(tmp_path):
    # 6 scene（scene_infos 对齐）+ annotations 多一个 gts 缺失的 scene（剔除）+
    # gts 多一个不在 scene_infos 的目录（剔除）-> scene 列表恰为 s0..s5
    scenes = {f"s{i}": ["f0", "f1", "f2"] for i in range(6)}
    scenes["s6_missing"] = ["f0", "f1", "f2"]   # 仅 annotations，无 gts 目录 -> 交集剔除
    poses = {"f0": 0.5, "f1": 0.9, "f2": 1.7}
    ann_p = _fake_ann(tmp_path, scenes, poses, val=["s0", "s4"])
    # 每 scene 未来帧（f1/f2）放 held/GO 标记：未来未知 = (sem==held_out)|(sem==0)
    markers = {
        f"s{i}": {
            "f1": {(80, 5, 2): ASSERT_HELD},
            "f2": {(100, 5, 2): ASSERT_HELD, (50, 10, 2): 0},   # 0=GO 亦计入未知
        }
        for i in range(6)
    }
    gts = _fake_gts(tmp_path, {f"s{i}": ["f0", "f1", "f2"] for i in range(6)}, markers)
    (gts / "aaa_not_in_ann").mkdir(parents=True)   # 不在 scene_infos -> 交集剔除

    expected = [{"s0", "s1"}, {"s2", "s3"}, {"s4", "s5"}]
    outs = [_run_slice(tmp_path, ann_p, gts, sl[0], sl[1], f"out_{sl[0]}_{sl[1]}")
            for sl in ((0, 2), (2, 4), (4, 6))]
    # 三进程产物 scene 覆盖恰为 s0..s5、互不重叠、各自 out 目录 npz 数正确
    seen, all_names = set(), []
    for out, exp in zip(outs, expected):
        npzs = sorted(p.name for p in out.glob("*.npz"))
        prefixes = {n.split("__")[0] for n in npzs}
        assert prefixes == exp, (out, prefixes)
        # 每 scene 3 帧、t_fut=1：处理 2 帧（末帧链尾跳过）-> 4 个 npz
        assert len(npzs) == 4
        assert (out / "manifest.json").exists()
        all_names += npzs
        seen |= prefixes
    assert seen == {f"s{i}" for i in range(6)}
    assert len(all_names) == len(set(all_names))   # 互不重叠
    # 各 out 目录 val_split.json 只含本切片产出的 val scene（交集语义在切片内成立）
    assert json.loads((outs[0] / "val_split.json").read_text(encoding="utf-8")) == ["s0"]
    assert json.loads((outs[1] / "val_split.json").read_text(encoding="utf-8")) == []
    assert json.loads((outs[2] / "val_split.json").read_text(encoding="utf-8")) == ["s4"]
    # future 链可用 & (sem==held_out)|(sem==0) 口径：
    #   s0/f0 的未来 = f1（标记 80，T 差 0.4m）-> t0 索引 81
    #   s0/f1 的未来 = f2（held 100 -> 102，GO 50 -> 52，T 差 0.8m）
    d0 = np.load(outs[0] / "s0__f0.npz")
    assert d0["future_unknown_gt"].shape == (1,) + tuple(GRID["grid_size"])
    assert d0["future_unknown_gt"][0, 81, 5, 2] == 1 and d0["future_unknown_gt"][0].sum() == 1
    d1 = np.load(outs[0] / "s0__f1.npz")
    assert d1["future_unknown_gt"][0, 102, 5, 2] == 1
    assert d1["future_unknown_gt"][0, 52, 10, 2] == 1 and d1["future_unknown_gt"][0].sum() == 2


@pytest.mark.parametrize("start,end,match", [
    (8, None, "零产出"),      # start >= len(6)
    (4, 3, "空区间"),          # end <= start
    (-1, None, "不能为负"),    # 负索引
    (0, -2, "不能为负"),
    (6, 8, "零产出"),          # start == len
])
def test_scene_slice_bad_range(tmp_path, start, end, match):
    scenes = {f"s{i}": ["f0"] for i in range(6)}
    ann_p = _fake_ann(tmp_path, scenes, {"f0": 0.5})
    gts = _fake_gts(tmp_path, scenes, {})
    with pytest.raises(ValueError, match=match):
        _run_slice(tmp_path, ann_p, gts, start, end, "out_bad")


def test_scene_slice_requires_annotations(tmp_path):
    gts = tmp_path / "gts"
    (gts / "s0").mkdir(parents=True)
    (tmp_path / "nusc").mkdir()
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="annotations"):
        ds.run_real(gts, tmp_path / "nusc", HELD, out, split="val",
                    scene_filter=None, max_frames=None, t_hist=4, t_fut=1,
                    annotations=None, scene_index_start=1, scene_index_end=2)


def test_write_eval_payload_contains_per_scene(tmp_path):
    """train.py 的 val 评估块（_write_eval_payload）写全 evaluate() 返回结构。"""
    out = tmp_path / "run_x"
    val_res = {
        "per_scene": [
            {"scene_id": "s0", "n_regions": 2,
             "per_horizon": {1: {"iou": 0.25, "recall": 0.5, "precision": 0.4,
                                 "cov": 0.1, "div": 0.5, "nll": 1.2, "ece": 0.1,
                                 "gt_unknown": 4, "pred_occ_unknown": 3}},
             "tsc": 0.75, "stratified": {}},
        ],
        "aggregate": {"horizons": [1], "per_horizon": {1: {"iou": 0.25}},
                      "tsc": 0.75, "n_regions_mean": 2.0},
    }
    ev = _write_eval_payload(out, "model.pt", val_res, {"epochs": 1}, "run_x")
    assert ev == out / "eval.json" and ev.exists()
    data = json.loads(ev.read_text(encoding="utf-8"))
    # 键名与 evaluate() 返回值一致（aggregate / per_scene），且结构可被 json.dump
    assert set(data) == {"run_id", "checkpoint", "config", "aggregate", "per_scene"}
    assert data["run_id"] == "run_x"
    assert data["checkpoint"] == "model.pt"
    assert data["per_scene"][0]["scene_id"] == "s0"
    assert data["per_scene"][0]["per_horizon"]["1"]["iou"] == 0.25
    assert data["aggregate"]["per_horizon"]["1"]["iou"] == 0.25
    assert data["aggregate"]["horizons"] == [1]