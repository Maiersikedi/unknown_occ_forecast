"""dataset 加载与 S1 特征构造测试（基于 dry-run M1 产物，不依赖真实数据）。"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402
from uof.train.dataset import load_dataset_dir, make_history_features  # noqa: E402

CFG = {"grid_size": (32, 32, 8), "voxel_size": 0.2, "origin": (-3.2, -3.2, -0.8),
       "T": 4, "T_fut": 4, "C": 6, "held_out": 9}


def test_load_dryrun_dir(tmp_path):
    out = tmp_path / "d"
    ds.run_dry(out, n_scenes=3, held_out=9, cfg=CFG)
    train, val = load_dataset_dir(str(out))
    assert len(train) == 3 and len(val) == 0
    # val 切分文件
    val_ids = ["scene_000"]
    (out / "val_split.json").write_text(json.dumps(val_ids), encoding="utf-8")
    train2, val2 = load_dataset_dir(str(out))
    assert len(val2) == 1 and val2[0].meta["scene_id"] == "scene_000"
    assert len(train2) == 2


def test_make_history_features_from_meta(tmp_path):
    out = tmp_path / "d2"
    ds.run_dry(out, n_scenes=1, held_out=9, cfg=CFG)
    train, _ = load_dataset_dir(str(out))
    sc = train[0]
    assert sc.features is not None  # dry-run 有 features
    feats = make_history_features(sc, t_hist=4, n_classes=6)
    assert feats.shape == (4, 6, 32, 32, 8)
    assert feats.dtype == np.float32

    # 无 features 时走 history_semantics one-hot
    sc.features = None  # 清掉特征，走 history_semantics one-hot 分支
    hist = np.zeros((4, 32, 32, 8), dtype=np.int16)
    hist[:, 5, 5, 2] = 9          # held-out trailer
    hist[0, 6, 6, 3] = 4          # known car
    hist[1, 7, 7, 4] = 0          # GO
    sc.meta["history_semantics"] = hist
    feats2 = make_history_features(sc, t_hist=4, n_classes=18)
    assert feats2.shape == (4, 18, 32, 32, 8)
    assert feats2[0, 9, 5, 5, 2] == 1.0 and feats2[0, 4, 6, 6, 3] == 1.0
    assert feats2[1, 0, 7, 7, 4] == 1.0
    assert feats2[0, 17, 0, 0, 0] == 0.0  # 默认 0=GO，非 free
    assert feats2[0, 0, 5, 5, 3] == 1.0   # 其余体素默认 0=GO
    # G1 判死实验：t_hist 小于已对齐历史帧数时裁剪取最后 t_hist 帧（不报错）
    feats3 = make_history_features(sc, t_hist=3, n_classes=18)
    assert feats3.shape == (3, 18, 32, 32, 8)
    assert feats3[0, 9, 5, 5, 2] == 1.0      # 裁剪后首帧 = hist[-3]（含 trailer 体素）
    # 历史帧不足 t_hist 时报错
    try:
        make_history_features(sc, t_hist=5, n_classes=18)
        raise AssertionError("应报 ValueError")
    except ValueError:
        pass


def test_missing_dir_raises():
    try:
        load_dataset_dir("/nonexistent/path/xyz")
        raise AssertionError("应报 FileNotFoundError")
    except FileNotFoundError:
        pass