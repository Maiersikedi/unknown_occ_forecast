"""数据集产物 <-> SceneData 往返测试：保证 M3/M4 训练侧可直接消费。"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uof.cli.dataset as ds  # noqa: E402
from uof.io.scene import SceneData  # noqa: E402
from uof.io.synthetic import make_synthetic_scene  # noqa: E402

CFG = {"grid_size": (32, 32, 8), "voxel_size": 0.2, "origin": (-3.2, -3.2, -0.8),
       "T": 4, "T_fut": 4, "C": 6, "held_out": 9}


def test_dryrun_files_loadable(tmp_path):
    out = tmp_path / "d"
    ds.run_dry(out, n_scenes=2, held_out=9, cfg=CFG)
    f = out / "scene_000.npz"
    assert f.exists()
    d = np.load(f)
    sc = SceneData(
        semantics=d["semantics"].astype(np.int64),
        mask_camera=d["mask_camera"].astype(bool),
        unknown_gt=d["unknown_gt"].astype(bool),
        future_unknown_gt=[g.astype(bool) for g in d["future_unknown_gt"]],
        features=d["features"],
        ego_poses=d["ego_poses"],
    )
    assert sc.semantics.shape == (32, 32, 8)
    assert sc.unknown_gt.sum() > 0
    assert len(sc.future_unknown_gt) == CFG["T_fut"]
    # 与直接夹具产物一致（确定性保证）
    ref = make_synthetic_scene(seed=0)
    assert np.array_equal(sc.semantics, ref.semantics)
    assert np.array_equal(sc.unknown_gt, ref.unknown_gt)
    assert np.array_equal(sc.features, ref.features)
    # future 真值逐帧一致
    for a, b in zip(sc.future_unknown_gt, ref.future_unknown_gt):
        assert np.array_equal(a, b)


def test_manifest_and_card(tmp_path):
    out = tmp_path / "d2"
    ds.run_dry(out, n_scenes=2, held_out=9, cfg=CFG)
    assert (out / "manifest.json").exists()
    card = (out / "dataset_card.md").read_text(encoding="utf-8")
    assert "unknown_frac" in card or "unknown@t0" in card
    import json
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["n_scenes"] == 2
    assert m["meta"]["held_out"] == "trailer"  # OCC3D_CLASSES[9]