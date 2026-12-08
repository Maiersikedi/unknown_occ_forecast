import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from uof.io.synthetic import make_synthetic_scene
from uof.io import loco


def test_deterministic():
    a = make_synthetic_scene(seed=7)
    b = make_synthetic_scene(seed=7)
    assert np.array_equal(a.semantics, b.semantics)
    assert np.array_equal(a.unknown_gt, b.unknown_gt)
    assert np.array_equal(a.features, b.features)


def test_different_seed_differs():
    a = make_synthetic_scene(seed=1)
    b = make_synthetic_scene(seed=2)
    assert not np.array_equal(a.features, b.features)  # 噪声通道不同


def test_composition():
    sc = make_synthetic_scene(seed=0)
    X, Y, Z = 32, 32, 8
    assert sc.semantics.shape == (X, Y, Z)
    assert sc.mask_camera.dtype == bool and sc.mask_camera.all()
    assert sc.unknown_gt.sum() > 0                 # 有未知
    assert (sc.semantics == 9).sum() > 0           # held-out trailer 存在
    assert (sc.semantics == 0).sum() > 0           # GO 存在
    assert (sc.semantics == 4).sum() > 0           # known car
    assert sc.features.shape == (sc.meta["T"], sc.meta["C"], X, Y, Z)
    assert sc.future_unknown_gt is not None and len(sc.future_unknown_gt) == sc.meta["T_fut"]
    assert sc.ego_poses.shape == (sc.meta["T"] + sc.meta["T_fut"], 7)


def test_future_motion_plausible():
    # trailer A 直行：未来第 1 帧比 t=0 的 x 更大
    sc = make_synthetic_scene(seed=0)
    fut0 = sc.future_unknown_gt[0]
    # 取 t=0 unknown 体素的中心列
    t0 = sc.unknown_gt
    idx_t0 = np.argwhere(t0 & (sc.semantics == 9))
    idx_f0 = np.argwhere(fut0 & (sc.semantics == 9))
    if len(idx_t0) and len(idx_f0):
        xm0 = idx_t0[:, 0].mean()
        xmf = idx_f0[:, 0].mean()
        assert xmf > xm0 - 1e-6  # +x 方向前进


def test_unknown_gt_equals_loco():
    sc = make_synthetic_scene(seed=0)
    four, unk = loco.make_loco_labels(sc.semantics, sc.meta["held_out_class"])
    assert np.array_equal(unk, sc.unknown_gt)
    assert (four == loco.UNKNOWN).sum() == sc.unknown_gt.sum()
