"""io.pose 体素场 ego 对齐测试（t0-ego 统一）。"""
import sys
import pathlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from uof.io.pose import align_grid_to_frame, quat_to_rotmat  # noqa: E402

ID = (np.zeros(3, dtype=np.float64), [1.0, 0.0, 0.0, 0.0])
CFG = {"grid_size": (20, 10, 10), "voxel_size": 0.2, "origin": (-1.0, -1.0, -1.0)}


def test_identity_noop():
    sem = np.zeros((20, 10, 10), dtype=np.int64)
    sem[8, 5, 2] = 3
    out = align_grid_to_frame(sem, ID, ID, CFG, fill=17)
    assert out[8, 5, 2] == 3 and out.sum() == 3


def test_translation_shift():
    # 源帧位姿沿 x 平移 +1m（R 恒等）：同一世界点在源帧坐标 = 世界 − 1m
    # 源帧 (8,5,2) -> 世界 x = -1 + 8.5*0.2 = 0.7 -> t0-ego x = 0.7 -> 索引 13
    sem = np.zeros((20, 10, 10), dtype=np.int64)
    sem[8, 5, 2] = 3
    pose_src = (np.array([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])
    out = align_grid_to_frame(sem, pose_src, ID, CFG, fill=17)
    assert out[13, 5, 2] == 3
    assert out[8, 5, 2] == 0  # index8 center=0.7 -> srcX=-0.3 -> 读 src[3]=0（有效，非 fill）


def test_fill_outside():
    # 让 t0 网格左缘映射到源帧网格外 -> fill=17
    sem = np.zeros((10, 10, 10), dtype=np.int64)
    pose_src = (np.array([-5.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])  # 源帧原点在 world x=-5
    out = align_grid_to_frame(sem, pose_src, ID, CFG, fill=17)
    # 源网格仅 (10,10,10)（±1m）：t0 左缘体素 world x=-0.9 -> srcX=-0.9+5=4.1
    # -> 源帧索引 floor((4.1+1)/0.2)=25 越界 -> fill=17
    assert out[0, 5, 5] == 17
    # 反方向：pose_src x=+6 -> t0 最左体素映射到源帧 x=-6.9 -> 网格外
    pose_src2 = (np.array([6.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0])
    out2 = align_grid_to_frame(np.zeros((10, 10, 10), dtype=np.int64), pose_src2, ID, CFG, fill=17)
    assert out2[0, 5, 5] == 17


def test_rotation_quat_ok():
    r = quat_to_rotmat([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(r, np.eye(3))
    r90 = quat_to_rotmat([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    # [cos45,0,0,sin45] = 绕 z 轴 +90°：(1,0,0) -> (0,1,0)
    assert np.allclose(r90 @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)