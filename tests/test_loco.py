import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from uof.io.loco import make_loco_labels, FREE, BACKGROUND, KNOWN, UNKNOWN
from uof.io import occ3d_loader as ol


def test_four_state_mapping():
    sem = np.full((4, 4, 2), 17, dtype=np.int64)
    sem[0, 0, :] = 9
    sem[1, 0, :] = 0
    sem[2, 0, :] = 4
    sem[3, 0, :] = 11
    four, unk = make_loco_labels(sem, held_out=9)
    assert four[0, 0, 0] == UNKNOWN and four[1, 0, 0] == UNKNOWN
    assert four[2, 0, 0] == KNOWN
    assert four[3, 0, 0] == BACKGROUND
    assert four[0, 1, 0] == FREE
    assert unk[0, 0, 0] and unk[1, 0, 0]
    assert not unk[2, 0, 0] and not unk[3, 0, 0] and not unk[0, 1, 0]


def test_held_out_go_only():
    sem = np.full((3, 3, 3), 17, dtype=np.int64)
    sem[1, 1, 1] = 0
    four, unk = make_loco_labels(sem, held_out=0)
    assert four[1, 1, 1] == UNKNOWN and unk[1, 1, 1]
    assert four[0, 0, 0] == FREE and not unk[0, 0, 0]


def test_all_held_out_candidates():
    for h in ol.LOCO_HELD_OUT_CANDIDATES:
        sem = np.full((2, 2, 2), 17, dtype=np.int64)
        sem[0, 0, 0] = h
        four, unk = make_loco_labels(sem, held_out=h)
        assert four[0, 0, 0] == UNKNOWN and unk[0, 0, 0]


def test_cc_connectivity_three_components():
    from uof.io.cc import label_components
    m = np.zeros((6, 6, 6), dtype=bool)
    m[0, 0, 0] = True      # 孤点（与面块相距 (2,2,2)，非 26 邻域，独立分量）
    m[2:4, 2:4, 2] = True  # 面块 4 体素
    m[5, 5, :] = True      # 柱 6 体素
    lab = label_components(m)
    uniq = np.unique(lab[lab > 0])
    assert len(uniq) == 3
    assert set(uniq.tolist()) == {1, 2, 3}


def test_cc_no_bridge_through_background():
    from uof.io.cc import label_components
    m = np.zeros((5, 5, 5), dtype=bool)
    m[2, 1, 2] = True
    m[2, 3, 2] = True     # 间隔一个背景体素（间距 2），26 邻域不可连通
    lab = label_components(m)
    assert len(np.unique(lab[lab > 0])) == 2
