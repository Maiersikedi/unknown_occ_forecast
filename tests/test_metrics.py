"""eval 模块自包含单元测试：内存构造已知答案的小数组，逐指标验证数值正确。

运行（项目根）：
    python3 -m pytest tests/test_metrics.py -q        # 系统 python3（需 numpy）
    .venv/bin/python -m pytest tests/test_metrics.py -q  # venv 就绪后亦可
"""

import os
import sys

import numpy as np
import pytest

# 使 src/ 下的 uof 包可直接被 pytest 导入（未安装时的 sys.path 引导）
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from uof.eval import (  # noqa: E402
    chamfer_d,
    coverage_diversity,
    nll_ecal,
    stratified_report,
    temporal_consistency,
    unknown_iou,
)


# ---------------------------------------------------------------------------
# unknown_iou
# ---------------------------------------------------------------------------

def test_unknown_iou_perfect():
    """完美预测 → iou=recall=precision=1。"""
    gt = np.array([[0, 0, 0], [0, 3, 3], [0, 0, 3]], dtype=np.int64)
    pred = gt.copy()
    iou, rec, prec = unknown_iou(pred, gt)
    assert iou == 1.0
    assert rec == 1.0
    assert prec == 1.0


def test_unknown_iou_all_missed():
    """全部漏检（GT 有未知、预测全 0）→ recall=0、iou=0；
    precision 无预测正样本 → 按 docstring 空分母约定为 1.0。"""
    gt = np.array([[0, 0], [3, 3]], dtype=np.int64)
    pred = np.zeros_like(gt)
    iou, rec, prec = unknown_iou(pred, gt)
    assert rec == 0.0
    assert iou == 0.0
    assert prec == 1.0


def test_unknown_iou_known_counts():
    """混合情况：TP=1, FP=1, FN=1 → iou=1/3, recall=0.5, precision=0.5。"""
    gt = np.array([[3, 3], [0, 0]], dtype=np.int64)   # 未知在 (0,0),(0,1)
    pred = np.array([[0, 3], [3, 0]], dtype=np.int64) # 预测在 (0,1),(1,0)
    iou, rec, prec = unknown_iou(pred, gt)
    assert iou == pytest.approx(1 / 3)
    assert rec == pytest.approx(0.5)
    assert prec == pytest.approx(0.5)


def test_unknown_iou_no_unknown_voxels():
    """双方都没有未知 → 空分母约定全部 1.0。"""
    arr = np.zeros((4, 4, 2), dtype=np.int64)
    iou, rec, prec = unknown_iou(arr, arr.copy())
    assert (iou, rec, prec) == (1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# stratified_report
# ---------------------------------------------------------------------------

def _small_fixture():
    """(3,3,1) 网格，grid_cfg: origin=(-2,-2,0), voxel_size=1, dist=xy。

    体素中心 = origin + (idx+0.5)*1：
      d(0,0)=sqrt(1.5^2+1.5^2)=2.12 >=1 ; d(1,1)=d(2,2)=0.71 <1
    每个 horizon 相同：
      gt:  未知 @ (0,0),(2,2)      → 近格(2,2) 1 个 GT，远格(0,0) 1 个 GT
      pred:未知 @ (0,0),(1,1)      → 近格(1,1) 1 个 FP，远格(0,0) 1 个 TP
    可见性 vis：仅 (1,1)=0.2（遮挡），其余 1.0。
    """
    gt = np.zeros((3, 3, 1), dtype=np.int64)
    gt[0, 0, 0] = 3
    gt[2, 2, 0] = 3
    pred = np.zeros_like(gt)
    pred[0, 0, 0] = 3
    pred[1, 1, 0] = 3
    vis = np.ones((3, 3, 1), dtype=np.float64)
    vis[1, 1, 0] = 0.2
    grid_cfg = {"origin": (-2.0, -2.0, 0.0), "voxel_size": 1.0, "dist": "xy"}
    return pred, gt, vis, grid_cfg


def test_stratified_report_cell_values():
    pred, gt, vis, grid_cfg = _small_fixture()
    r = stratified_report([pred, pred], [gt, gt], [1, 2],
                          bins={"range_edges": [1.0], "occ_edges": [0.5]},
                          vis=[vis, vis], grid_cfg=grid_cfg)

    assert r["bins"]["range"] == ["d<1", "d>=1"]
    assert r["bins"]["occlusion"] == ["v<0.5", "v>=0.5"]

    # 近格 + 遮挡（(1,1)）：pred=3 gt=0 → FP=1
    c = r["per_bin"]["1"]["d<1"]["v<0.5"]
    assert c["unknown_recall"] == 1.0      # GT 无未知（空分母约定）
    assert c["unknown_iou"] == 0.0
    assert c["unknown_precision"] == 0.0
    assert c["gt_unknown"] == 0
    assert c["pred_unknown"] == 1
    assert c["n_voxels"] == 1

    # 近格 + 可见（(2,2)）：gt=3 pred=0 → FN=1
    c = r["per_bin"]["1"]["d<1"]["v>=0.5"]
    assert c["unknown_recall"] == 0.0
    assert c["unknown_iou"] == 0.0
    assert c["unknown_precision"] == 1.0   # 预测无未知（空分母约定）
    assert c["gt_unknown"] == 1

    # 远格 + 可见（(0,0)）：TP=1
    c = r["per_bin"]["1"]["d>=1"]["v>=0.5"]
    assert c["unknown_recall"] == 1.0
    assert c["unknown_iou"] == 1.0
    assert c["unknown_precision"] == 1.0


def test_stratified_report_pooled_and_argc():
    pred, gt, vis, grid_cfg = _small_fixture()
    r = stratified_report([pred, pred], [gt, gt], [1, 2],
                          bins={"range_edges": [1.0]},
                          vis=[vis, vis], grid_cfg=grid_cfg)
    # 两个 horizon 合并：每个 horizon TP=1,FP=1,FN=1 → 合计 TP=2,FP=2,FN=2
    assert r["pooled"]["unknown_iou"] == pytest.approx(2 / 6)
    assert r["pooled"]["unknown_recall"] == pytest.approx(0.5)
    assert r["pooled"]["unknown_precision"] == pytest.approx(0.5)
    # argc = pooled（聚合条目）
    assert r["argc"] == r["pooled"]
    # 与未知体素整体口径一致（unknown_iou 对两 horizon 串接）
    all_pred = np.concatenate([pred.reshape(-1), pred.reshape(-1)])
    all_gt = np.concatenate([gt.reshape(-1), gt.reshape(-1)])
    iou, rec, prec = unknown_iou(all_pred, all_gt)
    assert r["argc"]["unknown_iou"] == pytest.approx(iou)
    assert r["argc"]["unknown_recall"] == pytest.approx(rec)
    assert r["argc"]["unknown_precision"] == pytest.approx(prec)


def test_stratified_report_input_forms():
    """dict 输入按键重排 + 单个 3D 数组广播。"""
    pred, gt, vis, grid_cfg = _small_fixture()
    r1 = stratified_report({2: pred, 1: pred}, {2: gt, 1: gt}, [1, 2],
                           bins={"range_edges": [1.0]}, grid_cfg=grid_cfg)
    r2 = stratified_report(pred, gt, [1, 2], bins={"range_edges": [1.0]},
                           grid_cfg=grid_cfg)
    # 无 vis → 遮挡维度坍缩为 any；d<1 共 4 个体素 (1,1),(1,2),(2,1),(2,2),2)
    assert r1["bins"]["occlusion"] == ["any"]
    assert r1["per_bin"]["1"]["d<1"]["any"]["n_voxels"] == 4
    assert r2["pooled"] == r1["pooled"]
    # 单图广播：两个 horizon 结果一致
    assert r2["per_bin"]["1"]["d<1"]["any"] == r2["per_bin"]["2"]["d<1"]["any"]


def test_stratified_report_errors():
    pred, gt, vis, grid_cfg = _small_fixture()
    with pytest.raises(ValueError):
        stratified_report([pred], [gt, gt], [1, 2], grid_cfg=grid_cfg)
    with pytest.raises(KeyError):
        stratified_report({1: pred}, {1: gt}, [1, 2], grid_cfg=grid_cfg)
    bad = np.zeros((2, 2, 2), dtype=np.int64)  # 形状与 pred/gt 不一致
    with pytest.raises(ValueError):
        stratified_report([pred, bad], [gt, gt], [1, 2], grid_cfg=grid_cfg)


# ---------------------------------------------------------------------------
# temporal_consistency
# ---------------------------------------------------------------------------

def test_temporal_consistency_known_ious():
    """三帧：IoU(0,1)=2/3，IoU(1,2)=1 → TSC=(2/3+1)/2=5/6。"""
    H, X, Y, Z = 3, 4, 4, 1
    seq = np.zeros((H, X, Y, Z), dtype=bool)
    seq[0, 0, 0, 0] = seq[0, 0, 1, 0] = True            # {(0,0),(0,1)}
    seq[1] = seq[0] | seq[1]
    seq[1, 1, 0, 0] = True                              # +{(1,0)} → inter=2,union=3
    seq[2] = seq[1].copy()                              # 与帧1相同 → iou=1
    assert temporal_consistency(seq) == pytest.approx((2 / 3 + 1.0) / 2)


def test_temporal_consistency_empty_and_single():
    H, X, Y, Z = 2, 4, 4, 1
    assert temporal_consistency(np.zeros((H, X, Y, Z), dtype=bool)) == 1.0
    assert temporal_consistency(np.zeros((1, X, Y, Z), dtype=bool)) == 1.0


# ---------------------------------------------------------------------------
# chamfer_d
# ---------------------------------------------------------------------------

def test_chamfer_d_known_distances():
    """pred={(0,0,0)}，gt={(3,0,0),(0,4,0)}：
    pred→gt: min(3,4)=3；gt→pred: 3 和 4 → 均值 3.5；CD=(3+3.5)/2=3.25。"""
    pred = np.array([[0.0, 0.0, 0.0]])
    gt = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    assert chamfer_d(pred, gt) == pytest.approx(3.25)


def test_chamfer_d_empty():
    assert chamfer_d(np.zeros((0, 3)), np.zeros((3, 3))) == float("inf")
    assert chamfer_d(np.zeros((3, 3)), np.zeros((0, 3))) == float("inf")


# ---------------------------------------------------------------------------
# coverage_diversity
# ---------------------------------------------------------------------------

def test_coverage_diversity_known():
    """s0={(0,0),(2,2)}，s1={(0,0)}，gt={(0,0),(1,1)}：
    cov=|{(0,0)}|/2=0.5；IoU(s0,s1)=|{(0,0)}|/|{(0,0),(2,2)}|=0.5 → div=0.5。"""
    grid = np.zeros((3, 3, 1), dtype=bool)
    s0 = grid.copy(); s0[0, 0, 0] = True; s0[2, 2, 0] = True
    s1 = grid.copy(); s1[0, 0, 0] = True
    gt = grid.copy(); gt[0, 0, 0] = True; gt[1, 1, 0] = True
    out = coverage_diversity(np.stack([s0, s1]), gt)
    assert out["cov"] == pytest.approx(0.5)
    assert out["div"] == pytest.approx(0.5)


def test_coverage_diversity_single_sample_and_empty_gt():
    grid = np.zeros((3, 3, 1), dtype=bool)
    s0 = grid.copy(); s0[0, 0, 0] = True
    gt = grid.copy(); gt[0, 0, 0] = True
    # K=1：无样本对 → div=1.0
    assert coverage_diversity(np.stack([s0]), gt)["div"] == 1.0
    # GT 为空：cov=1.0（空分母约定）
    assert coverage_diversity(np.stack([s0, s0]), grid.copy())["cov"] == 1.0


# ---------------------------------------------------------------------------
# nll_ecal
# ---------------------------------------------------------------------------

def test_nll_ecal_calibrated():
    """完美校准：conf=0.9 的 100 个样本中 90 个真阳 → acc=0.9，ECE=0。

    NLL = -(90*log(0.9) + 10*log(0.1))/100 ≈ 0.32508。
    """
    n = 100
    probs = np.empty((n, 2))
    probs[:, 0] = 0.1
    probs[:, 1] = 0.9
    labels = np.zeros(n, dtype=bool)
    labels[:90] = True
    bins_by = np.full(n, 0.5)  # 恒定 uncertainty → 全部落在同一箱，acc=0.9=conf
    out = nll_ecal(probs, labels, bins_by, n_bins=10)
    expected_nll = -(90 * np.log(0.9) + 10 * np.log(0.1)) / n
    assert out["nll"] == pytest.approx(expected_nll)
    assert out["ece"] == pytest.approx(0.0, abs=1e-12)
    assert len(out["bins"]) == 10
    assert sum(b[4] for b in out["bins"]) == n


def test_nll_ecal_miscalibrated_and_monotonic():
    """去校准：conf=0.9 但 acc=0.5 → ECE=0.4 > 校准组的 ECE。"""
    n = 100
    probs = np.zeros((n, 2))
    probs[:, 0] = 0.1
    probs[:, 1] = 0.9
    labels = np.zeros(n, dtype=bool)
    labels[:50] = True  # 随机猜测的正确率 0.5
    bins_by = np.full(n, 0.5)  # 恒定 uncertainty → 同一箱：conf=0.9, acc=0.5
    mis = nll_ecal(probs, labels, bins_by, n_bins=10)
    assert mis["ece"] == pytest.approx(0.4)

    # 单调性：真正校准的数据 ECE=0（conf=0.9 且 acc=0.9，如下构造），应显著小于去校准组
    n_cal = 100
    probs_cal = np.empty((n_cal, 2))
    probs_cal[:, 0] = 0.1
    probs_cal[:, 1] = 0.9
    labels_cal = np.zeros(n_cal, dtype=bool)
    labels_cal[:90] = True   # acc = 0.9 = conf
    bins_by_cal = np.full(n_cal, 0.5)
    cal = nll_ecal(probs_cal, labels_cal, bins_by_cal, n_bins=10)
    assert cal["ece"] == pytest.approx(0.0, abs=1e-12)
    assert cal["ece"] < mis["ece"]
    assert mis["nll"] > cal["nll"]


def test_nll_ecal_perfect_probabilities():
    """确定性样本：probs=[[1,0],[0,1]] → NLL=0，ECE=0，bin 汇总正确。"""
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array([False, True])
    bins_by = np.array([0.1, 0.9])
    out = nll_ecal(probs, labels, bins_by, n_bins=10)
    assert out["nll"] == pytest.approx(0.0, abs=1e-9)
    assert out["ece"] == pytest.approx(0.0, abs=1e-9)
    assert len(out["bins"]) == 10
    # (bin_lo, bin_hi, confidence, accuracy, count) 结构
    for b in out["bins"]:
        assert len(b) == 5
        assert b[0] < b[1]
        assert int(b[4]) >= 0


def test_nll_ecal_input_errors():
    with pytest.raises(ValueError):
        nll_ecal(np.zeros((3, 3)), np.zeros(3, dtype=bool), np.zeros(3))
    with pytest.raises(ValueError):
        nll_ecal(np.zeros((3, 2)), np.zeros(4, dtype=bool), np.zeros(4))
    with pytest.raises(ValueError):
        nll_ecal(np.zeros((3, 2)), np.zeros(3, dtype=bool), np.zeros(3), n_bins=0)