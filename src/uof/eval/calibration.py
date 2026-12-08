"""UOF 校准评测：按感知不确定性分箱的二分类 NLL 与 ECE（契约 §4，纯 numpy）。

NLL   = mean_i  -log p_i(y_i)          （二分类对数损失，softmax/概率输出 (N,2)）
ECE   = Σ_b (n_b/N) * |conf_b - acc_b| （按 bins_by —— 感知不确定性 —— 分箱的置信度-准确率差）

可靠性曲线数据（bins）可直接用于画图或表格；cli/eval.py 直接复用。
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12  # log 数值保护，禁止 log(0)


def nll_ecal(probs, labels, bins_by, n_bins=10):
    """按感知不确定性分箱的二分类 NLL / ECE / 可靠性曲线（契约 §4）。

    Args:
        probs:   np.ndarray float (N,2)，两类的预测概率（行和为 1 的要求不做强校验）。
        labels:  np.ndarray bool (N,)，GT 类别（False→第 0 类，True→第 1 类）。
        bins_by: np.ndarray float (N,)，分箱依据（感知不确定性感知值，如 PercepUncertainty
                 的 sigmoid 输出 ∈(0,1)，越高表示模型越不确定）。用于 ECE 分箱。
        n_bins:  int，等宽分箱数，默认 10。箱边 = linspace(0, 1, n_bins+1)
                 （bins_by 会先 clip 到 [0,1]，越界值落在首/尾箱）。

    Returns:
        dict：
            nll:  float，二分类对数损失 = mean_i -log p_i(y_i)，p 被 clip 到 [EPS, 1-EPS]。
            ece:  float，Σ_b (n_b/N) |conf_b - acc_b|，其中
                  conf_b = bin b 内 max_k probs[i,k] 的均值（模型对预测类的平均置信度），
                  acc_b  = bin b 内 (argmax_k probs[i,k] == labels[i]) 的均值（平均准确率）。
            bins: list[(bin_lo, bin_hi, confidence, accuracy, count)]，长度 n_bins；
                  空箱 confidence/accuracy 为 0.0（不参与 ECE）。
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    bins_by = np.asarray(bins_by, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 2:
        raise ValueError(f"probs 应为 (N,2)，got {probs.shape}")
    if probs.shape[0] != labels.shape[0] or probs.shape[0] != bins_by.shape[0]:
        raise ValueError("probs/labels/bins_by 长度需一致")
    n = probs.shape[0]
    if n_bins < 1:
        raise ValueError("n_bins 需 >= 1")

    # ---- NLL ----
    y = labels.astype(np.intp)
    p_true = np.clip(probs[np.arange(n), y], _EPS, 1.0 - _EPS)
    nll = float(-np.mean(np.log(p_true)))

    # ---- 按 bins_by 等宽分箱（[0,1]，clip 到边） ----
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bb = np.clip(bins_by, edges[0], edges[-1])
    # searchsorted(..., side='right')-1：bb 恰为某边时归入其右侧箱，bb=1 → 最后箱
    b_idx = np.clip(np.searchsorted(edges, bb, side="right") - 1, 0, n_bins - 1)

    pred_cls = probs[:, 1] >= 0.5  # 二分类预测类别（bool）
    conf_all = np.max(probs, axis=1)  # 对预测类的置信度
    acc_all = (pred_cls == labels)

    ece = 0.0
    bins_out = []
    for b in range(n_bins):
        m = b_idx == b
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            conf = float(np.mean(conf_all[m]))
            acc = float(np.mean(acc_all[m]))
            ece += (cnt / n) * abs(conf - acc)
        else:
            conf = 0.0
            acc = 0.0
        bins_out.append((float(edges[b]), float(edges[b + 1]), conf, acc, cnt))

    return {"nll": nll, "ece": float(ece), "bins": bins_out}