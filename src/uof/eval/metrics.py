"""UOF 评测指标：未知占据 IoU/Recall/Precision、分层报告、时序一致性、Chamfer、覆盖/多样性。

契约 §4（eval/metrics.py）。全部纯 numpy 实现，禁止 scipy。
四态标签（io/loco.py 口径）：0=free, 1=background, 2=known_thing, 3=unknown_thing。
所有函数要求输入为 numpy 数组（体素网格维度 (X,Y,Z)），本文件不做形状强校验，
但会将输入尽量转换为 numpy 数组（bool/int 语义一致）。
"""

from __future__ import annotations

import numpy as np

_UNKNOWN = 3  # 四态标签中 unknown_thing 的定义，见契约 §1


def unknown_iou(pred4, gt4):
    """四态网格上的未知占据 IoU / Recall / Precision（契约 §4）。

    Args:
        pred4: np.ndarray (X,Y,Z)，四态 int，未知=3。
        gt4:   np.ndarray (X,Y,Z)，四态 int，未知=3。

    Returns:
        (iou, recall, precision) 三个 float：
          TP=(pred==3)&(gt==3), FP=(pred==3)&(gt!=3), FN=(pred!=3)&(gt==3)
          iou       = TP / (TP+FP+FN)
          recall    = TP / (TP+FN)
          precision = TP / (TP+FP)
        空分母约定（docstring 必读）：
          union==0（TP+FP+FN==0）→ iou=1.0     （预测与 GT 都没有未知，视为完全一致）
          TP+FN==0（GT 无未知）→ recall=1.0     （没有可召回的正样本，视为全召回）
          TP+FP==0（预测无未知）→ precision=1.0 （没有预测正样本，视为全精确）
    """
    pred4 = np.asarray(pred4)
    gt4 = np.asarray(gt4)
    tp = np.count_nonzero((pred4 == _UNKNOWN) & (gt4 == _UNKNOWN))
    fp = np.count_nonzero((pred4 == _UNKNOWN) & (gt4 != _UNKNOWN))
    fn = np.count_nonzero((pred4 != _UNKNOWN) & (gt4 == _UNKNOWN))

    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 1.0
    pos_r = tp + fn
    recall = float(tp / pos_r) if pos_r > 0 else 1.0
    pos_p = tp + fp
    precision = float(tp / pos_p) if pos_p > 0 else 1.0
    return iou, recall, precision


def _as_horizon_arrays(data, horizons, name):
    """把 list / dict 输入归一化为按 ``horizons`` 顺序的 ``list[np.ndarray]``。

    接受：
    - 单个 (X,Y,Z) ndarray：视为对所有 horizon 广播的同一张图；
    - list/tuple：长度须等于 len(horizons)，按顺序对应；
    - dict：键为 horizon（int 或可 int() 的 str），缺任一 horizon 抛 KeyError。
    """
    if isinstance(data, np.ndarray) and data.ndim == 3:
        return [data] * len(horizons)
    if isinstance(data, dict):
        keys = {}
        for k, v in data.items():
            try:
                keys[int(k)] = np.asarray(v)
            except (TypeError, ValueError):
                keys[k] = np.asarray(v)
        out = []
        for h in horizons:
            if h not in keys:
                raise KeyError(f"{name} 缺少 horizon {h} 的输入")
            out.append(keys[h])
        return out
    arrs = [np.asarray(a) for a in data]
    if len(arrs) != len(horizons):
        raise ValueError(f"{name} 长度 {len(arrs)} != horizons 长度 {len(horizons)}")
    return arrs


def _range_labels(edges):
    """距离分箱的标签列表（含首尾开区间）。"""
    if not edges:
        return ["all"]
    labels = []
    for k in range(len(edges) + 1):
        if k == 0:
            labels.append(f"d<{edges[0]:g}")
        elif k == len(edges):
            labels.append(f"d>={edges[-1]:g}")
        else:
            labels.append(f"{edges[k-1]:g}<=d<{edges[k]:g}")
    return labels


def _occ_labels(edges):
    """可见性比例分箱的标签列表（含首尾开区间）。"""
    if not edges:
        return ["any"]
    labels = []
    for k in range(len(edges) + 1):
        if k == 0:
            labels.append(f"v<{edges[0]:g}")
        elif k == len(edges):
            labels.append(f"v>={edges[-1]:g}")
        else:
            labels.append(f"{edges[k-1]:g}<=v<{edges[k]:g}")
    return labels


def _bin_index(values, edges):
    """values -> 分箱下标。返回与 values 同形状的 int；``edges`` 为空时全 0。"""
    if not edges:
        return np.zeros(np.asarray(values).shape, dtype=np.intp)
    return np.searchsorted(np.asarray(edges, dtype=np.float64),
                           np.asarray(values, dtype=np.float64), side="right")


def stratified_report(preds, gts, horizons, bins=None, vis=None, grid_cfg=None):
    """按 horizon × 距离 × 遮挡分层的 unknown recall/iou/precision 报告（契约 §4）。

    Args:
        preds:    list[四态 (X,Y,Z)]（按 horizon 顺序）或 dict{horizon: 四态 (X,Y,Z)}
                  或单个 (X,Y,Z) 数组（广播到所有 horizon）；未知=3。
        gts:      同上，GT 四态。
        horizons: list[int]，预测时域（如未来 t+1..t+T_fut）。
        bins:     dict，分箱配置（缺省键取默认值）：
            - range_edges: list[float]，如 [10,20,40]，体素中心到原点（xy 平面）距离分箱边（米）；
              缺省 None → 距离维度不分区（单一 "all"）。
            - occ_edges:   list[float]，如 [0.5]，可见性比例 [0,1] 的分箱边；
              缺省 [0.5]。若 ``vis`` 为 None，遮挡维度坍缩为单一 "any"。
        vis:      None | (X,Y,Z) float [0,1] | 与 preds 同构的 list/dict。
            每体素的可见性比例（如 mask_camera 平滑比/可见帧占比），用于遮挡分箱；
            None 表示不提供可见性信息 → 一律按 "any" 处理。
        grid_cfg: dict，体素→米 的距离换算（缺省 voxel_size=1, origin=(0,0,0), dist='xy'）：
            - voxel_size: float | (3,) 每轴体素大小；
            - origin:     (3,) 网格最小角的世界坐标（SceneData.meta.range_cfg 的下界）；
            - dist:       'xy'（Ego 平面距离，默认）| '3d'（欧氏）。
            体素中心世界坐标 = origin + (index+0.5)*voxel_size。

    Returns:
        dict：
            horizons:  list[int]
            bins:      {"range": [标签...], "occlusion": [标签...]}
            per_bin:   dict[horizon(str)][range_bin][occ_bin] ->
                       {"unknown_recall","unknown_iou","unknown_precision",
                        "gt_unknown","pred_unknown","n_voxels"}；空格子为 None。
            pooled:    {"unknown_recall","unknown_iou","unknown_precision"}
                       跨全部 horizon×格子体素合并后直接聚合（整体指标）。
            argc:      契约要求的"聚合"条目 —— 与 pooled 相同（全量聚合）。

        所有 metric 的未知=类别 3；空分母约定与 :func:`unknown_iou` 一致。
        分层逻辑与 unknown_iou 共用同一 TP/FP/FN 口径，cli/eval.py 可直接复用。
    """
    horizons = list(horizons)
    preds_a = _as_horizon_arrays(preds, horizons, "preds")
    gts_a = _as_horizon_arrays(gts, horizons, "gts")
    for h, (p, g) in enumerate(zip(preds_a, gts_a)):
        if p.shape != g.shape:
            raise ValueError(f"horizon {horizons[h]} pred/gts 形状不一致: {p.shape} vs {g.shape}")

    bins = dict(bins or {})
    range_edges = list(bins["range_edges"]) if bins.get("range_edges") else []
    occ_edges = list(bins.get("occ_edges", [0.5])) if vis is not None else []
    range_labels = _range_labels(range_edges)
    occ_labels = _occ_labels(occ_edges)

    # ---- 距离网格（与 horizon 无关） ----
    shape = preds_a[0].shape
    grid_cfg = dict(grid_cfg or {})
    vs = np.asarray(grid_cfg.get("voxel_size", 1.0), dtype=np.float64)
    if vs.ndim == 0:
        vs = np.full(3, float(vs))
    origin = np.asarray(grid_cfg.get("origin", (0.0, 0.0, 0.0)), dtype=np.float64)
    dist_kind = grid_cfg.get("dist", "xy")
    idxs = [np.arange(s, dtype=np.float64) + 0.5 for s in shape]  # 体素中心偏移
    centers = np.stack(np.meshgrid(*idxs, indexing="ij"), axis=-1)  # (X,Y,Z,3)
    centers = centers * vs + origin
    if dist_kind == "xy":
        dist_map = np.sqrt(centers[..., 0] ** 2 + centers[..., 1] ** 2)  # (X,Y,Z)
    elif dist_kind == "3d":
        dist_map = np.linalg.norm(centers, axis=-1)
    else:
        raise ValueError(f"dist 只能是 'xy'|'3d'，got {dist_kind}")
    range_idx = _bin_index(dist_map, range_edges)  # (X,Y,Z) int

    # ---- 可见性（按 horizon，可能与预测同构） ----
    if vis is None:
        vis_list = [None] * len(horizons)
    else:
        vis_list = _as_horizon_arrays(vis, horizons, "vis")
    occ_idx_list = []
    for v in vis_list:
        if v is None:
            occ_idx_list.append(None)
        else:
            occ_idx_list.append(_bin_index(np.asarray(v, dtype=np.float64), occ_edges))

    # ---- 逐 horizon × 距离 × 遮挡统计 ----
    per_bin = {}
    pooled = {"tp": 0, "fp": 0, "fn": 0}
    for h, hname in enumerate(horizons):
        pred_h, gt_h = preds_a[h], gts_a[h]
        occ_idx = occ_idx_list[h]
        ph = per_bin.setdefault(str(hname), {})
        for r in range(len(range_labels)):
            rmask = range_idx == r  # (X,Y,Z) bool
            ro = ph.setdefault(range_labels[r], {})
            for o in range(len(occ_labels)):
                mask = rmask if occ_idx is None else rmask & (occ_idx == o)
                n_vox = int(np.count_nonzero(mask))
                if n_vox == 0:
                    ro[occ_labels[o]] = None
                    continue
                tp = int(np.count_nonzero((pred_h == _UNKNOWN) & (gt_h == _UNKNOWN) & mask))
                fp = int(np.count_nonzero((pred_h == _UNKNOWN) & (gt_h != _UNKNOWN) & mask))
                fn = int(np.count_nonzero((pred_h != _UNKNOWN) & (gt_h == _UNKNOWN) & mask))
                pooled["tp"] += tp
                pooled["fp"] += fp
                pooled["fn"] += fn
                iou, rec, prec = _confusion_to_metrics(tp, fp, fn)
                ro[occ_labels[o]] = {
                    "unknown_recall": rec,
                    "unknown_iou": iou,
                    "unknown_precision": prec,
                    "gt_unknown": tp + fn,
                    "pred_unknown": tp + fp,
                    "n_voxels": n_vox,
                }

    iou_p, rec_p, prec_p = _confusion_to_metrics(pooled["tp"], pooled["fp"], pooled["fn"])
    return {
        "horizons": horizons,
        "bins": {"range": range_labels, "occlusion": occ_labels},
        "per_bin": per_bin,
        "pooled": {
            "unknown_recall": rec_p,
            "unknown_iou": iou_p,
            "unknown_precision": prec_p,
        },
        "argc": {
            "unknown_recall": rec_p,
            "unknown_iou": iou_p,
            "unknown_precision": prec_p,
        },
    }


def _confusion_to_metrics(tp, fp, fn):
    """TP/FP/FN -> (iou, recall, precision)，空分母约定同 :func:`unknown_iou`。"""
    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 1.0
    pos_r = tp + fn
    recall = float(tp / pos_r) if pos_r > 0 else 1.0
    pos_p = tp + fp
    precision = float(tp / pos_p) if pos_p > 0 else 1.0
    return iou, recall, precision


def temporal_consistency(pred_occ_seq):
    """相邻预测时域（horizon）的一致性：相邻两帧占据集合的 IoU 均值（契约 §4）。

    Args:
        pred_occ_seq: np.ndarray bool (H,X,Y,Z)，H 个未来时域的占据预测。

    Returns:
        float：TSC = (1/(H-1)) * Σ_{i=0}^{H-2}  |A_i ∩ A_{i+1}| / |A_i ∪ A_{i+1}|
        （A_i 为第 i 帧占据体素集合；两帧均为空时该对 IoU 记为 1.0 —— 都无占据视为一致）。
        H < 2 时返回 1.0（不存在相邻对，视为完全一致）。
    """
    seq = np.asarray(pred_occ_seq, dtype=bool)
    if seq.ndim != 4:
        raise ValueError(f"pred_occ_seq 应为 (H,X,Y,Z)，got {seq.shape}")
    h = seq.shape[0]
    if h < 2:
        return 1.0
    ious = np.empty(h - 1, dtype=np.float64)
    for t in range(h - 1):
        inter = np.count_nonzero(seq[t] & seq[t + 1])
        union = np.count_nonzero(seq[t] | seq[t + 1])
        ious[t] = float(inter / union) if union > 0 else 1.0
    return float(np.mean(ious))


def chamfer_d(pred_sparse, gt_sparse):
    """稀疏点集的对称 Chamfer 距离（契约 §4，纯 numpy，小样本）。

    Args:
        pred_sparse: np.ndarray (N,3)，预测点（米或体素坐标）。
        gt_sparse:   np.ndarray (M,3)，GT 点。

    Returns:
        float：CD = 0.5 * ( (1/N) Σ_{p∈P} min_{g∈G} ||p-g||₂
                          + (1/M) Σ_{g∈G} min_{p∈P} ||p-g||₂ )。
        任一集合为空时返回 float('inf')（单向均值无定义）。
    """
    p = np.asarray(pred_sparse, dtype=np.float64).reshape(-1, 3)
    g = np.asarray(gt_sparse, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] == 0 or g.shape[0] == 0:
        return float("inf")
    # (N,1,3)-(1,M,3) -> (N,M) 欧氏距离（小样本，禁止 scipy 的 cKDTree）
    d2 = ((p[:, None, :] - g[None, :, :]) ** 2).sum(axis=-1)  # (N,M)
    d_pg = np.sqrt(d2.min(axis=1)).mean()  # 每个预测点到最近 GT
    d_gp = np.sqrt(d2.min(axis=0)).mean()  # 每个 GT 点到最近预测
    return float(0.5 * (d_pg + d_gp))


def coverage_diversity(samples, gt):
    """生成样本的覆盖度与多样性（契约 §4）。

    Args:
        samples: np.ndarray bool (K,X,Y,Z)，K 个生成样本。
        gt:      np.ndarray bool (X,Y,Z)，GT 占据。

    Returns:
        dict{cov, div}：
          cov = | (∪_k samples_k) ∩ gt | / |gt|     —— 并集样本覆盖 GT 的比例，
                GT 为空时定义为 1.0（无需覆盖即视为完整）。
          div = 1 - (2/(K(K-1))) Σ_{i<j}  |s_i ∩ s_j| / |s_i ∪ s_j|   ——
                样本两两 IoU 均值的补，越高表示样本间越多样（两两重叠越少）。
                样本对 i,j 均为空时该对 IoU 记为 1.0（两个全空样本完全一致 → 贡献低多样性）；
                K<2 时无样本对，div=1.0。
    """
    s = np.asarray(samples, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if s.ndim != 4:
        raise ValueError(f"samples 应为 (K,X,Y,Z)，got {s.shape}")
    k = s.shape[0]

    gt_n = int(np.count_nonzero(g))
    union = np.any(s, axis=0)  # (X,Y,Z)
    cov = float(np.count_nonzero(union & g) / gt_n) if gt_n > 0 else 1.0

    if k < 2:
        div = 1.0
    else:
        flat = s.reshape(k, -1)
        iou_sum = 0.0
        n_pairs = 0
        for i in range(k):
            for j in range(i + 1, k):
                inter = np.count_nonzero(flat[i] & flat[j])
                union_ij = np.count_nonzero(flat[i] | flat[j])
                iou_sum += float(inter / union_ij) if union_ij > 0 else 1.0
                n_pairs += 1
        div = float(1.0 - iou_sum / n_pairs)
    return {"cov": cov, "div": div}