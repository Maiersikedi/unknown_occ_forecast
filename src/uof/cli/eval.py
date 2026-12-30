"""uof.cli.eval —— 评测入口（契约 §4）与评测主函数（cli.smoke 复用）。

用法：
    python -m uof.cli.eval --config configs/smoke.yaml --checkpoint results/<run_id>/model.pt
产出：results/<run_id>/eval.json（逐 horizon 指标 / 分层报告 / 时序一致性 /
覆盖-多样性 / NLL-ECE）。

评测链路（每 scene）：
    perceive（perception 前向 + 区域提取）-> 对 k=1..T_fut 逐 horizon 采样
    （euler_sample 主干单样本，K≥3 时 sample_topk 多样性采样）-> Decoder ->
    sigmoid -> 阈值 0.5 -> pred_occ（T_fut,X,Y,Z）bool，再套 eval 模块现成指标。

pred4 构造（v0 口径，README 已声明）：pred4 = UnknownHead 四态 argmax，
"类别 3 区域替换为 pred_occ 接管"，即 unknown_voxels = (argmax==3) ∪ pred_occ。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

# 源码树直跑兜底
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from uof.eval import (  # noqa: E402
    coverage_diversity,
    nll_ecal,
    stratified_report,
    temporal_consistency,
    unknown_iou,
)
from uof.io.loco import UNKNOWN  # noqa: E402
from uof.forecast import euler_sample, sample_topk, uniform_z0  # noqa: E402
from uof.train import UOFTrainableModel  # noqa: E402
from uof.train.losses import make_horizon_cond  # noqa: E402
from uof.train.dataset import load_dataset_dir, make_history_features  # noqa: E402
from uof.cli.common import (  # noqa: E402
    build_dataset,
    load_config,
    scene_grid_cfg,
)


def _z0_fn(cfg: dict, device: torch.device):
    """CFM 起点先验（配 S1 配方）：z1_norm=True -> U(-1,1)（与 tanh 归一化 z1 配对），
    否则标准正态（基线）。返回 callable（给定 shape 产出 z0）。"""
    if bool(cfg.get("z1_norm", False)):
        return lambda shp: uniform_z0(shp, device=device)
    return lambda shp: torch.randn(shp, device=device)


def _rank01(x):
    """把数组转换为 [0,1] 秩（等频分箱依据）：秩保留序信息、对值域集中免疫。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n <= 1:
        return np.zeros_like(x)
    order = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64)
    return order / (n - 1)


def _nll_eval(combined_logits, prob_grid, gt_fut, percep_unc, n_bins=10,
              bins_mode="lin") -> dict:
    """未知占据二分类 NLL/ECE：bins_by = percep_unc 展平，取已知区（有限 logits 覆盖）。

    Args:
        combined_logits: np.float32 (X,Y,Z) | None，解码合并 logits（区域外 -inf）。
        prob_grid: np.float32 (X,Y,Z)，未知占据概率（无区域时为感知侧 p_unknown）。
        gt_fut: bool (X,Y,Z)，future_unknown_gt[k]。
        percep_unc: np.float32 (X,Y,Z)，感知不确定性（分箱依据）。
        n_bins: 分箱数。

    Returns:
        {"nll", "ece", "bins"}；无有效体素时 nll/ece=None。
    """
    # 统一转 numpy（combined_logits 可能是 torch tensor：np.isfinite 会派发回 torch
    # 产生 torch 张量，直接拿去索引 numpy 会得到错误的广播形状）
    if combined_logits is not None and hasattr(combined_logits, "detach"):
        combined_logits = combined_logits.detach().cpu().numpy()
    if hasattr(prob_grid, "detach"):
        prob_grid = prob_grid.detach().cpu().numpy()
    if hasattr(percep_unc, "detach"):
        percep_unc = percep_unc.detach().cpu().numpy()

    finite = np.asarray(
        np.isfinite(combined_logits)
        if combined_logits is not None
        else np.ones_like(prob_grid, dtype=bool),
        dtype=bool,
    )
    if not finite.any():
        finite = np.ones_like(prob_grid, dtype=bool)
    p = np.asarray(prob_grid)[finite].astype(np.float64)
    labels = np.asarray(gt_fut)[finite]
    bb = np.asarray(percep_unc)[finite]
    if str(bins_mode) == "rank":
        # G2 修复：unc 值域塌缩（99% <0.01）使等宽分箱退化为单箱；
        # 用秩（等频）分箱保留序信息（unc 与错误率 Spearman≈0.97）。
        bb = _rank01(bb)
    if p.size == 0:
        return {"nll": None, "ece": None, "bins": []}
    probs = np.stack([1.0 - p, p], axis=-1)  # (N,2)
    out = nll_ecal(probs, labels, bb, n_bins=n_bins)
    return {"nll": out["nll"], "ece": out["ece"], "bins": out["bins"]}


def evaluate_scene(model, sc, cfg, device) -> dict:
    """单 scene 全指标评测（torch.no_grad 由 evaluate() 统一包裹）。

    Returns:
        dict：scene_id / n_regions / per_horizon{k: {iou,recall,precision,cov,div,
        nll,ece,gt_unknown,pred_occ_unknown}} / tsc / stratified。
    """
    X, Y, Z = sc.semantics.shape
    d_latent = int(cfg["latent"])
    T_fut = int(cfg["T_fut"])
    K = max(1, int(cfg.get("eval_samples", 4)))
    flow_steps = int(cfg.get("flow_steps", 8))
    min_voxels = int(cfg.get("min_voxels", 8))
    horizons = list(range(1, T_fut + 1))

    per = model.perceive(
        sc, device, min_voxels=min_voxels,
        thresh=float(cfg.get("region_thresh", 0.5)),
        thresh_fallback=float(cfg.get("region_thresh_fallback", 0.3)),
    )
    n_regions = int(per["n_regions"])
    crops = per["crops"]
    argmax4 = per["logits4"].detach().cpu().numpy().argmax(0)  # (X,Y,Z) int
    gt4 = per["four_state"]                                     # int64 (X,Y,Z)
    grid_cfg = {"grid_size": (X, Y, Z)}

    pred4_list, gt4_list = [], []
    pred_occ_seq = np.zeros((T_fut, X, Y, Z), dtype=bool)
    per_horizon = {}
    for k in horizons:
        gt_fut = np.asarray(sc.future_unknown_gt[k - 1], dtype=bool)
        if n_regions == 0:
            # 无区域（掉点不崩）：主导预测退化为感知侧概率，样本全空
            prob_grid = per["p_unknown"]
            combined_logits = None
            pred_occ = np.zeros((X, Y, Z), dtype=bool)
            samples_np = np.zeros((K, X, Y, Z), dtype=bool)
        elif str(cfg.get("forecast_mode", "flow")) == "regression":
            # G3 确定性回归：单次前向 z_hat = MLP(c) → 解码（无采样随机性；
            # K 样本退化为同一样本，cov/div 不适用，报告时注明）。
            c_b = make_horizon_cond(crops, per["motion_feat"], k, T_fut, d_latent, device, region_ctx=per.get("region_ctx"))
            z_hat = model.reg_head(c_b)
            logits_k = model.decoder(z_hat, {"crops": crops}, grid_cfg)
            combined_logits = model.decoder.combine(logits_k)  # (X,Y,Z)
            prob_grid = torch.sigmoid(combined_logits).detach().cpu().numpy()
            pred_occ = prob_grid > 0.5
            samples_np = np.repeat(pred_occ[None], K, axis=0)
        else:
            c_b = make_horizon_cond(crops, per["motion_feat"], k, T_fut, d_latent, device, region_ctx=per.get("region_ctx"))
            # 主干单样本：euler_sample（共享 v_θ，条件含 horizon_fraction）
            z0 = _z0_fn(cfg, device)((n_regions, d_latent))
            z1 = euler_sample(model.cfm, z0, c_b, n_steps=flow_steps)
            logits_k = model.decoder(z1, {"crops": crops}, grid_cfg)
            combined_logits = model.decoder.combine(logits_k)  # (X,Y,Z)
            prob_grid = torch.sigmoid(combined_logits).detach().cpu().numpy()
            pred_occ = prob_grid > 0.5
            # K 样本（K≥3 用 sample_topk，否则同条流逐次采样）
            zs_r = [
                sample_topk(model.cfm, _z0_fn(cfg, device), c_b[r], k=K,
                                n_steps=flow_steps)
                for r in range(n_regions)
            ]  # list[(K, d_latent)]
            occ_samps = []
            for s in range(K):
                z_s = torch.stack([zs_r[r][s] for r in range(n_regions)])  # (R, d_latent)
                lg = model.decoder(z_s, {"crops": crops}, grid_cfg)
                comb = model.decoder.combine(lg)
                occ_samps.append(torch.sigmoid(comb).detach().cpu().numpy() > 0.5)
            samples_np = np.stack(occ_samps) if occ_samps else np.zeros((K, X, Y, Z), dtype=bool)

        pred_occ_seq[k - 1] = pred_occ
        # pred4（v0 接管口径）
        pred4 = argmax4.copy()
        pred4[(argmax4 == UNKNOWN) | pred_occ] = UNKNOWN
        pred4_list.append(pred4)
        gt4_list.append(gt4)

        iou, rec, prec = unknown_iou(pred4, gt4)
        # P0-1 fix: 纯未来未知占据指标 —— pred_occ vs future_unknown_gt[k]
        # （旧 iou/recall/precision 是 pred4 vs 当前帧 four_state，含当前帧分类成分）
        _ftp = int((pred_occ & gt_fut).sum())
        _ffp = int((pred_occ & ~gt_fut).sum())
        _ffn = int((~pred_occ & gt_fut).sum())
        _fu = _ftp + _ffp + _ffn
        cov_div = coverage_diversity(samples_np, gt_fut)
        nll_res = _nll_eval(combined_logits, prob_grid, gt_fut, per["percep_unc"],
                            bins_mode=str(cfg.get("unc_bins", "lin")))
        per_horizon[k] = {
            "iou": float(iou), "recall": float(rec), "precision": float(prec),
            "cov": float(cov_div["cov"]), "div": float(cov_div["div"]),
            "nll": nll_res["nll"], "ece": nll_res["ece"],
            "gt_unknown": int(gt_fut.sum()), "pred_occ_unknown": int(pred_occ.sum()),
            "future_tp": _ftp, "future_fp": _ffp, "future_fn": _ffn,
            "future_iou": (float(_ftp) / _fu) if _fu > 0 else None,
            "future_recall": (float(_ftp) / (_ftp + _ffn)) if (_ftp + _ffn) > 0 else None,
            "future_precision": (float(_ftp) / (_ftp + _ffp)) if (_ftp + _ffp) > 0 else None,
        }

    tsc = float(temporal_consistency(pred_occ_seq))
    strat = stratified_report(
        pred4_list, gt4_list, horizons, vis=None,
        bins={"range_edges": [float(e) for e in (cfg.get("range_edges") or [])]},
        grid_cfg=scene_grid_cfg(sc),
    )
    _ho = int(sc.meta.get("held_out_class", 9))
    return {
        "scene_id": str(sc.meta.get("scene_id", "?")),
        "n_regions": n_regions,
        "per_horizon": per_horizon,
        "tsc": tsc,
        "stratified": strat,
        # P0-C: unknown 的构成（当前帧）：GO (sem==0) vs held-out 类
        "unknown_gt_go": int((sc.semantics == 0).sum()),
        "unknown_gt_heldout": int((sc.semantics == _ho).sum()),
    }


def _aggregate(per_scene: list) -> dict:
    """跨 scene 的逐 horizon 指标均值（None 视为缺失跳过）。"""
    if not per_scene:
        return {}
    horizons = sorted({int(h) for r in per_scene for h in r["per_horizon"]})
    keys = ("iou", "recall", "precision", "cov", "div", "nll", "ece",
            "gt_unknown", "pred_occ_unknown")
    agg_p = {}
    for h in horizons:
        agg_p[h] = {}
        for key in keys:
            vals = [r["per_horizon"].get(h, {}).get(key) for r in per_scene]
            vals = [v for v in vals if v is not None]
            agg_p[h][key] = float(np.mean(vals)) if vals else None
        # P0-1: 纯未来未知 micro 指标（TP/FP/FN 汇总）与 GT-nonempty 均值
        rows_h = [r["per_horizon"].get(h, {}) for r in per_scene]
        tps = sum(int(x.get("future_tp", 0) or 0) for x in rows_h)
        fps = sum(int(x.get("future_fp", 0) or 0) for x in rows_h)
        fns = sum(int(x.get("future_fn", 0) or 0) for x in rows_h)
        tot = tps + fps + fns
        agg_p[h]["future_micro_iou"] = (tps / tot) if tot > 0 else None
        agg_p[h]["future_micro_recall"] = (tps / (tps + fns)) if (tps + fns) > 0 else None
        agg_p[h]["future_micro_precision"] = (tps / (tps + fps)) if (tps + fps) > 0 else None
        ne = [x.get("future_iou") for x in rows_h
              if (x.get("gt_unknown", 0) or 0) > 0 and x.get("future_iou") is not None]
        agg_p[h]["future_mean_iou_gt_nonempty"] = float(np.mean(ne)) if ne else None
        agg_p[h]["n_scenes_gt_nonempty"] = len(ne)
    return {
        "horizons": horizons,
        "per_horizon": agg_p,
        "tsc": float(np.mean([r["tsc"] for r in per_scene])),
        "n_regions_mean": float(np.mean([r["n_regions"] for r in per_scene])),
        "unknown_gt_go_mean": float(np.mean([r.get("unknown_gt_go", 0) for r in per_scene])),
        "unknown_gt_heldout_mean": float(np.mean([r.get("unknown_gt_heldout", 0) for r in per_scene])),
    }


def evaluate(model, scenes: list, cfg: dict, device) -> dict:
    """多 scene 评测（torch.no_grad 包裹），返回 per_scene + aggregate。

    features 按需构建（逐 scene），评估完立即释放：数千帧全量 val 也不会
    把所有 one-hot 特征常驻内存（200³ 下 184MB/场景）。
    """
    model.eval()
    per_scene = []
    t_hist = int(cfg.get("T", 4))
    n_classes = int(cfg.get("C", 18))
    with torch.no_grad():
        for sc in scenes:
            if getattr(sc, "features", None) is None:
                sc.features = make_history_features(sc, t_hist, n_classes)
            per_scene.append(evaluate_scene(model, sc, cfg, device))
            sc.features = None  # 用后释放（perceive 内已拷到 device）
    return {"per_scene": per_scene, "aggregate": _aggregate(per_scene)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="uof.cli.eval", description="UOF 评测入口")
    ap.add_argument("--config", required=True, help="配置路径，如 configs/smoke.yaml")
    ap.add_argument("--checkpoint", required=True, help="results/<run_id>/model.pt")
    ap.add_argument("--dataset-dir", default=None, help="M1 数据集目录（真实数据模式）")
    ap.add_argument("--val-split", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    device = torch.device(args.device or cfg.get("device", "cpu"))
    ckpt_path = pathlib.Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt.get("config", cfg)
    # 训练配置优先（与 checkpoint 一致），缺失键回退到 --config
    merged = {**cfg, **{k: v for k, v in ckpt_cfg.items() if k in ("grid_size", "T", "T_fut", "C")}}
    model = UOFTrainableModel(merged).to(device)
    model.load_state_dict(ckpt["state_dict"])

    if args.dataset_dir:
        _, scenes = load_dataset_dir(args.dataset_dir, val_split=args.val_split)
        # features 由 evaluate() 按需构建、用后释放（全量 val 也防 OOM）
        print(f"[eval] checkpoint={ckpt_path} dataset_dir={args.dataset_dir} scenes={len(scenes)} device={device}")
    else:
        scenes = build_dataset(merged)
        print(f"[eval] checkpoint={ckpt_path} scenes={len(scenes)} device={device}")
    res = evaluate(model, scenes, merged, device)

    run_id = ckpt_path.parent.name
    out_dir = ckpt_path.parent
    eval_path = out_dir / "eval.json"
    payload = {
        "run_id": run_id,
        "checkpoint": str(ckpt_path),
        "config": merged,
        "aggregate": res["aggregate"],
        "per_scene": res["per_scene"],
    }
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    print(f"[eval] -> {eval_path}")
    agg = res["aggregate"].get("per_horizon", {})
    for h, m in agg.items():
        print(f"[eval] h={h} iou={m.get('iou')} recall={m.get('recall')} "
              f"precision={m.get('precision')} nll={m.get('nll')} ece={m.get('ece')}")
    print(f"[eval] tsc={res['aggregate'].get('tsc')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())