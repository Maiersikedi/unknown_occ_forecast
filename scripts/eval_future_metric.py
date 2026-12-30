#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯「未来未知占据」评测：pred_occ vs future_unknown_gt[k]。

与 uof.cli.eval 的主表指标不同：
  * 主表 per_horizon iou = unknown_iou(pred4, gt4=four_state当前帧)
    （pred4 = argmax4==3 ∪ pred_occ）——混合了当前帧四态分类；
  * 这里只比 pred_occ 与 未来 GT（真正的「未来未知占据预测」）。

输出 mean_iou（每对 union>0 才计，空 GT 单列）、micro_iou/recall/precision、
GT 非空 vs 空 的拆分。

用法: python3 scripts/eval_future_metric.py --config configs/train_occ3d.yaml \
        --checkpoint results/clean_g3b/model.pt --dataset-dir /mnt/disk2/hezhh/dataset_val300 \
        --out results/future_metric_clean_g3b.json --device cuda:0
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uof.train.dataset import load_dataset_dir, make_history_features
from uof.train.model import UOFTrainableModel
from uof.train.losses import make_horizon_cond
from uof.forecast import euler_sample
from uof.cli.eval import _z0_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_occ3d.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-dir", default="/mnt/disk2/hezhh/dataset_val300")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--draws", type=int, default=1, help="对同一个 ckpt 重复采样几次（看 eval 噪声）")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dev = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = UOFTrainableModel(cfg).to(dev)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()
    _, scenes = load_dataset_dir(args.dataset_dir, val_split=None)
    T_fut = int(cfg["T_fut"]); d = int(cfg["latent"])
    flow_steps = int(cfg.get("flow_steps", 8)); T = int(cfg.get("T", 4)); C = int(cfg.get("C", 18))
    print(f"[future] {len(scenes)} scenes, ckpt={args.checkpoint}")

    rows = []
    with torch.no_grad():
        for i, sc in enumerate(scenes):
            if sc.features is None:
                sc.features = make_history_features(sc, T, C)
            per = model.perceive(sc, dev, min_voxels=int(cfg.get("min_voxels", 8)),
                                 thresh=float(cfg.get("region_thresh", 0.5)),
                                 thresh_fallback=float(cfg.get("region_thresh_fallback", 0.3)))
            n = int(per["n_regions"]); crops = per["crops"]; grid = {"grid_size": tuple(sc.semantics.shape)}
            for draw in range(args.draws):
                for k in range(1, T_fut + 1):
                    gt = np.asarray(sc.future_unknown_gt[k - 1], dtype=bool)
                    if n == 0:
                        pred = np.zeros(gt.shape, dtype=bool)
                    else:
                        cb = make_horizon_cond(crops, per["motion_feat"], k, T_fut, d, dev, region_ctx=per.get("region_ctx"))
                        z0 = _z0_fn(cfg, dev)((n, d))
                        z1 = euler_sample(model.cfm, z0, cb, n_steps=flow_steps)
                        lg = model.decoder(z1, {"crops": crops}, grid)
                        pred = torch.sigmoid(model.decoder.combine(lg)).cpu().numpy() > 0.5
                    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
                    rows.append({"scene": sc.meta["scene_id"], "h": k, "draw": draw,
                                 "gt": int(gt.sum()), "pred": int(pred.sum()),
                                 "tp": tp, "fp": fp, "fn": fn})
            sc.features = None

    def agg(sel_rows):
        if not sel_rows:
            return None
        ious = []
        for r in sel_rows:
            u = r["tp"] + r["fp"] + r["fn"]
            if u > 0:
                ious.append(r["tp"] / u)
        tps = sum(r["tp"] for r in sel_rows); fps = sum(r["fp"] for r in sel_rows); fns = sum(r["fn"] for r in sel_rows)
        return {"pairs": len(sel_rows), "pairs_union_gt0": len(ious),
                "mean_iou_union_gt0": float(np.mean(ious)) if ious else None,
                "micro_iou": tps / max(tps + fps + fns, 1),
                "micro_recall": tps / max(tps + fns, 1),
                "micro_precision": tps / max(tps + fps, 1)}

    out = {"checkpoint": args.checkpoint, "dataset": args.dataset_dir, "draws": args.draws,
           "per_horizon": {}, "all": {}}
    for h in range(1, T_fut + 1):
        hs = [r for r in rows if r["h"] == h]
        out["per_horizon"][h] = {
            "all": agg(hs),
            "gt_nonempty": agg([r for r in hs if r["gt"] > 0]),
            "gt_empty": agg([r for r in hs if r["gt"] == 0]),
        }
    out["all"]["all"] = agg(rows)
    out["all"]["gt_nonempty"] = agg([r for r in rows if r["gt"] > 0])
    out["all"]["gt_empty"] = agg([r for r in rows if r["gt"] == 0])
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("[future] ALL:", json.dumps(out["all"], ensure_ascii=False))
    for h in range(1, T_fut + 1):
        a = out["per_horizon"][h]["all"]; b = out["per_horizon"][h]["gt_nonempty"]
        print("[future] h%d all micro_iou=%.4f | gt_nonempty micro_iou=%.4f mean_iou=%.4f" % (
            h, a["micro_iou"], b["micro_iou"], b["mean_iou_union_gt0"] or float("nan")))
    print("[future] ->", args.out)


if __name__ == "__main__":
    main()
