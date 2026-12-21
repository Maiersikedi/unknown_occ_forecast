#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UOF 危险子集评估（流程 A，真实数据挖掘）。

在 mine_danger 产出的危险窗口（danger_val_full.json, is_danger=True）上评估：
  - 危险漏报率 danger_miss：GT 有未知侵入（clearance<2m 或 intrusion>0），但模型预测 clearance>2m 且 intrusion==0
  - clearance 误差：|pred_clearance − gt_clearance|（finite 对）
  - 高估安全比例 optimistic：pred_clearance > gt_clearance（把距离说大 → 乐观误差）
  - 危险子集标准指标：future-unknown IoU/Recall/Precision（pred_occ vs future_unknown_gt[k]）
输出 results/danger_eval_<runid>.json + 控制台摘要。

用法：
  python3 scripts/eval_danger.py --config configs/train_occ3d.yaml \
      --checkpoint results/s1_guard3b/model.pt \
      --danger results/danger_val_full.json \
      --dataset-dir /mnt/disk2/hezhh/dataset_s1_val \
      --annotations /home/hezhh/datasets/annotations.json \
      --out results/danger_eval_g3b.json --limit 5
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from uof.train.dataset import load_dataset_dir, make_history_features  # noqa: E402
from uof.train.model import UOFTrainableModel  # noqa: E402
from uof.train.losses import make_horizon_cond  # noqa: E402
from uof.forecast import euler_sample  # noqa: E402
from uof.cli.eval import _z0_fn  # noqa: E402
from mine_danger import ego_future_xy, path_points_dense  # noqa: E402

UNKNOWN = 3


def pred_clearance(pred_occ, origin, vs, path_xy, margin=1.5):
    """预测未知占据到自车路径的最小 xy 距离 + 路径 margin 内的预测体素数。"""
    idx = np.nonzero(pred_occ)
    if idx[0].size == 0:
        return float("inf"), 0
    xs = origin[0] + (idx[0] + 0.5) * vs[0]
    ys = origin[1] + (idx[1] + 0.5) * vs[1]
    vox = np.stack([xs, ys], axis=1).astype(np.float64)
    d2 = ((path_xy[:, None, :] - vox[None, :, :]) ** 2).sum(-1)  # (P,V)
    dmin = np.sqrt(d2.min(axis=0))  # per voxel
    return float(dmin.min()), int((dmin < margin).sum())


def bin_iou(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    return iou, rec, prec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_occ3d.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--danger", default="results/danger_val_full.json")
    ap.add_argument("--dataset-dir", default="/mnt/disk2/hezhh/dataset_s1_val")
    ap.add_argument("--annotations", default="/home/hezhh/datasets/annotations.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--use-all", action="store_true", help="不过滤 is_danger（用于非危险对照样本）")
    ap.add_argument("--clear-thresh", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=1.5)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = UOFTrainableModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()

    danger = json.load(open(args.danger, encoding="utf-8"))
    if not args.use_all:
        danger = [r for r in danger if r.get("is_danger")]
    if args.limit > 0:
        danger = danger[: args.limit]
    print(f"[dangereval] danger frames: {len(danger)}")

    _, scenes = load_dataset_dir(args.dataset_dir, val_split=None)
    sidx = {sc.meta.get("scene_id"): sc for sc in scenes}

    ann = json.load(open(args.annotations, encoding="utf-8"))
    origin = np.array([-40.0, -40.0, -1.0])
    vs = np.array([0.4, 0.4, 0.4])
    T_fut = int(cfg["T_fut"])
    d_latent = int(cfg["latent"])
    flow_steps = int(cfg.get("flow_steps", 8))
    t_hist = int(cfg.get("T", 4))
    c_cls = int(cfg.get("C", 18))

    per_frame = []
    all_missed, all_opt, clr_errs, ious, recs, precs = [], [], [], [], [], []
    with torch.no_grad():
        for i, rec in enumerate(danger):
            key = f"{rec['scene']}/{rec['token']}"
            sc = sidx.get(key)
            if sc is None:
                print("!! missing scene", key); continue
            if getattr(sc, "features", None) is None:
                sc.features = make_history_features(sc, t_hist, c_cls)
            per = model.perceive(sc, device, min_voxels=int(cfg.get("min_voxels", 8)),
                                 thresh=float(cfg.get("region_thresh", 0.5)),
                                 thresh_fallback=float(cfg.get("region_thresh_fallback", 0.3)))
            n_regions = int(per["n_regions"])
            crops = per["crops"]
            grid_cfg = {"grid_size": tuple(sc.semantics.shape)}
            fut_xy = ego_future_xy(ann, rec["scene"], rec["token"], n_fut=4)
            path = path_points_dense(fut_xy)

            hs = []
            for k in range(1, T_fut + 1):
                if n_regions == 0:
                    pred_occ = np.zeros(sc.semantics.shape, dtype=bool)
                elif str(cfg.get("forecast_mode", "flow")) == "regression":
                    c_b = make_horizon_cond(crops, per["motion_feat"], k, T_fut, d_latent, device)
                    z_hat = model.reg_head(c_b)
                    logits = model.decoder(z_hat, {"crops": crops}, grid_cfg)
                    comb = model.decoder.combine(logits)
                    pred_occ = (torch.sigmoid(comb).detach().cpu().numpy() > 0.5)
                else:
                    c_b = make_horizon_cond(crops, per["motion_feat"], k, T_fut, d_latent, device)
                    z0 = _z0_fn(cfg, device)((n_regions, d_latent))
                    z1 = euler_sample(model.cfm, z0, c_b, n_steps=flow_steps)
                    logits = model.decoder(z1, {"crops": crops}, grid_cfg)
                    comb = model.decoder.combine(logits)
                    pred_occ = (torch.sigmoid(comb).detach().cpu().numpy() > 0.5)
                gt_fut = np.asarray(sc.future_unknown_gt[k - 1], dtype=bool)
                pc, pi = pred_clearance(pred_occ, origin, vs, path, margin=args.margin)
                g = rec["per_h"][k - 1] if k - 1 < len(rec["per_h"]) else {}
                gc = float(g.get("clearance", float("inf"))); gi = int(g.get("intrusion", 0))
                gt_danger = (gc < args.clear_thresh) or (gi > 0)
                pred_danger = (pc < args.clear_thresh) or (pi > 0)
                missed = bool(gt_danger and not pred_danger)
                opt = bool(pc > gc) if np.isfinite(gc) and np.isfinite(pc) else False
                iou, rc, pr = bin_iou(pred_occ, gt_fut)
                hs.append({"h": k, "pred_clear": pc, "pred_intr": pi, "gt_clear": gc,
                           "gt_intr": gi, "gt_danger": bool(gt_danger), "pred_danger": bool(pred_danger),
                           "missed": missed, "optimistic": opt, "iou": iou, "recall": rc, "precision": pr})
                all_missed.append(missed); all_opt.append(opt)
                ious.append(iou); recs.append(rc); precs.append(pr)
                if np.isfinite(gc) and np.isfinite(pc):
                    clr_errs.append(abs(pc - gc))
            per_frame.append({"scene": rec["scene"], "token": rec["token"], "per_h": hs})
            sc.features = None
            if (i + 1) % 20 == 0:
                print(f"[dangereval] {i+1}/{len(danger)}")

    out = {
        "checkpoint": args.checkpoint, "n_danger": len(per_frame),
        "summary": {
            "danger_miss_rate": float(np.mean(all_missed)) if all_missed else None,
            "optimistic_rate": float(np.mean(all_opt)) if all_opt else None,
            "clearance_err_median": float(np.median(clr_errs)) if clr_errs else None,
            "clearance_err_mean": float(np.mean(clr_errs)) if clr_errs else None,
            "iou_mean": float(np.mean(ious)) if ious else None,
            "recall_mean": float(np.mean(recs)) if recs else None,
            "precision_mean": float(np.mean(precs)) if precs else None,
        },
        "per_frame": per_frame,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("[dangereval] summary:", json.dumps(out["summary"], ensure_ascii=False))
    print("[dangereval] ->", args.out)


if __name__ == "__main__":
    main()