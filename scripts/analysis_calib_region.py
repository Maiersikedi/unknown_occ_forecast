# -*- coding: utf-8 -*-
"""G2 区域级评估：每区域 unc 均值 vs 区域错误率（跨区域 Spearman + 分箱）。

unc 是区域级条件量（ρ̄ 进入 FiLM），体素级分箱因区域内恒定而退化；
区域级跨区域比较才能检验其信息量（G2 正确口径）。
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from uof.train.dataset import load_dataset_dir, make_history_features
from uof.train.model import UOFTrainableModel
from uof.train.losses import make_horizon_cond
from uof.forecast import euler_sample
from uof.cli.eval import _z0_fn, _rank01
from uof.eval import nll_ecal


def spearman(a, b):
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / (np.sqrt((ra * ra).sum() * (rb * rb).sum()) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--n-frames", type=int, default=250)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--config", default="configs/train_occ3d.yaml")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = UOFTrainableModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval()

    _, scenes = load_dataset_dir(args.dataset_dir, val_split=None)
    rng = np.random.default_rng(11)
    idx = rng.choice(len(scenes), size=min(args.n_frames, len(scenes)), replace=False)
    sel = [scenes[int(i)] for i in sorted(idx)]
    t_hist = int(cfg.get("T", 4))
    c_cls = int(cfg.get("C", 18))
    d_latent = int(cfg["latent"])
    T_fut = int(cfg["T_fut"])
    flow_steps = int(cfg.get("flow_steps", 8))

    reg_unc, reg_err, reg_bin = [], [], []
    with torch.no_grad():
        for sc in sel:
            if getattr(sc, "features", None) is None:
                sc.features = make_history_features(sc, t_hist, c_cls)
            per = model.perceive(sc, device, min_voxels=int(cfg.get("min_voxels", 8)),
                                 thresh=float(cfg.get("region_thresh", 0.5)),
                                 thresh_fallback=float(cfg.get("region_thresh_fallback", 0.3)))
            n_regions = int(per["n_regions"])
            if n_regions == 0:
                sc.features = None
                continue
            crops = per["crops"]
            c_b = make_horizon_cond(crops, per["motion_feat"], 1, T_fut, d_latent, device)
            z0 = _z0_fn(cfg, device)((n_regions, d_latent))
            z1 = euler_sample(model.cfm, z0, c_b, n_steps=flow_steps)
            grid_cfg = {"grid_size": tuple(sc.semantics.shape)}
            logits_k = model.decoder(z1, {"crops": crops}, grid_cfg)
            comb = torch.sigmoid(model.decoder.combine(logits_k)).detach().cpu().numpy()
            prob_map = comb
            gt = np.asarray(sc.future_unknown_gt[0], dtype=bool)
            unc_map = np.asarray(per["percep_unc"], dtype=np.float32)
            for crop in crops:
                m = np.asarray(crop["mask_local"], dtype=bool)
                bbox = crop["bbox"]
                if not m.any():
                    continue
                pm = prob_map[bbox][m]
                gm = gt[bbox][m]
                err = np.abs(pm - gm.astype(np.float32))
                reg_unc.append(float(unc_map[bbox][m].mean()))  # 区域 unc = 区域体素均值（与条件 ρ̄ 同口径）
                reg_err.append(float(err.mean()))
            sc.features = None

    u = np.asarray(reg_unc, dtype=np.float64)
    e = np.asarray(reg_err, dtype=np.float64)
    rho = spearman(u, e)
    print(f"[g2-region] regions={u.size} unc_mean={u.mean():.5f} unc_std={u.std():.5f} "
          f"err_mean={e.mean():.4f} spearman={rho:+.4f}")

    # 区域级分箱：以 unc 秩分 5 箱，报告箱内 mean err（低/高不确定区的错误率）
    rank = _rank01(u)
    for k in range(5):
        lo, hi = k / 5.0, (k + 1) / 5.0
        m = (rank >= lo) & (rank < hi + 1e-9) if k < 4 else (rank >= lo)
        if m.sum() > 0:
            print(f"[g2-region] box{k+1} n={int(m.sum()):3d} unc_mean={u[m].mean():.5f} "
                  f"err_mean={e[m].mean():.4f}")

    out = {"regions": int(u.size), "unc_mean": float(u.mean()), "unc_std": float(u.std()),
           "err_mean": float(e.mean()), "spearman": float(rho)}
    out_path = pathlib.Path(args.checkpoint).parent / "calib_region_g2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[g2-region] -> {out_path}")


if __name__ == "__main__":
    main()