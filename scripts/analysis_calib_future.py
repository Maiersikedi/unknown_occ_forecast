# -*- coding: utf-8 -*-
"""G2 未来侧校准消融：h1 区域概率网格上，percep_unc vs 均匀 vs prob 分箱的 NLL/ECE。

用法（服务器）：
    python3 scripts/analysis_calib_future.py --checkpoint results/s1_guard3b/model.pt \
        --dataset-dir /mnt/disk2/hezhh/dataset_s1_val --n-frames 150 --device cuda:2
输出：results/s1_guard3b/calib_future.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from uof.train.dataset import load_dataset_dir, make_history_features  # noqa: E402
from uof.train.model import UOFTrainableModel  # noqa: E402
from uof.train.losses import make_horizon_cond  # noqa: E402
from uof.forecast import euler_sample  # noqa: E402
from uof.cli.eval import _z0_fn  # noqa: E402
from uof.eval import nll_ecal  # noqa: E402

UNKNOWN = 3


def _nll(prob, label, bins_by, n_bins=10):
    probs = np.stack([1.0 - prob, prob], axis=-1).astype(np.float64)
    return nll_ecal(probs, label.astype(np.int64), bins_by, n_bins=n_bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--n-frames", type=int, default=150)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--config", default="configs/train_occ3d.yaml")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = UOFTrainableModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    _, scenes = load_dataset_dir(args.dataset_dir, val_split=None)
    rng = np.random.default_rng(1)
    idx = rng.choice(len(scenes), size=min(args.n_frames, len(scenes)), replace=False)
    sel = [scenes[int(i)] for i in sorted(idx)]
    t_hist = int(cfg.get("T", 4))
    c_cls = int(cfg.get("C", 18))
    d_latent = int(cfg["latent"])
    T_fut = int(cfg["T_fut"])
    flow_steps = int(cfg.get("flow_steps", 8))

    recs = []
    n_used = 0
    with torch.no_grad():
        for i, sc in enumerate(sel):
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
            c_b = make_horizon_cond(crops, per["motion_feat"], 1, T_fut, d_latent, device, region_ctx=per.get("region_ctx"))
            z0 = _z0_fn(cfg, device)((n_regions, d_latent))
            z1 = euler_sample(model.cfm, z0, c_b, n_steps=flow_steps)
            grid_cfg = {"grid_size": tuple(sc.semantics.shape)}
            logits_k = model.decoder(z1, {"crops": crops}, grid_cfg)
            comb = model.decoder.combine(logits_k)          # -inf 区域外
            comb_np = comb.detach().cpu().numpy()
            prob = torch.sigmoid(comb).detach().cpu().numpy()
            gt = np.asarray(sc.future_unknown_gt[0], dtype=bool)
            finite = np.isfinite(comb_np)
            unc = np.asarray(per["percep_unc"], dtype=np.float32)
            recs.append((prob[finite], gt[finite].astype(np.int64), unc[finite]))
            n_used += 1
            sc.features = None
            if (n_used) % 30 == 0:
                print(f"[calibf] {n_used} scenes")

    p_all = np.concatenate([r[0] for r in recs])
    g_all = np.concatenate([r[1] for r in recs])
    u_all = np.concatenate([r[2] for r in recs])
    print(f"[calibf] scenes={n_used} voxels={p_all.size} fut_unknown_rate={float(g_all.mean()):.4f}")

    variants = {
        "percep_unc": u_all,
        "uniform": np.full_like(p_all, 0.5, dtype=np.float64),
        "prob": p_all,
    }
    out = {"scenes": n_used, "voxels": int(p_all.size),
           "fut_unknown_rate": float(g_all.mean()), "variants": {}}
    for name, bb in variants.items():
        r = _nll(p_all, g_all, bb)
        out["variants"][name] = {"nll": r["nll"], "ece": r["ece"]}
        print(f"[calibf] {name:12s} nll={r['nll']:.4f} ece={r['ece']:.4f}")

    out_path = pathlib.Path(args.checkpoint).parent / "calib_future.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[calibf] -> {out_path}")


if __name__ == "__main__":
    main()