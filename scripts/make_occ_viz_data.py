# -*- coding: utf-8 -*-
"""生成 UOF 预测可视化数据（3 个 val 场景 × 4 horizon 单样本预测）。

用法（服务器）：
    python3 scripts/make_occ_viz_data.py --checkpoint results/s1_guard3b/model.pt \
        --dataset-dir /mnt/disk2/hezhh/dataset_s1_val --device cuda:2
输出：results/s1_guard3b/viz_data.npz（含 semantics / pred_h1..4 / gt_h1..4 / four_state）
"""
import argparse
import os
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--config", default="configs/train_occ3d.yaml")
    ap.add_argument("--n-scenes", type=int, default=3)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = UOFTrainableModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    _, scenes = load_dataset_dir(args.dataset_dir, val_split=None)
    rng = np.random.default_rng(7)
    # 选有区域的场景（先粗筛：随机洗牌，逐个尝试）
    order = rng.permutation(len(scenes))
    t_hist = int(cfg.get("T", 4))
    c_cls = int(cfg.get("C", 18))
    d_latent = int(cfg["latent"])
    T_fut = int(cfg["T_fut"])
    flow_steps = int(cfg.get("flow_steps", 8))

    saved = {}
    picked = 0
    with torch.no_grad():
        for idx in order:
            if picked >= args.n_scenes:
                break
            sc = scenes[int(idx)]
            if getattr(sc, "features", None) is None:
                sc.features = make_history_features(sc, t_hist, c_cls)
            per = model.perceive(sc, device, min_voxels=int(cfg.get("min_voxels", 8)),
                                 thresh=float(cfg.get("region_thresh", 0.5)),
                                 thresh_fallback=float(cfg.get("region_thresh_fallback", 0.3)))
            if int(per["n_regions"]) == 0:
                sc.features = None
                continue
            crops = per["crops"]
            grid_cfg = {"grid_size": tuple(sc.semantics.shape)}
            preds = {}
            for k in range(1, T_fut + 1):
                c_b = make_horizon_cond(crops, per["motion_feat"], k, T_fut, d_latent, device, region_ctx=per.get("region_ctx"))
                z0 = _z0_fn(cfg, device)((int(per["n_regions"]), d_latent))
                z1 = euler_sample(model.cfm, z0, c_b, n_steps=flow_steps)
                logits_k = model.decoder(z1, {"crops": crops}, grid_cfg)
                comb = model.decoder.combine(logits_k)
                prob = torch.sigmoid(comb).detach().cpu().numpy()
                preds[k] = (prob > 0.5)
            sid = str(sc.meta.get("scene_id", f"s{idx}"))
            saved[sid] = {
                "semantics": np.asarray(sc.semantics, dtype=np.int16),
                "four_state": np.asarray(per["four_state"], dtype=np.int16),
                "mask": np.asarray(sc.mask_camera, dtype=bool),
                "preds": np.stack([preds[k] for k in range(1, T_fut + 1)]),  # (4,X,Y,Z)
                "gts": np.stack([np.asarray(sc.future_unknown_gt[k], dtype=bool)
                                 for k in range(T_fut)]),                    # (4,X,Y,Z)
            }
            picked += 1
            print(f"[viz] picked {sid} regions={per['n_regions']}")
            sc.features = None

    out = pathlib.Path(args.checkpoint).parent / "viz_data.npz"
    flat = {"ids": np.array(list(saved.keys()))}
    for i, (sid, d) in enumerate(saved.items()):
        flat[f"semantics_{i}"] = d["semantics"]
        flat[f"four_state_{i}"] = d["four_state"]
        flat[f"mask_{i}"] = d["mask"]
        flat[f"preds_{i}"] = d["preds"]
        flat[f"gts_{i}"] = d["gts"]
    np.savez_compressed(out, **flat)
    print(f"[viz] saved {picked} scenes -> {out}")


if __name__ == "__main__":
    main()