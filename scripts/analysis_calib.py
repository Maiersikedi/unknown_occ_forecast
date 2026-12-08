# -*- coding: utf-8 -*-
"""G2 校准分箱消融：percep_unc 分箱 vs 均匀分箱 vs 无分箱（感知侧未知占据校准）。

用法（服务器，PYTHONPATH 已设）：
    python3 scripts/analysis_calib.py --checkpoint results/s1_guard3b/model.pt \
        --dataset-dir /mnt/disk2/hezhh/dataset_s1_val --n-frames 500 --device cuda:2
输出：results/s1_guard3b/calib_ablation.json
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
from uof.eval import nll_ecal  # noqa: E402


def _bins_nll(prob, label, bins_by, bins=10):
    """二分类 NLL/ECE（bins_by 为分箱依据；None 时用均匀分箱）。"""
    probs = np.stack([1.0 - prob, prob], axis=-1).astype(np.float64)
    labels = label.astype(np.int64)
    return nll_ecal(probs, labels, bins_by, n_bins=bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--n-frames", type=int, default=500)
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
    rng = np.random.default_rng(0)
    idx = rng.choice(len(scenes), size=min(args.n_frames, len(scenes)), replace=False)
    sel = [scenes[int(i)] for i in sorted(idx)]
    t_hist = int(cfg.get("T", 4))
    c_cls = int(cfg.get("C", 18))

    records = []
    n_regions = 0
    with torch.no_grad():
        for i, sc in enumerate(sel):
            if getattr(sc, "features", None) is None:
                sc.features = make_history_features(sc, t_hist, c_cls)
            per = model.perceive(sc, device, min_voxels=int(cfg.get("min_voxels", 8)),
                                 thresh=float(cfg.get("region_thresh", 0.5)),
                                 thresh_fallback=float(cfg.get("region_thresh_fallback", 0.3)))
            p_unk = np.asarray(per["p_unknown"], dtype=np.float32)      # (X,Y,Z)
            gt = np.asarray(sc.unknown_gt, dtype=bool)                  # (X,Y,Z)
            unc = np.asarray(per["percep_unc"], dtype=np.float32)      # (X,Y,Z)
            mask = np.asarray(sc.mask_camera, dtype=bool)
            valid = mask
            records.append((p_unk[valid], gt[valid].astype(np.int64), unc[valid]))
            if per["n_regions"] > 0:
                n_regions += 1
            sc.features = None  # 释放
            if (i + 1) % 100 == 0:
                print(f"[calib] {i + 1}/{len(sel)}")

    p_all = np.concatenate([r[0] for r in records])
    g_all = np.concatenate([r[1] for r in records])
    u_all = np.concatenate([r[2] for r in records])
    print(f"[calib] voxels={p_all.size} unknown_rate={float(g_all.mean()):.4f} "
          f"n_scenes_with_regions={n_regions}/{len(sel)}")

    out = {"n_frames": len(sel), "voxels": int(p_all.size),
           "unknown_rate": float(g_all.mean()), "scenes_with_regions": n_regions}
    variants = {
        "percep_unc": u_all,                          # 感知不确定性分箱（模型口径）
        "uniform": np.full_like(p_all, 0.5, dtype=np.float64),  # 单箱（无分箱依据）
        "prob": p_all,                                # 预测概率分箱（置信度）
    }
    out["variants"] = {}
    for name, bb in variants.items():
        r = _bins_nll(p_all, g_all, bb, bins=10)
        out["variants"][name] = {"nll": r["nll"], "ece": r["ece"]}
        print(f"[calib] {name:12s} nll={r['nll']:.4f} ece={r['ece']:.4f}")

    out_path = pathlib.Path(args.checkpoint).parent / "calib_ablation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[calib] -> {out_path}")


if __name__ == "__main__":
    main()