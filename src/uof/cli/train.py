"""uof.cli.train —— 训练入口（契约 §4）。

用法：
    python -m uof.cli.train --config configs/smoke.yaml [--run-id R] [--seed S] [--epochs E]

流程：构建 n_scenes 个合成 scene（seed 0..n-1）-> 装配 UOFTrainableModel ->
fit（≤cfg.epochs 个 epoch）-> torch.save 到 results/<run_id>/model.pt（含
state_dict / config / train_log），另写 run.json 元信息。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

# 源码树直跑兜底（已 pip install -e 时可省略；保留无害）
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))

import torch  # noqa: E402

from uof.cli.common import (  # noqa: E402
    build_dataset,
    load_config,
    make_run_id,
    results_dir,
    set_seed,
)
from uof.train import SceneLoader, UOFTrainableModel, fit  # noqa: E402
from uof.train.dataset import FeatureCache, load_dataset_dir, make_history_features  # noqa: E402


def _write_eval_payload(out_dir: pathlib.Path, checkpoint: str, val_res: dict,
                        cfg: dict, run_id: str) -> pathlib.Path:
    """val 评估结果 -> out_dir/eval.json。

    payload 键名与 cli.eval.evaluate() 返回值结构一致（evaluate() ->
    {"aggregate": {...}, "per_scene": [...]}）：写全 aggregate + per_scene。
    run.json 的 train_log 不变（由 main 另行写入）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "checkpoint": checkpoint,
        "config": cfg,
        "aggregate": val_res["aggregate"],
        "per_scene": val_res["per_scene"],
    }
    ev_path = out_dir / "eval.json"
    with open(ev_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    return ev_path


def _pick_best_epoch(train_log: dict):
    """早停选优：返回 (best_epoch, best_total)。

    取训练日志中 total 最低的 epoch（防末段过拟合权重拖累最终指标）；
    无有效 epoch 时返回 (None, float('inf'))。
    """
    best_epoch, best_total = None, float('inf')
    for e in train_log.get("losses", []):
        try:
            t = float(e.get("total", float('inf')))
            ep = int(e.get("epoch", 0))
        except (TypeError, ValueError):
            continue
        if ep > 0 and t < best_total:
            best_total, best_epoch = t, ep
    return best_epoch, best_total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="uof.cli.train", description="UOF 训练入口（合成场景）")
    ap.add_argument("--config", required=True, help="配置路径，如 configs/smoke.yaml")
    ap.add_argument("--run-id", default=None, help="结果目录名（默认 train_<ts>）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--dataset-dir", default=None, help="M1 数据集目录（真实数据模式）")
    ap.add_argument("--val-split", default=None, help="val_split.json/txt（默认取数据集目录内）")
    ap.add_argument("--device", default=None, help="如 cuda:1；默认取配置")
    ap.add_argument("--resume", default=None, help="从已有 model.pt 恢复权重")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    run_id = args.run_id or cfg.get("run_id") or make_run_id("train")
    device = torch.device(args.device or cfg.get("device", "cpu"))
    set_seed(int(cfg.get("seed", 0)))

    val_scenes = []
    if args.dataset_dir:
        train_scenes, val_scenes = load_dataset_dir(args.dataset_dir, val_split=args.val_split)
        # features 不预先全量构建（200³ 下 184MB/场景，全量会 OOM）；
        # 由 FeatureCache 在 loader 迭代时按需构建 + LRU（见 trainer.SceneLoader）
        scenes = train_scenes
        print(f"[train] dataset_dir={args.dataset_dir} train={len(train_scenes)} val={len(val_scenes)}")
    else:
        scenes = build_dataset(cfg)
    model = UOFTrainableModel(cfg).to(device)
    if args.resume:
        _ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        # strict=False：兼容 G3 回归头（reg_head 为新参数）等结构差异
        _missing, _unexpected = model.load_state_dict(_ck["state_dict"], strict=False)
        print(f"[train] resumed weights from {args.resume} "
              f"(missing={len(_missing)} unexpected={len(_unexpected)})")
    feature_cache = FeatureCache(
        int(cfg.get("T", 4)), int(cfg.get("C", 18)),
        int(cfg.get("feature_cache", 64)))
    loader = SceneLoader(scenes, batch_size=int(cfg.get("batch", 2)),
                         seed=int(cfg.get("seed", 0)), feature_cache=feature_cache,
                         sample_per_epoch=cfg.get("sample_per_epoch"))
    print(f"[train] run_id={run_id} scenes={len(scenes)} grid={tuple(cfg.get('grid_size', []))} "
          f"T={cfg.get('T')} T_fut={cfg.get('T_fut')} epochs={cfg.get('epochs')} "
          f"sample_per_epoch={cfg.get('sample_per_epoch')} device={device}")

    out_dir = results_dir(cfg) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    train_log = fit(model, loader, cfg, device,
                    save_dir=ckpt_dir, save_every=int(cfg.get("save_every", 1)))

    # 早停选优：取训练 total 最低 epoch 的中间 checkpoint 权重作为最终模型
    best_epoch, best_total = _pick_best_epoch(train_log)
    best_ckpt = ckpt_dir / f"epoch_{best_epoch:02d}.pt" if best_epoch else None
    if best_ckpt is not None and best_ckpt.exists():
        _bk = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(_bk["state_dict"])
        print(f"[train] 早停选优: epoch {best_epoch} (train total={best_total:.4f}) 权重回载")
    ckpt = {
        "best_epoch": best_epoch,
        "best_total": best_total,
        "state_dict": model.state_dict(),
        "config": cfg,
        "train_log": train_log,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    ckpt_path = out_dir / "model.pt"
    torch.save(ckpt, ckpt_path)
    with open(out_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "config": cfg, "train_log": train_log,
                   "best_epoch": best_epoch, "best_total": best_total},
                  f, indent=2, ensure_ascii=False, default=str)
    print(f"[train] steps={train_log['steps']} -> {ckpt_path}")
    if val_scenes:
        from uof.cli.eval import evaluate as _evaluate
        val_res = _evaluate(model, val_scenes, cfg, device)
        ev_path = _write_eval_payload(out_dir, str(out_dir / "model.pt"), val_res, cfg, run_id)
        print(f"[train] val eval -> {ev_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())