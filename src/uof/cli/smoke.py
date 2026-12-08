"""uof.cli.smoke —— 冒烟门禁入口（契约 §5/§6）。

用法：
    python -m uof.cli.smoke --config configs/smoke.yaml [--seed S] [--epochs E]

流程（一体化）：构建合成 scenes -> fit（≤cfg.epochs 个 epoch）-> evaluate
（eval 模块现成指标全集合）-> 落盘 results/smoke_<yyyyMMdd_HHmmss>/
report.md + report.json（另存 model.pt）。
任何异常 -> exit != 0（不吞异常，报错即修）；v0 指标数值高低不考核，
链路可用性考核：各 horizon 都有 pred/gt 非空、掉点不崩。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback

# 源码树直跑兜底
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))

import torch  # noqa: E402

from uof.cli.common import (  # noqa: E402
    build_dataset,
    load_config,
    results_dir,
    set_seed,
)
from uof.cli.eval import evaluate  # noqa: E402
from uof.train import SceneLoader, UOFTrainableModel, fit  # noqa: E402


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def _render_report(cfg: dict, train_log: dict, eval_res: dict, run_id: str) -> str:
    """渲染 report.md（人类可读汇总 + v0 限制清单）。"""
    L: list[str] = []
    L.append(f"# UOF Smoke Report —— {run_id}")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| grid_size | {tuple(cfg.get('grid_size', ()))} |")
    L.append(f"| voxel_size | {cfg.get('voxel_size')} |")
    L.append(f"| T / T_fut / C | {cfg.get('T')} / {cfg.get('T_fut')} / {cfg.get('C')} |")
    L.append(f"| latent / flow_steps | {cfg.get('latent')} / {cfg.get('flow_steps')} |")
    L.append(f"| held_out_class | {cfg.get('held_out_class')} |")
    L.append(f"| epochs / batch / n_scenes | {cfg.get('epochs')} / {cfg.get('batch')} / {cfg.get('n_scenes')} |")
    L.append(f"| lambda | {cfg.get('lambda')} |")
    L.append(f"| lambda_unc / lambda_cls | {cfg.get('lambda_unc')} / {cfg.get('lambda_cls')} |")
    L.append(f"| device | {cfg.get('device')} |")
    L.append("")

    L.append("## 训练日志（逐 epoch）")
    losses = train_log.get("losses", [])
    if losses:
        L.append("| epoch | total | fm | occ | temp | unc | cls |")
        L.append("|---|---|---|---|---|---|---|")
        for r in losses:
            L.append(
                f"| {r['epoch']} | {r['total']:.4f} | {r['fm']:.4f} | {r['occ']:.4f} "
                f"| {r['temp']:.4f} | {r['unc']:.4f} | {r['cls']:.4f} |"
            )
    else:
        L.append("（无 batch，训练未执行）")
    L.append("")

    agg = eval_res.get("aggregate", {})
    L.append("## 聚合指标（跨 scene 均值）")
    L.append("| horizon | iou | recall | precision | cov | div | nll | ece | gt_unknown | pred_unknown |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for h, m in agg.get("per_horizon", {}).items():
        L.append(
            f"| {h} | {_fmt(m.get('iou'))} | {_fmt(m.get('recall'))} | {_fmt(m.get('precision'))} "
            f"| {_fmt(m.get('cov'))} | {_fmt(m.get('div'))} | {_fmt(m.get('nll'))} | {_fmt(m.get('ece'))} "
            f"| {_fmt(m.get('gt_unknown'))} | {_fmt(m.get('pred_occ_unknown'))} |"
        )
    L.append("")
    L.append(
        f"temporal_consistency 均值：{agg.get('tsc', float('nan')):.4f}；"
        f"每 scene 区域数均值：{agg.get('n_regions_mean', float('nan')):.2f}"
    )
    L.append("")

    L.append("## 逐 scene")
    L.append("| scene | n_regions | tsc | horizon 数 |")
    L.append("|---|---|---|---|")
    for r in eval_res.get("per_scene", []):
        L.append(
            f"| {r['scene_id']} | {r['n_regions']} | {r['tsc']:.4f} | {len(r['per_horizon'])} |"
        )
    L.append("")

    L.append("## 评测口径（v0，README 全文）")
    L.append("- pred4 = UnknownHead 四态 argmax，未知体素由 pred_occ（sigmoid 阈值 0.5）接管："
             "unknown_voxels = (argmax==3) ∪ pred_occ。")
    L.append("- stratified_report：vis=None（synthetic mask 全可见）；"
             "range_edges 由配置给出，默认不分区。")
    L.append("- coverage_diversity：每 horizon K 个样本（K≥3 用 sample_topk）。")
    L.append("- nll_ecal：未知占据二分类概率 vs future GT，bins_by=percep_unc 展平取已知区。")
    L.append("")

    L.append("## 已知限制（v0）")
    for s in _LIMITATIONS:
        L.append(f"- {s}")
    L.append("")
    return "\n".join(L)


_LIMITATIONS: tuple = (
    "L_occ 只对当前帧未知区域 bbox∩mask_local 的体素做重建监督，区域外未来新出现的未知无监督。",
    "L_temp 为相邻 horizon 概率网格 L1 差（简单时序正则），非契约描述的显式重叠负相关。",
    "L_geo 恒为 0（几何先验占位，未实现）。",
    "RegionEncoder 直接编码 GT 体素（非分布），z1 为确定性压缩；未来接入 VAE/扩散先验时可换。",
    "CFM 训练用闭式 OT 损失（loss_ot），flow_steps 仅采样用。",
    "单 scene 内区域独立成流，未做跨区域联合条件；运动特征为场景级统计（L=2*C'+2）。",
    "真实数据路径（Occ3D labels.npz / nuScenes future box）未接入：io.occ3d_loader 可加载语义与"
    "mask_camera，future_unknown_gt 需后续管道填充。",
    "评测 pred4 的'接管'口径为 v0 简化（无形态学膨胀/scipy），后续可做 dilated 接管。",
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="uof.cli.smoke", description="UOF 冒烟门禁（train+eval 一体）")
    ap.add_argument("--config", required=True, help="配置路径，如 configs/smoke.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
        if args.seed is not None:
            cfg["seed"] = args.seed
        if args.epochs is not None:
            cfg["epochs"] = args.epochs
        run_id = f"smoke_{time.strftime('%Y%m%d_%H%M%S')}"
        cfg["run_id"] = run_id
        device = torch.device(cfg.get("device", "cpu"))
        set_seed(int(cfg.get("seed", 0)))

        run_dir = results_dir(cfg) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        scenes = build_dataset(cfg)
        model = UOFTrainableModel(cfg).to(device)
        loader = SceneLoader(scenes, batch_size=int(cfg.get("batch", 2)),
                             seed=int(cfg.get("seed", 0)))
        print(f"[smoke] run_id={run_id} scenes={len(scenes)} "
              f"grid={tuple(cfg.get('grid_size', []))} T={cfg.get('T')} "
              f"T_fut={cfg.get('T_fut')} epochs={cfg.get('epochs')} device={device}")

        train_log = fit(model, loader, cfg, device)

        print("[smoke] evaluating ...")
        eval_res = evaluate(model, scenes, cfg, device)

        ckpt = {
            "state_dict": model.state_dict(),
            "config": cfg,
            "train_log": train_log,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        torch.save(ckpt, run_dir / "model.pt")

        md = _render_report(cfg, train_log, eval_res, run_id)
        (run_dir / "report.md").write_text(md, encoding="utf-8")
        payload = {"run_id": run_id, "config": cfg, "train_log": train_log,
                   "evaluation": eval_res}
        (run_dir / "report.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

        print(f"\n[smoke] 门禁通过：report.md / report.json / model.pt 已生成于 {run_dir}")
        agg = eval_res.get("aggregate", {}).get("per_horizon", {})
        for h, m in agg.items():
            print(f"[smoke] h={h} iou={_fmt(m.get('iou'))} recall={_fmt(m.get('recall'))} "
                  f"precision={_fmt(m.get('precision'))} nll={_fmt(m.get('nll'))} "
                  f"ece={_fmt(m.get('ece'))}")
        print(f"[smoke] tsc={eval_res['aggregate'].get('tsc', float('nan')):.4f}")
        return 0
    except Exception as e:  # noqa: BLE001 —— 冒烟门禁：任何异常 exit≠0
        print(f"[smoke] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())