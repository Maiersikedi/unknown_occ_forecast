# UOF —— 未知物体未来占据预测（unknown_occ_forecast）

**一句话**：Open-World 未知物体未来占据预测 —— 输入多帧多视角感知特征（Occ3D 风格体素特征，
v0 用合成场景），输出 (a) 当前帧未知物体占据（四态分类，LOCO+GO 口径）与感知不确定性；
(b) 未来 T_fut 个时刻的未知占据分布（区域级稀疏潜变量 + 条件流匹配 CFM），
显式地把"感知不确定性"作为生成条件（感知 vs 运动不确定性解耦是论文核心，v0 先把接口与
可训练闭环立起来，全程纯 CPU 可跑通冒烟）。

## 目录

```
unknown_occ_forecast/
  configs/smoke.yaml        冒烟配置（契约 §4 规格）
  src/uof/
    io/        数据层：SceneData 统一数据格式 / Occ3D 加载 / LOCO 四态 / 合成场景 / 未来 GT / 连通域
    perception/ 感知层：TemporalEncoder / UnknownHead / PerceptionUncertainty / PromptBank
    forecast/  预测层：区域提取 / 条件构造(FiLM) / CFM / ODE 采样 / 解码 / RegionEncoder
    eval/      评测层：unknown_iou / stratified_report / temporal_consistency / coverage_diversity / nll_ecal
    train/     训练层：UOFTrainableModel 装配 / compute_losses 损失合成 / fit 最小训练循环
    cli/       命令行：cli.train / cli.eval / cli.smoke / cli.dataset（M1 数据集构建）
  tests/        单元测试（io/perception/forecast/eval/train 冒烟）
  README.md
```

## 运行（WSL venv，纯 CPU）

```bash
cd /home/mkd/project/unknown_occ_forecast
.venv/bin/python -m pytest tests/ -q                        # 全链路单测

.venv/bin/python -m uof.cli.train --config configs/smoke.yaml   # 训练 -> results/<run_id>/model.pt
.venv/bin/python -m uof.cli.eval  --config configs/smoke.yaml \
    --checkpoint results/<run_id>/model.pt                     # 评测 -> results/<run_id>/eval.json
.venv/bin/python -m uof.cli.smoke --config configs/smoke.yaml   # train+eval 一体 -> results/smoke_<ts>/report.{md,json}

# M1 数据集构建（LOCO+GO，见下节）
.venv/bin/python -m uof.cli.dataset --mode dry-run --out results/dataset_dryrun --n-scenes 3
.venv/bin/python -m uof.cli.dataset --mode real --occ3d-gts <gts_dir> --nusc-root <nuscenes_dir> \
    --held-out construction_vehicle --out results/dataset_loco_cv --split val
```

## 四模块使用法（接口真源 = 代码 docstring + PROJECT_CONTRACT.md §4）

### io —— 数据
```python
from uof.io import make_synthetic_scene
sc = make_synthetic_scene(seed=0, cfg={"grid_size": (32, 32, 8), "T": 4, "T_fut": 4, "C": 6})
# sc: SceneData（semantics / mask_camera / unknown_gt / future_unknown_gt / features / meta）
from uof.io import load_occ3d, make_loco_labels, build_future_unknown
four, unk = make_loco_labels(sc.semantics, sc.meta["held_out_class"])  # 四态 (X,Y,Z)
```

### perception —— 感知编码
```python
from uof.perception import TemporalEncoder, UnknownHead, PerceptionUncertainty
enc  = TemporalEncoder(d_in=6, d_out=16, T_in=4)   # (T,C,X,Y,Z)+mask -> feat (16,X,Y,Z)
head = UnknownHead(d_feat=16)                       # feat -> logits4 (4,X,Y,Z)
unc  = PerceptionUncertainty(d_feat=16)             # feat -> (percep_unc (1,X,Y,Z), motion_feat (L,))
loss_unc = unc.uncertainty_loss(feat, logits4, unknown_gt, mask_camera)
```

### forecast —— 区域 + 条件流匹配
```python
from uof.forecast import extract_regions, make_cond, CFMNet, euler_sample, Decoder, RegionEncoder
region_ids, n, crops = extract_regions(p_unknown, min_voxels=8, region_meta={"percep_unc": unc_map})
c   = make_cond(percep_unc_mean, motion_feat, unknown_frac, d_latent)  # (3+L+d_latent,)
net = CFMNet(d_latent, d_cond)
z1  = RegionEncoder(d_latent)(crops, future_unknown_gt[k])   # (B, d_latent)，未来占据压缩
loss_fm = net.loss_ot(torch.randn_like(z1), z1, c)           # 训练用闭式 OT
zs  = euler_sample(net, torch.randn(d_latent), c, n_steps=8) # 采样用欧拉
logits = Decoder(d_latent)(zs[None], {"crops": crops}, {"grid_size": (X, Y, Z)})
```

### eval —— 评测（纯 numpy）
```python
from uof.eval import unknown_iou, stratified_report, temporal_consistency, coverage_diversity, nll_ecal
iou, rec, prec = unknown_iou(pred4, gt4)
report = stratified_report(preds, gts, horizons=[1, 2, 3, 4], vis=None, grid_cfg={...})
tsc    = temporal_consistency(pred_occ_seq)   # (H,X,Y,Z) bool
cd     = coverage_diversity(samples, gt)      # samples (K,X,Y,Z) bool -> {cov, div}
ne     = nll_ecal(probs, labels, bins_by, n_bins=10)
```

### train —— 训练闭环（集成：cli 内部使用）
```python
from uof.train import UOFTrainableModel, compute_losses, fit, SceneLoader
model  = UOFTrainableModel(cfg)
losses = compute_losses([sc1, sc2], model, cfg)   # -> {"total": tensor, "fm":..., "occ":...}
log    = fit(model, SceneLoader(scenes, batch_size=2), cfg)
```


## M1 数据集构建（LOCO+GO）

目标：把 Occ3D-nuScenes 加工成本项目监督口径 —— 四态标签（held_out ∪ GO = 未知）+
未来 T_fut 帧未知占据 GT（t=0 ego 系，Cam4DOcc 口径 v1）+ 数据集统计卡。

- **dry-run 模式**（无真实数据也可跑通全管线）：`make_synthetic_scene(seed=i)` 逐 scene
  加工，产出 npz（semantics / mask_camera / unknown_gt / four_state / future_unknown_gt /
  features / ego_poses）+ `manifest.json` + `dataset_card.md`。
- **real 模式**：`--occ3d-gts`（Occ3D-nuScenes gts 目录，labels.npz 以 sample token 命名）+
  `--nusc-root`（nuScenes v1.0 目录）。未来未知 GT 由 `io/future_gt.build_future_unknown_nuscenes()`
  生成：**无 devkit 依赖**，直接解析 category/sample/sample_data/sample_annotation/ego_pose JSON，
  把未来 keyframe 的 held-out 类 box 经 t=0 ego 逆变换体素化（8 角点旋转变换 + 轴对齐膨胀）；
  GO 块无 box，按世界静止（`static_go_voxels` 平移复制）。留出类映射见
  `io/future_gt.OCC3D_TO_NUSCENES_CATEGORY`（trailer/construction_vehicle/bicycle/motorcycle）。
- **当前状态**：dry-run 已验证（`results/dataset_dryrun/`，55 测试全绿含真实路径几何单测
  用伪造 nuScenes JSON 树验证）；real 模式代码就绪但**需真实数据**（nuScenes 学术许可 +
  Occ3D gts，本机尚无）——首次运行前请确认 split 与 token 命名匹配。

## 评测口径约定

- **四态标签**（io/loco.py 全链路唯一监督口径）：0=free、1=background、2=known_thing、
  3=unknown_thing。映射：held_out 类 ∪ GO(0) → 3；thing 类（除 held_out、GO）→ 2；
  stuff 类（11..16）→ 1；free(17) → 0。
- **pred4 构造（v0）**：pred4 = UnknownHead 四态 argmax，未知体素由 pred_occ
  （解码 sigmoid 概率 > 0.5）接管：`unknown_voxels = (argmax==3) ∪ pred_occ`。
- **区域提取（v0 三级兜底）**：契约口径 `p_unknown > 0.5`（`region_thresh`）→
  弱分类器早期降级 `region_thresh_fallback=0.3` → 仍无区域时用四态 argmax 投票
  （argmax==3 的 0/1 图，仍按 thresh=0.5 交 `extract_regions`）。
  兜底目的是保证"区域→CFM"链路在 3 个 optimizer step 内真的转起来、评测各
  horizon pred/gt 非空；两档阈值与 argmax 全空则"掉点不崩"，指标照常输出。
- **synthetic**：mask_camera 全可见 → `stratified_report(..., vis=None)`，遮挡维度坍缩为 "any"。
- **real Occ3D**：mask_camera 真实可见性掩膜 → 传入 `vis=mask_camera.astype(float)` 且
  `occ_edges=[0.5]`（可见/遮挡二分）；future_unknown_gt 需真实数据管道填充（TODO）。
- **coverage_diversity**：每 horizon K 个解码样本（`eval_samples`，≥3 走 `sample_topk`）。
- **nll_ecal**：未知占据二分类概率 vs future GT，`bins_by = percep_unc 展平（取已知区）`。

## 已知限制（v0）

- L_occ 只对"当前帧未知区域 bbox ∩ mask_local"体素做重建监督；区域外未来新出现的未知无监督。
- L_cls = 四态加权 CE + 未知类二值 Dice+BCE（后者即契约"L_occ=Dice+CE on unknown_gt"
  的当前帧口径，保证 p_unknown 早期可用于区域提取；区域为空时 fm/occ/temp 不产生梯度，
  链路靠 cls/unc 自举）。
- L_temp 为相邻 horizon 概率网格 L1 差（简单时序正则），非显式重叠负相关。
- L_geo 恒 0（几何先验占位）。
- RegionEncoder 编译 GT 体素（确定性压缩），未来可换 VAE/扩散先验。
- CFM 训练用闭式 OT 损失；flow_steps 仅采样用。
- 区域独立成流，暂无跨区域联合条件；motion_feat 为场景级统计（L=2*C'+2）。
- 真实数据接入点为 io/occ3d_loader.py（加载语义+mask_camera）与 io/future_gt.py
  （nuScenes future box → t=0 → 体素化，已实现为 build_future_unknown_nuscenes()，无 devkit 依赖；
  但未经真实数据端到端验证——本机尚无 nuScenes/Occ3D，首次运行见 M1 节）。
- 多 scene 数据加载为 v0 合成（seed 0..n-1）；时序批量 / 真实数据 / VLM prompt 对齐均未接。

## 依赖与运行环境

numpy / torch（≥2.0，CPU 即可）/ PyYAML；禁止 scipy / matplotlib / pytorch-lightning / mmcv。
包未安装时可用 `pip install -e . --no-build-isolation`（pyproject.toml 已配 pytest pythonpath=src）。