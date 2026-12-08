# UOF 项目契约（PROJECT CONTRACT）— 2026-12-02 v1.0

## 0. 项目一句话
Open-World 未知物体未来占据预测（codename: UOF）。
输入：多帧多视角感知特征（Occ3D 风格体素网格/特征，可退化为单帧）。
输出：(a) 当前帧未知物体占据（LOCO + GO 定义）；(b) 未来 T_fut 个时刻的未知占据分布（条件流匹配），
并显式建模"感知不确定性"作为生成条件（感知 vs 运动不确定性解耦为论文核心，v0 先把接口与可训练闭环立起来）。
本项目代码目标：先把"数据→感知→未来生成→评测→冒烟"全链路用合成数据跑通，真实数据（Occ3D/Cam4DOcc 口径）随后接入。

## 1. 目标数据结构（全模块统一，读我写的这一节再动手）
体素网格 (X, Y, Z)。默认 Occ3D 配置 [200,200,16] @ voxel 0.4m、range [-40,-40,-1,40,40,5.4]；
smoke 配置 [32,32,8]。张量布局：历史特征 (T, C, X, Y, Z)；标签/掩膜 (X, Y, Z)。

核心 dataclass：`src/uof/io/scene.py` 的 SceneData（本契约的唯一数据交换格式）：
- semantics:   np.int64 (X,Y,Z)    Occ3D 类索引 0..17（见 §2）
- mask_camera: bool (X,Y,Z)        评测可见性掩膜（Occ3D mask_camera；synthetic 全 True）
- unknown_gt:  bool (X,Y,Z)        未知占据 GT = (held_out 类体素) ∪ (GO 体素)
- features:    np.float32 (T,C,X,Y,Z) | None   感知特征（synthetic 由 fixture 生成）
- future_unknown_gt: list[bool (X,Y,Z)] 长度 T_fut   未来 t+k 未知占据 GT（变换到 t=0 ego 系）
- ego_poses:   np.float64 (T+T_fut, 7) | None   (x,y,z,qw,qx,qy,qz)，t=0 为原点
- meta:        dict  scene_id / ts / voxel_size / range_cfg / held_out_class / T / T_fut / C

四态标签（io/loco.py 产出，全链路唯一监督口径）：
0=free, 1=background, 2=known_thing, 3=unknown_thing
映射规则：held_out 类 ∪ GO(0) → 3；thing 类(除 held_out、GO) → 2；stuff 类(11..16) → 1；free(17) → 0。

## 2. Occ3D 18 类索引表（写死在 io/occ3d_loader.py 的常量里）
0 others(GO), 1 barrier, 2 bicycle, 3 bus, 4 car, 5 construction_vehicle,
6 motorcycle, 7 pedestrian, 8 traffic_cone, 9 trailer, 10 truck,
11 driveable_surface, 12 other_flat, 13 sidewalk, 14 terrain, 15 manmade,
16 vegetation, 17 free
LOCO 可留出类（默认 held_out_class=9 trailer）：{2 bicycle, 5 construction_vehicle, 6 motorcycle, 9 trailer}

## 3. 目录与模块边界（每个子代理只写自己的包，接口照 §4）
unknown_occ_forecast/
  configs/smoke.yaml
  src/uof/
    __init__.py
    io/        occ3d_loader.py  loco.py  future_gt.py  synthetic.py  cc.py  scene.py
    perception/temporal_encoder.py  unknown_head.py  uncertainty.py  prompt_bank.py
    forecast/  regions.py  conditioning.py  cfm.py  sampler.py  decoder.py
    eval/      metrics.py  calibration.py
    train/     losses.py  trainer.py
    cli/       train.py  eval.py  smoke.py
  tests/       test_loco.py  test_future_gt.py  test_cfm.py  test_metrics.py  test_smoke.py
  README.md（集成代理写）

## 4. 模块接口（签名必须一致；类型注解是强制的）

io/scene.py:        `SceneData` dataclass（§1 字段）；字段名不得改动。
io/cc.py:           `label_components(mask: np.ndarray (X,Y,Z) bool) -> np.ndarray (X,Y,Z) int`，26 邻域、纯 numpy（禁止 scipy）。
io/occ3d_loader.py: `OCC3D_CLASSES: tuple[str,...]`（18 元组）；`load_occ3d(path: str) -> SceneData`（labels.npz 键 semantics/mask_camera；文件缺失抛 FileNotFoundError 并提示路径）。
io/loco.py:         `make_loco_labels(semantics (X,Y,Z), held_out: int) -> (four_state (X,Y,Z) int, unknown_gt (X,Y,Z) bool)`
io/future_gt.py:    `build_future_unknown(sc: SceneData, ego_transforms: list[(4,4)]) -> list[bool (X,Y,Z)]`；语义：把未来帧未知对象 box（synthetic 由 fixture 直接给真值体素）变换到 t=0 并体素化，v0 支持 synthetic 真值路径，真实 nuScenes 路径留 TODO（lazy import nuscenes devkit）。
io/synthetic.py:    `make_synthetic_scene(seed: int, cfg: dict) -> SceneData`；确定性：≥2 个 held_out 类运动 box（含一个会变道/急停的）+ 2 个已知类 box + 1 个 GO 块 + 静态 background；future_unknown_gt 用未来时刻真值体素；features 生成简单可辨识模式（如类别 one-hot 沿 T 缓慢变化）。

perception/temporal_encoder.py: `TemporalEncoder(d_in, d_out, T_in).forward(x (T,C,X,Y,Z), mask (X,Y,Z) bool) -> feat (C',X,Y,Z)`（T_in≤T，v0 用 3D Conv+简单时间池或 ConvGRU，禁太大）
perception/unknown_head.py:     `UnknownHead(d_feat, n_state=4).forward(feat (C',X,Y,Z)) -> logits (4,X,Y,Z)`
perception/uncertainty.py:     `PerceptionUncertainty(d_feat).forward(feat) -> (percep_unc (1,X,Y,Z), motion_feat (L,))`；percep_unc∈(0,1)（sigmoid 输出；训练目标 = |pred_unknown−gt_unknown| 逐体素，v0 可加遮挡/距离调制项）；motion_feat 为场景级运动向量（可从 features 尾部帧差分求，v0 简单统计即可）
perception/prompt_bank.py:     `PromptBank()`：返回 known/unknown/obstacle/risk/free 五组 prompt 的 embedding 占位（(5, D) float），D 可配置，供后续 VLM 对齐（v0 仅占位，不接 VLM）

forecast/regions.py:    `extract_regions(unknown_prob (X,Y,Z), min_voxels: int) -> (region_ids (X,Y,Z) int, n_regions int, crops: list[dict])`，用 io.cc 连通域；crops 记录 bbox 与区域整体特征（含 mean percep_unc）
forecast/conditioning.py: `Conditioning(d_latent, d_cond).forward(c (d_cond,)) -> (gamma (d_latent,), beta (d_latent,))`（FiLM）
forecast/cfm.py:        `CFMNet(d_latent, d_cond)`：`velocity(z (B,d_latent), s (B,1), c (B,d_cond)) -> (B,d_latent)`；`loss_ot(z0, z1, c) -> scalar`（条件最优输运路径，v 目标 = z1−z0）
forecast/sampler.py:    `euler_sample(vnet, z0, c, n_steps=8) -> z1`；`sample_topk(vnet, z0_dist, c, k) -> (k, d_latent)`（z0_dist 为噪声先验）
forecast/decoder.py:    `Decoder(d_latent).forward(z1 (B,d_latent), region_meta, grid_cfg) -> logits (B, X,Y,Z)`（把每个区域解回其 bbox 位置；其余体素 −inf）

eval/metrics.py:    函数签名均为 (pred, gt, **kwargs) -> float/dict：
  `unknown_iou(pred4 (X,Y,Z), gt4) -> (iou, recall, precision)`（3 类 vs 其余）
  `stratified_report(preds, gts, horizons, bins={range, occlusion}) -> dict`（按 距离分箱 × 遮挡/可见性分箱 × horizon 分层的 unknown recall/iou）
  `temporal_consistency(pred_occ_seq (H,X,Y,Z)) -> float`（相邻 horizon 间重叠率均值）
  `chamfer_d(pred_sparse (N,3), gt_sparse (M,3)) -> float`
  `coverage_diversity(samples (K,X,Y,Z), gt (X,Y,Z)) -> dict{cov, div}`（cov=任一样本覆盖 GT 比例；div=样本两两 IoU 均值越低越好）
eval/calibration.py:  `nll_ecal(probs (N,2), labels (N,) bool, bins_by (N,) float, n_bins=10) -> dict{nll, ece, bins}`（按 percep_unc 分箱的 ECE、NLL、可靠性曲线数据）

train/losses.py:     `L_total = λ_fm L_fm + λ_occ L_occ + λ_temp L_temp + λ_geo L_geo`；`compute_losses(batch, model, cfg) -> dict`（L_occ=Dice+CE on unknown_gt；L_temp=相邻 horizon 预测重叠正则（v0 可在解码后算）；L_geo=v0 可置 0 的占位）
train/trainer.py:    `fit(model, train_loader, cfg, device) -> dict`（返回末次 loss/log；最小循环即可，禁引入 pytorch-lightning）
cli/train.py:        `python -m uof.cli.train --config configs/smoke.yaml`：加载 synthetic SceneData → 构建模型 → fit → 存 ckpt 到 results/<run_id>/model.pt
cli/eval.py:         `--checkpoint`：加载后跑 eval/metrics 全集合 → results/<run_id>/eval.json
cli/smoke.py:        `python -m uof.cli.smoke --config configs/smoke.yaml`：synthetic → train ≤3 epoch → eval → 指标落盘 results/smoke_<ts>/report.md + report.json；任何异常 exit≠0

configs/smoke.yaml: 网格 [32,32,8]、voxel 0.2、T=4、T_fut=4、C=6、latent=16、flow_steps=8、epochs=3、batch=2、held_out_class=9、λ 默认 {fm:1, occ:1, temp:0.1, geo:0}。

## 5. 运行与环境规则
- 项目根（WSL）：/home/mkd/project/unknown_occ_forecast；venv python：/home/mkd/project/unknown_occ_forecast/.venv/bin/python（父代理正在装 torch CPU，可能未就绪）。
- 禁止：scipy、matplotlib、pytorch-lightning、mmcv；numpy 2.x 下勿用 __numpy_float 等弃用别名；纯 CPU 必须能跑 smoke。
- 每个模块交付前：`python -m py_compile` 全部文件；若 venv torch 可用则同时跑 pytest（tests/ 里你的部分必须绿）。
- 中文注释；函数 docstring 写明输入输出张量形状。

## 6. 验收（集成代理最终执行，模块代理不必依赖）
`cd /home/mkd/project/unknown_occ_forecast && .venv/bin/python -m uof.cli.smoke --config configs/smoke.yaml` 一次通过，生成 report.md/json；pytest 全绿。
