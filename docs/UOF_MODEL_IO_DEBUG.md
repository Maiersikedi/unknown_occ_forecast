# UOF 模型 I/O、接口与手动调试指南

> 面向「把新数据（如 CARLA）导进来、手动调」的场景。代码根：
> `/home/mkd/project/unknown_occ_forecast`（WSL）/ 服务器 `/mnt/disk3/hezhh/uof/unknown_occ_forecast`。

---

## 1. 一条数据长什么样（npz = 一帧/一个样本）

`load_dataset_dir(dir)` 扫目录里所有 `*.npz`，文件名须是 `<scene>__<token>.npz`（决定 scene_id `scene/token`）。

| npz key | shape | dtype | 是什么 |
|---|---|---|---|
| `semantics` | (200,200,16) | int16 | **Occ3D 17 类 index 0..16 + free=17**（0=others,1=barrier,2=bicycle,3=bus,4=car,5=construction_vehicle,6=motorcycle,7=pedestrian,8=traffic_cone,9=trailer,10=truck,11=driveable_surface,12=other_flat,13=sidewalk,14=terrain,15=manmade,16=vegetation,17=free） |
| `four_state` | (200,200,16) | uint8 | 0 free / 1 background / 2 known_thing / 3 unknown_thing |
| `unknown_gt` | (200,200,16) | bool | = four_state==3（held-out 类 ∪ GO） |
| `future_unknown_gt` | (4,200,200,16) | uint8 | 未来 4 个 horizon 的 unknown（**训练/评测的主目标**） |
| `history_semantics` | (4,200,200,16) | int16 | t0 前 4 帧的 semantics（已对齐到 t0 ego 系） |
| `mask_camera` | (200,200,16) | bool | 可见性掩膜（GT 输入的 mask） |
| `ego_poses` | (4,4) | float64 | 可选（CARLA 转换会带） |

+ 目录里可选 `manifest.json`：
  - `{"held_out": "construction_vehicle"}`（**必须有！** `load_dataset_dir` 靠它设置
    `sc.meta["held_out_class"]` → make_loco_labels。缺了 → model.perceive 默认 9=trailer，
    就是我们刚修的 bug）
  - 也支持 `{"meta": {"held_out": "..."}}`（`dataset_occ3d_full` 是这种格式）

**数据量测**：`dataset_s1_val` 5419 帧（150 val scene）、`dataset_val300` 300 帧、
`dataset_s1_train3k`/`train4k`、`dataset_danger301`（301 个 danger 窗口）、
`dataset_ho_{bicycle,motorcycle,trailer}_val` 5419 帧（多 held-out 类）、`dataset_ho_*_val300`。

---

## 2. 模型输入（张量级）

```
npz -> SceneData(semantics, mask_camera, unknown_gt, future_unknown_gt, features=None, ego_poses)
   ↓  make_history_features(sc, t_hist=4, n_classes=18)        # (4,18,200,200,16) float one-hot
   ↓  TemporalEncoder                          (fc: conv3d 空间 3x3, 时间 softmax 加权)
      feat = temporal_encoder(features (T,C,X,Y,Z), mask)      -> feat (16,200,200,16)
   ↓
   ├─ UnknownHead(feat)   -> logits4 (4,200,200,16)  -> p_unk = softmax(logits4)[3] (200,200,16)
   ├─ PerceptionUncertainty(feat) -> percep_unc (1,200,200,16) [0,1], motion_feat (34,)
   ↓
   └─ extract_regions(p_unk) -> crops list（n_regions 个 dict）
        crop: {id, bbox(slice×3), bounds, size(sx,sy,sz), n_voxels,
               mean_unknown_prob, mean_percep_unc, mask_local(sx,sy,sz) bool}
   ↓  for k = 1..4 （T_fut）:
        c = make_horizon_cond(crops, motion_feat, k, T_fut, d_latent=16, device)
            c (n_regions, 53): [rho_bar, frac, k/T_fut, motion_feat(34), zeros(16 placeholder)]
        z0 ~ U(-1,1)^16 (z1_norm=True) 或 N(0,1)
        z1 = euler_sample(model.cfm, z0, c, n_steps=8)     -> (n_regions, 16)
        logits = model.decoder(z1, {"crops": crops}, {"grid_size":(200,200,16)})
        prob_grid = sigmoid(decoder.combine(logits))       -> (200,200,16)
        pred_occ  = prob_grid > 0.5                        -> (200,200,16) bool
```

- `z1_norm` 与 `z0` 配对：`_z0_fn(cfg, device)` 会自动选（U(-1,1)）。
- 输入里**没有** class label 的「类别名称」；类号即 index（见上表）。
- 训练 target：`four_state` → 四态 CE + 未知类 BCE/Dice（`_cls_loss`）；
  `future_unknown_gt` → fm/occ/temp（z1 目标 = 未来 GT 经 RegionEncoder 编码）；
  `unknown_gt` → unc 的 `|p_unk − unknown_gt|` 监督。

---

## 3. 模型输出（`model.perceive` 的 dict）

调用：
```python
per = model.perceive(sc, device, min_voxels=8, thresh=0.5, thresh_fallback=0.3)
```
返回 keys：
- `feat` (16,200,200,16) tensor（带梯度）
- `logits4` (4,200,200,16) → `argmax(0)` 就是四态预测
- `p_unknown` (200,200,16) float32 numpy（softmax[3]，detached）
- `percep_unc` (200,200,16) float32 numpy（ρ）
- `motion_feat` (34,) float32
- `four_state`/`unknown_gt`（**按 `sc.meta["held_out_class"]` 重算的**，见 bug）
- `n_regions` int, `crops` list, `region_ids` (int64), `mask_np`, `p_unknown`
- `region_ids`：0 无区域，区域 i+1 对应 crops[i]

推理后按 horizon 的输出（分别存/看）：`z1 (n_regions,16)`、`prob_grid (200,200,16)`、
`pred_occ (200,200,16) bool`、`pred4 (200,200,16)`（= argmax4==3 ∪ pred_occ 的「接管口径」）。

评测指标（`uof.cli.eval.evaluate_scene` 的返回）：
`per_horizon[k] = {iou, recall, precision, cov, div, nll, ece, gt_unknown, pred_occ_unknown}`；
`aggregate.tsc`（相邻 horizon 的 IoU 一致性）；
其中 `iou/recall/precision` 是 `unknown_iou(pred4, gt4=per["four_state"])`；
`nll/ece` 是 `_nll_eval(combined_logits, prob_grid, gt_fut)`（对 `future_unknown_gt`）。

---

## 4. 接口（可直接复制跑）

### 4.1 加载一帧 + 看标签

```python
import sys, numpy as np
sys.path.insert(0, "/home/mkd/project/unknown_occ_forecast/src")
from uof.train.dataset import load_dataset_dir, make_history_features

_, scenes = load_dataset_dir("/mnt/disk2/hezhh/dataset_val300", val_split=None)  # 300 scenes
sc = scenes[0]
print(sc.semantics.shape, sc.four_state.shape if hasattr(sc, "four_state") else "(no attr; 由 perceive 重算)")
sc.features = make_history_features(sc, 4, 18)   # (4,18,200,200,16)
print("held_out_class =", sc.meta.get("held_out_class"), "(=5 才是 construction_vehicle)")
print("unknown_gt sum:", int(sc.unknown_gt.sum()), "future sums:", [int(x.sum()) for x in sc.future_unknown_gt])
```

### 4.2 模型 forward（单帧，手动看）

```python
import torch, yaml
from uof.train.model import UOFTrainableModel

cfg = yaml.safe_load(open("configs/train_occ3d.yaml"))
dev = torch.device("cuda:0")
ck = torch.load("results/clean_g3b/model.pt", map_location="cpu", weights_only=False)
model = UOFTrainableModel(cfg).to(dev)
model.load_state_dict(ck["state_dict"], strict=False); model.eval()

with torch.no_grad():
    per = model.perceive(sc, dev, min_voxels=8, thresh=0.5, thresh_fallback=0.3)
print("n_regions", per["n_regions"], "p_unknown mean", float(per["p_unknown"].mean()))
print("argmax4 hist", np.bincount(per["logits4"].argmax(0).cpu().numpy().ravel(), minlength=4))
```

### 4.3 手跑一个 horizon 的 CFM decode

```python
from uof.train.losses import make_horizon_cond
from uof.forecast import euler_sample
from uof.cli.eval import _z0_fn

crops = per["crops"]; n = per["n_regions"]
c_b = make_horizon_cond(crops, per["motion_feat"], 1, 4, 16, dev)      # (n, 53)
z0 = _z0_fn(cfg, dev)((n, 16))
z1 = euler_sample(model.cfm, z0, c_b, n_steps=8)
logits = model.decoder(z1, {"crops": crops}, {"grid_size": (200,200,16)})
prob  = torch.sigmoid(model.decoder.combine(logits)).cpu().numpy()   # (200,200,16)
pred  = prob > 0.5
gt    = np.asarray(sc.future_unknown_gt[0], bool)
from uof.eval.metrics import unknown_iou  # 或直接算 binary IoU
tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum()
print("h1 IoU", tp / max(tp+fp+fn, 1), "recall", tp / max(tp+fn,1), "precision", tp/max(tp+fp,1))
```

### 4.4 整场景评测 / 损失 / CLI

```python
from uof.cli.eval import evaluate_scene
with torch.no_grad():
    res = evaluate_scene(model, sc, cfg, dev)   # dict: per_horizon / tsc / ...

from uof.train.losses import compute_losses
out = compute_losses([sc], model, cfg, dev, epoch=1)   # dict: fm/occ/temp/unc/cls/total
```

```bash
# 评测（写 eval.json 到 checkpoint 同目录）
python3 -m uof.cli.eval --config configs/train_occ3d.yaml --checkpoint results/clean_g3b/model.pt \
   --dataset-dir /mnt/disk2/hezhh/dataset_val300 --device cuda:0

# 训练
python3 -m uof.cli.train --config configs/train_occ3d.yaml --dataset-dir /mnt/disk2/hezhh/dataset_s1_train4k \
   --device cuda:0 --epochs 36 --run-id my_run

# 危险子集评估 / 挖危险窗口
python3 scripts/eval_danger.py --config configs/train_occ3d.yaml --checkpoint results/clean_g3b/model.pt \
   --danger results/danger_val_full.json --dataset-dir /mnt/disk2/hezhh/dataset_danger301 \
   --annotations /home/hezhh/datasets/annotations.json --out results/danger_eval_x.json --device cuda:0
python3 scripts/mine_danger.py --annotations /home/hezhh/datasets/annotations.json \
   --dataset-dir /mnt/disk2/hezhh/dataset_s1_val --out results/danger_val_full.json --split val

# 建数据集（换 held-out 类）
python3 -m uof.cli.dataset --mode real --gts-root /mnt/disk3/hezhh/gts_ho_val \
   --annotations /home/hezhh/datasets/annotations.json --held-out bicycle \
   --out /mnt/disk2/hezhh/dataset_ho_bicycle_val
```

---

## 5. 手动调试 checklist（按顺序）

1. **数据**：`z = np.load(path)` → 确认 6 键存在；`semantics.max() <= 17`（不能出现 18）；
   `four_state==3` 的体素 == `unknown_gt.sum()`；`manifest.json` 的 `held_out` 存在。
2. **meta**：`load_dataset_dir` 后 `sc.meta.get("held_out_class")` 应为 5（c-v）或相应类号；
   缺 → 会回到 9=trailer（**已修：现在从 manifest 读；没有 manifest 的目录要补**）。
3. **features**：必须 `sc.features = make_history_features(sc, 4, 18)`（`load_dataset_dir` 不会自动设）。
4. **shapes**：`per["logits4"].shape == (4,200,200,16)`；`per["crops"]` 长度 == `per["n_regions"]`；
   `c_b.shape == (n_regions, 53)`；`z1.shape == (n_regions,16)`。
5. **设备**：`model.to(device)`、`sc.features` 会在 perceive 里转 tensor；`z0` 由 `_z0_fn(cfg, device)` 给。
6. **随机性**：flow 的 `z0` 随机 → 同一 checkpoint 两次 eval 会有差（我们见过 IoU .6166 vs .6062、
   NLL .5778 vs .7219）→ 多跑几次看 mean±std，不要拿单次差异下结论。
7. **早停选 epoch**：`--epochs 36` 会跑满再按 train total 最低的 epoch 回载 `model.pt`；每轮
   checkpoint 在 `results/<run>/checkpoints/epoch_XX.pt`；要单独评某个 epoch 就 `--checkpoint .../epoch_XX.pt`。
8. **不覆盖 eval.json**：`uof.cli.eval` 的输出路径 = checkpoint 同目录的 `eval.json`；
   想保留旧的先把 `eval.json` 备份，或把 ckpt 拷到新目录（如 `results/zs_bicycle_g3b/`）再评。
9. 跑测试：`cd /home/mkd/project/unknown_occ_forecast && .venv/bin/python -m pytest tests/ -q` → 133 passed。

---

## 6. 你新数据（CARLA）的接入点

- 转换脚本产出同样是这 6 键 + `manifest.json(held_out)` → 直接 `load_dataset_dir` 可用。
- 训练混合池：`dataset_mix`（symlink 到 nuScenes + CARLA 的 npz，manifest held_out 同 c-v）。
- **注意**：CARLA 的「未知」是 `Static/Dynamic → occ3d class 0 (GO)`（我们不是把 CARLA 车辆当 unknown），
  若要造「未知车辆」需在 `carla/carla_seq_to_uof.py` 的 `CARLA_TO_OCC3D` 里把对应 CARLA 类映射成 0。
- 评估时 CARLA 数据必须单独报告（source=carla），不要混进真实 val 指标。
