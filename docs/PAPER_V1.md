# UOF: Open-World 4D Occupancy Flow Matching for Unknown-Object Future Occupancy Prediction

**Paper draft v1.0 — 2026-12-08**（S1 oracle 上界阶段定稿；G1/G2/G3 判死实验全部完成）

> **诚实边界（中英对照声明）**：S1 阶段输入为 GT-history-as-input（oracle 特征），全部数字为
> **上界性质**，不代表传感器级性能；"感知不确定性作为条件"在 G2 中**未通过**（负结果），
> 本文如实报告。S2（传感器输入）、多 held-out 类与真实未知稀有类评测为后续工作。
>
> **诚实边界（English）**: S1 uses GT-history-as-input (an oracle); all numbers are **upper
> bounds**, not sensor-level performance. The "perception-uncertainty as conditioning" claim
> **fails its G2 gate** and is reported as a negative result. S2 (sensor input), multi-held-out
> classes and real rare-class evaluation are future work.

---

## Abstract

Predicting the future occupancy of **unknown objects**—objects whose category is outside the
closed label set—is critical for safety in open-world autonomy, yet current 4D occupancy
forecasting is closed-set: everything it predicts must belong to a known class. We frame
**open-world unknown-object future occupancy forecasting** and propose UOF, a region-coupled
sparse latent flow-matching model that injects a trainable perception-uncertainty channel and a
scene-level motion statistic as FiLM conditioning into a conditional flow-matching generator over
per-region latent variables. Supervision follows a four-state taxonomy (free / background /
known-thing / unknown-thing) with unknown = held-out class ∪ static ground objects, and future
targets follow the Cam4DOcc-v1 protocol at 200³@0.4. On Occ3D-nuScenes (850 scenes, 30,749
frames; held-out class construction_vehicle), an oracle-input upper-bound baseline reaches
unknown-occupancy IoU **0.524** / Recall **0.705** / NLL **0.510** / ECE **0.132** across four
future horizons. Beyond the baseline, we contribute **three decision-gate experiments and report
them transparently**: (G1) multi-frame history is necessary (+6.6 recall points over T=1);
(G2) the trainable perception-uncertainty channel **fails** its calibration gate at the region
level (rank correlation −0.23: it learns salience, not risk), so "perception-uncertainty as
conditioning" remains *unsupported*; (G3) a deterministic regression baseline matches or beats
flow matching on recall, NLL and temporal consistency, so we position flow matching as the
*differentiable, samplable mechanism* rather than a standalone selling point. We additionally
report a reproducible long-horizon training recipe (bounded latent, CFM-specific LR, GT-region
bootstrap, loss guards, early-stop selection) with six documented failure modes and their fixes.

**中文摘要**：面向开放世界未知物体（类别在闭集外）的未来占据预测；提出区域级稀疏潜变量
条件流匹配 UOF——只为未知区域生成，用可训练感知不确定性 + 场景运动统计做解耦 FiLM 条件。
在 Occ3D-nuScenes 全量（850 场景、30,749 帧）上建立 S1 oracle 输入的上界基线：未知占据
IoU 0.524 / Recall 0.705 / NLL 0.510 / ECE 0.132。三项判死实验如实报告：G1 多帧历史必要
（Recall +6.6 点）；G2 感知不确定性通道**未通过**校准检验（区域级秩相关 −0.23，学到的是
显著性而非风险），故"感知不确定性作为条件"暂不支持；G3 确定性回归基线在 Recall/NLL/时序
一致性上不弱于 flow——flow 定位为可微可采样的生成机制而非卖点。另给出可复现的长训配方与
六类事故修复记录。

## 1. Introduction

4D occupancy forecasting (predicting future voxel occupancy from a short history) has advanced
rapidly for **closed-set** scenes. Open-world deployment, however, implies encountering objects
that perception cannot classify: construction vehicles on the roadside, out-of-distribution
traffic participants, and statically placed ground objects. If forecasting is trained only on the
closed label set, such objects are either ignored or misattributed, and the system cannot warn
about their future occupancy.

Two difficulties are intertwined:

1. **The open set is not a label problem alone.** Unknown objects are partially observed and
   ambiguous; whether an unseen object is *detected* (perception uncertainty) is conceptually
   different from *where it will move* (motion uncertainty). Generative forecasting models often
   entangle the two: a single stochastic latent absorbs both "I cannot see it well" and "its
   future is multimodal".
2. **4D sparsity.** Unknown objects occupy small, sparse regions of a large 3D volume; dense
   generative models waste capacity, while sparse models must decide *where* to generate.

We address both with a **region-coupled sparse latent flow-matching** design and a **decoupled
uncertainty conditioning** mechanism, and we subject every claim to a decision gate:

- **Region-level representation.** Unknown-occupancy regions are extracted from the current
  frame's perception probability; each region is compressed into a small latent whose target is
  the region's future occupancy (RegionEncoder, end-to-end differentiable). Generation happens per
  region, at the right place and scale.
- **Decoupled uncertainty conditioning.** Each horizon's flow condition contains (i) a
  trainable perception-uncertainty statistic over the region, (ii) a scene-level motion statistic,
  and (iii) a horizon fraction $k/T_{fut}$. *This design is evaluated, not assumed*: G2 tests
  whether the uncertainty channel carries usable calibration information, and reports a negative
  result.
- **Four-state supervision with held-out∪GO protocol.** Unknown = held-out semantic class ∪
  static ground objects (GO); the taxonomy yields free / background / known-thing / unknown-thing
  and unifies the current-frame detector with the future generator.

**Contributions.**

1. **Task + protocol**: open-world unknown-object future occupancy forecasting, with a four-state
   (LOCO+GO) label protocol and Cam4DOcc-v1 future targets at 200³@0.4 — to our knowledge the
   first formulation of this setting.
2. **Method**: region-coupled sparse latent flow matching with decoupled perception/motion
   uncertainty conditioning and a trainable perception-uncertainty channel (whose calibration
   utility is tested and reported as a negative result in G2).
3. **Empirical upper-bound baseline**: a full real-data pipeline (850 scenes, 30,749 frames) and
   an oracle-input baseline reaching IoU 0.524 / Recall 0.705 / NLL 0.510 / ECE 0.132.
4. **Gate-driven evidence**: G1 (multi-frame necessity, positive), G2 (uncertainty calibration,
   negative), G3 (flow vs deterministic regression, mixed) — each reported in §5.
5. **Reproducible training recipe**: bounded latent, CFM-arm LR scaling, GT-region bootstrap,
   loss guards, early-stop selection, with six documented failure modes and fixes.

**Scope.** S1 uses GT-history features (oracle upper bound); the numbers characterize the model
and protocol, not a sensor-level system. S2 (raw sensor input), multi-held-out-class evaluation
and real rare-class statistics are staged next.

## 2. Related Work

**3D occupancy prediction.** Occ3D [Tian et al.] established the camera-based 3D occupancy
benchmark; dense and sparse (query-based) architectures followed. Streaming/4D occupancy
extensions predict the next frame or a short clip. These systems are closed-set by design.

**4D future occupancy / world models.** OccWorld [Zheng et al.] and Cam4DOcc [Ma et al.] predict
future occupancy from videos; OccLLaMA casts forecasting as sequence generation; recent
occupancy world-action models (e.g., OccWAM) couple scene and ego flow. Most model the future as
a dense field and do not expose a perception-vs-motion uncertainty decomposition.

**Open-world / unknown objects.** LOCO-style benchmarks evaluate out-of-distribution objects via
held-out classes; GO protocols inject static unlabeled objects. Neighbouring work is delineated:
TriO (open-world occupancy via tri-perspective), SparseOccVLA, LOPR (RSS 2025) and FreeOcc address
overlapping aspects (open-set occupancy, language-conditioned sparse occupancy, OOD occupancy);
AGO (ICCV 2025) and LOC (2025) study open-world / open-set single-frame occupancy with VLM
grounding and expose open-set metrics (e.g., AUROC/FPR95). None of them, to our knowledge,
forecasts **future occupancy of unknown objects** with a **regional flow-matching generator**
conditioned on an explicit, trainable perception-uncertainty signal — the gap UOF targets. A direct
numeric comparison with these systems is **not possible in our environment**: they consume sensor
images/LiDAR while S1 consumes GT-history features, and our server holds no camera data; we
therefore cite them as related work and keep our comparisons internal (G1/G2/G3).

**Flow matching.** Conditional flow matching / optimal-transport paths (Lipman et al.; Rectified
Flow) provide simulation-free generative training. UOF uses the closed-form OT loss on region
latents and Euler sampling at inference.

## 3. Method

### 3.1 Observation and four-state labels

A scene provides a history of semantic occupancy grids (S1: GT labels; S2: predicted) and camera
visibility masks; grid size is 200×200×16 at 0.4 m. Four-state labels: $0$=free, $1$=background
(stuff), $2$=known-thing, $3$=unknown-thing, where unknown = held-out class ∪ GO. Future unknown
targets $G_k$ ($k=1..T_{fut}$) are the unknown occupancy of future frames transformed into the
$t_0$ ego frame (Cam4DOcc-v1: axis-aligned inflation of 8-corner transformed boxes; GO copied by
static translation).

### 3.2 Perception branch

A temporal encoder fuses the $T$-frame history into a feature volume
$f = \mathrm{TemporalEncoder}(H, M) \in \mathbb{R}^{C'\times X\times Y\times Z}$. Two heads:

- **UnknownHead** produces four-state logits $\ell_4$; the unknown probability
  $p_{unk}=\mathrm{softmax}(\ell_4)_3$ drives region extraction.
- **PerceptionUncertainty** produces a voxel-wise map $\rho$ and a scene motion statistic
  $m\in\mathbb{R}^{L}$, $L=2C'+2$. The intended semantics is "risk" (where prediction will be
  wrong); G2 shows the current channel learns **salience** instead, so its conditioning role is
  reported as unsupported (see §5, G2).

### 3.3 Region extraction and sparse-latent prediction

Regions are extracted from $p_{unk}$ with a three-level threshold chain (0.5 → 0.3 fallback →
four-state argmax vote), filtered by min-voxel count; this keeps the region→flow link alive even
with an early weak detector. For region crops $\{c_r\}$ and future target $G_k$, a RegionEncoder
compresses the region's future occupancy into $z_1\in\mathbb{R}^{d}$ (per-dim tanh to $(-1,1)^d$;
see §3.6). Flow matching is learned per region and per horizon on $\mathcal{L}_{OT}(z_0,z_1)$ with
$z_0\sim\mathcal{N}(0,I)$ (or $U(-1,1)$ when normalized).

**Conditioning.** For horizon $k$ and region $r$,
$$c = \big[\;\bar\rho_r,\; m,\; \kappa,\; \mathbf{0}_{d}\;\big],\quad \kappa = k/T_{fut},$$
where $\bar\rho_r$ is the region-averaged perception uncertainty, $m$ the scene motion statistic,
and $\kappa$ the horizon fraction injected through the scalar slots (FiLM-style conditioning).

### 3.4 Decoding

A decoder maps region latent samples to voxel logits inside the region bbox; region-wise logits are
combined into the grid. $K$ samples per region provide coverage/diversity (sample_topk for $K\ge3$).
For the deterministic-regression ablation (G3), the latent is produced by an MLP
$\hat z_1 = \mathrm{MLP}(c)$ and decoded directly, with no sampling.

### 3.5 Training objective

$$\mathcal{L} = \lambda_{fm}\mathcal{L}_{fm} + \lambda_{occ}\mathcal{L}_{occ}
+ \lambda_{temp}\mathcal{L}_{temp} + \lambda_{geo}\mathcal{L}_{geo}
+ \lambda_{unc}\mathcal{L}_{unc} + \lambda_{cls}\mathcal{L}_{cls},$$
with $\mathcal{L}_{occ}$ a region-masked Dice+BCE on future unknown occupancy,
$\mathcal{L}_{temp}$ an L1 regularizer across adjacent horizons, $\mathcal{L}_{unc}$ the
perception-uncertainty regression (MSE on $|p_{unk}-gt|$; a class-balanced BCE variant was tried
and rejected in G2), and $\mathcal{L}_{cls}$ a weighted CE plus unknown-class BCE+Dice. Default
weights $(\lambda_{fm},\lambda_{occ},\lambda_{temp},\lambda_{geo},\lambda_{unc},\lambda_{cls})
=(1,1,0.1,0,0.1,1)$.

### 3.6 Stability recipe

Long-horizon training of the flow head is unstable with naive settings; we found and fixed:

- **Bounded latent / matched prior.** RegionEncoder outputs are tanh-normalized to $(-1,1)^d$ and
  $z_0$ is drawn $U(-1,1)$, so the OT target $z_1-z_0$ is bounded (without this the velocity field
  diverges).
- **CFM-specific learning-rate scale.** The flow network trains at $0.1\times$ the base LR.
- **GT-region bootstrap.** For the first $N=2$ epochs, region extraction uses GT future-unknown
  connected components as the teacher; afterwards it switches to the perceived probability.
- **Guards.** Per-horizon $\mathcal{L}_{fm}$ clamping, cosine LR decay, abnormal-batch skipping,
  and $L_2$ normalization of the motion statistic; non-finite/large losses abort the step.
- **Early-stop selection.** Per-epoch checkpoints are kept and the epoch with the lowest training
  total is reloaded before evaluation.

## 4. Experiments

**Dataset.** Occ3D-nuScenes 200×200×16 @0.4 m, 850 scenes / 30,749 frames (150 val / 700 train),
held-out class = construction_vehicle, future horizons $T_{fut}=4$ (2 Hz). All frames pass a
six-key specification check (semantics/four_state/unknown_gt/future_unknown_gt/history/mask).

**Model & training.** $T=4$ history, $C=18$ classes, latent $d=16$, $d_{feat}=16$, 8 Euler steps,
batch 1, Adam, base LR $10^{-3}$, $K=4$ eval samples. S1 = GT-history-as-input (oracle), so all
numbers are **upper bounds**. Training/evaluation use disjoint directories (train-only pool vs
val-only 5,419 frames) to bound memory.

**Metrics.** Unknown occupancy IoU / Recall / Precision per horizon; calibration NLL/ECE; temporal
consistency (tsc); coverage/diversity over $K$ samples (the latter undefined for the deterministic
regression, reported as N/A).

**Protocols (all completed in this paper).** G1: single-frame (T=1) vs multi-frame (T=4) history.
G2: perception-uncertainty calibration at the **region granularity** (Spearman + binned NLL/ECE).
G3: flow matching vs deterministic regression.

### 5. Results (S1 oracle upper bound)

**Training rounds** (evaluated on the full 5,419 val frames; h=1; per-horizon variation ≤0.004):

| Round | Schedule | IoU | Recall | Precision | NLL↓ | ECE↓ | tsc |
|---|---|---|---|---|---|---|---|
| R1 | 8 ep × 1,000 frames | 0.5193 | 0.7048 | 0.6665 | 0.5968 | 0.1575 | 0.8123 |
| G1-guard | 30 ep × 1,000 frames + guards | 0.5138 | 0.6921 | 0.6531 | 0.5453 | 0.1466 | 0.7769 |
| G2c | 24 ep × 600 / 3,000-pool + early stop | 0.5168 | 0.7107 | 0.6596 | 0.5174 | 0.1618 | 0.8211 |
| **G3b** | 36 ep × 600 / 4,000-pool + early stop (e11) | **0.5243** | 0.7054 | **0.6745** | **0.5096** | **0.1321** | 0.7618 |
| G3-reg | 24 ep × 600 / 3k-pool, deterministic regression | 0.5112 | **0.7211** | 0.6457 | **0.4080** | 0.1619 | **0.9735** |
| G1-T1 | 24 ep × 600 / 3k-pool, single frame (T=1) | 0.5019 | 0.6448 | 0.6975 | 0.5575 | 0.1451 | 0.8089 |

Per-horizon detail — G2c: IoU 0.5168→0.5206, NLL 0.517→0.488, ECE 0.162→0.148;
G3b: IoU 0.5243→0.5283, NLL 0.510→0.529, ECE 0.132→0.121 (h1→h4).

**G1 — single-frame vs multi-frame history (positive).** With the same pool (3k), schedule
(24 ep, 600/ep) and early-stop construction, T=1 reaches IoU 0.5019 / Recall 0.6448 / Precision
0.6975 / NLL 0.5575 / ECE 0.1451 / tsc 0.8089, versus T=4's 0.5168 / 0.7107 / 0.6596 / 0.5174 /
0.1618 / 0.8211. Multi-frame history buys **+1.5 IoU points and +6.6 recall points**—the recall
gap dominates—while single-frame precision is higher mainly because it predicts fewer unknown
voxels (219 vs 337 at h1; T=4 over-predicts more). The G1 gate passes in favour of multi-frame
input.

**G2 — perception-uncertainty calibration (negative, refined).** Initial voxel-level evaluation
gave a **spuriously high** Spearman ρ=+0.97 between $\rho$ and $|p_{unk}-gt|$, but this is
dominated by the 99% of voxels where both are ≈0 (a trivial rank agreement). At the granularity at
which $\bar\rho_r$ actually enters the conditioning—the **region level**—the correlation **flips to
ρ=−0.23** across 265 val regions: low-uncertainty regions have mean error 0.507 while
high-uncertainty regions have 0.402. The channel has learned a *salience* signal (visually
distinctive regions) rather than a *risk* signal (regions where prediction will fail). Replacing
the MSE target with a class-balanced BCE ("will this voxel be wrong") does not rescue it (ρ falls
to 0.50) and destabilises training (classification-loss explosion from epoch 2), so it was
reverted. Consequently the perception-uncertainty channel **cannot currently be used as a
calibration or conditioning signal**; the G2 gate is *not passed*, and the claim "perception
uncertainty as conditioning" remains unsupported until the channel is redesigned with
error/coverage-rate supervision at region granularity.

**G2-fix attempt — region-level risk supervision (partial).** Following the negative G2 result we
replaced the uncertainty target with a *risk* target: for each region r, the region-mean
$u_r=\mathrm{mean}(\rho)$ over the region voxels (the same $\bar\rho_r$ that enters the
conditioning) is regressed to $t_r=\mathrm{mean}|p^{fut}_{h1}-gt^{fut}_{h1}|$ over the same voxels
(detached; the model's own horizon-1 future prediction error), $L_{risk}=\mathrm{mean}_r(u_r-t_r)^2$
(`unc_risk_weight 1.0`, `lambda_unc 0`). Protocol: the 1,500-frame pool, 10 epochs × 600 (same
budget as the d1500 baseline). Result (val250, 274–305 regions): region-level Spearman goes
**−0.197 (d1500_r00 baseline) → +0.120** (G3b on the same frames: −0.156); the uncertainty no
longer collapses (mean 0.317, std 0.077 vs 0.027/0.020) and the lowest-unc quintile has error
0.420 vs 0.494 in the highest (intermediate boxes non-monotonic: box3 0.512). However, downstream
the gain is not realised: val300 IoU 0.5214 vs 0.5118 (d1500 baseline), but NLL 0.6025 vs 0.5392,
ECE 0.1599 vs 0.1718, tsc 0.698 vs 0.768; and the danger subset gets *worse* (miss 0.883 vs
0.875, IoU 0.062 vs 0.0955, recall 0.121 vs 0.175). So risk supervision makes the channel carry
weak predictive information about future error, but "uncertainty as conditioning" still shows no
benefit downstream; the G2 gate remains open.

**G3 — flow matching vs deterministic regression (mixed).** With the same pool (3k), schedule
(24 ep, 600/ep) and initialisation (resume R1), a deterministic regression head (MLP(c) → ẑ1 with
L2 to z1; single forward at inference) reaches IoU 0.5112 / Recall 0.7211 / Precision 0.6457 /
NLL 0.4080 / ECE 0.1619 / tsc 0.9735, versus flow's 0.5168 / 0.7107 / 0.6596 / 0.5174 / 0.1618 /
0.8211. The regression is *stronger* on recall, NLL and temporal consistency (deterministic
outputs are inherently tsc-consistent), while flow is slightly better on IoU and precision, at the
cost of tsc and per-sample diversity (regression has none; cov/div undefined). This is **not a win
for flow** on single-point metrics: we position flow matching as the *mechanism* (differentiable,
samplable) and the contribution on the region-sparse formulation, and we report the comparison
transparently.

**Danger-subset evaluation (real-data mining, post-hoc; no retraining).** To test whether the
average-case numbers hide a long-tail failure, we mine safety-critical windows from the same 5,419
val frames. For every frame we reconstruct the ego's future path from `annotations.json` ego poses,
compute clearance = min xy distance from `future_unknown_gt` voxels to that path, and flag a window
as *dangerous* when clearance < 2 m or any unknown voxel lies inside a 1.5 m path corridor at any
forecast horizon. **301/5,419 windows (5.6%) are dangerous** (median clearance 0.57 m; 36 scenes).
Over these 301 windows (1,204 frame-horizon pairs), G3b **misses 84.9% (91.0% conditional on
GT-danger pairs)**, **predicts no unknown voxels at all in 54.2% of pairs**, and whenever it does
emit voxels it **over-states clearance in 83.5% of cases** (median predicted clearance 8.18 m vs
GT 0.63 m). Future-unknown IoU is 0.092 (recall 0.155 / precision 0.714); per-horizon IoU falls
0.104→0.078 (recall 0.181→0.128). The deterministic-regression control does not fix it (miss 0.844,
IoU 0.121, recall 0.235, empty 52.6%, optimistic 77.8%).

| 301 dangerous windows (h=1..4 pooled) | G3b (flow) | G3-reg |
|---|---|---|
| danger-miss (all frame-horizon pairs) | 0.849 | 0.844 |
| miss, conditional on GT-danger pairs | 0.910 | 0.905 |
| prediction empty (pred_occ = 0) | 54.2% | 52.6% |
| optimistic: pred clearance > gt clearance | 83.5% | 77.8% |
| clearance error, median | 6.84 m | 7.23 m |
| future-unknown IoU | 0.092 | 0.121 |
| recall / precision | 0.155 / 0.714 | 0.235 / 0.694 |

**Same-metric control (G3b on 301 random non-danger windows).** Mean future-unknown IoU 0.510 /
recall 0.583 / precision 0.760 / clearance-error median 0.35 m. This control mean is inflated: 557
of 1,204 pairs have an *empty* future_unknown_gt and score IoU=1.0 by convention. Restricted to
GT-nonempty pairs the control is IoU 0.115 / recall 0.224 / precision 0.579 (n=647) vs danger
0.084 / 0.147 / 0.712 (n=1,193). Danger windows also contain much smaller GT occupancy (mean 92.7
vs 175.1 voxels/pair; 52% of danger pairs have only 1–20 voxels vs 15% of control pairs).
Size-stratified, danger is *not* harder than control:

| GT future-unknown voxels / pair | danger IoU (n) | control IoU (n) |
|---|---|---|
| 1–20 | 0.021 (631) | 0.053 (182) |
| 21–100 | 0.147 (283) | 0.118 (146) |
| 101–300 | 0.159 (156) | 0.145 (145) |
| ≥301 | 0.165 (123) | 0.152 (174) |

**Interpretation.** The danger-subset failure is real (miss 0.849; 54% of pairs predicted empty;
clearance overstated in 83.5% of non-empty cases) but it is a **small-occupancy** failure: the
danger windows are dominated by 1–20-voxel unknown slivers right on the ego path (recall 0.034 on
those, vs 0.104 for control slivers of the same size), and after controlling for GT size danger is
no harder than control. This motivates safety-critical augmentation / oversampling of small
unknown occupancy near the path — not a claim that the current model is safe. **Caveat on metric
definitions:** future-unknown IoU (pred_occ vs future_unknown_gt) differs from the per-horizon IoU
of the main table (pred4 vs four_state) and must not be compared numerically.

**Danger-augmentation sweep (negative).** We then test whether oversampling mined danger windows
into the training pool rescues the small-occupancy failure. Protocol: 1,500-frame pools (the
largest that fits the node's shared-memory budget during the run) with danger share
0/1/5/10/25% (0/15/75/150/375 windows), identical recipe (10 epochs × 600 samples, seed 0,
early-stop on train total; best epochs 9/8/9/8/8). Evaluation: the 301 danger windows and val300.

| danger share in 1,500-frame pool | 0% | 1% | 5% | 10% | 25% |
|---|---|---|---|---|---|
| danger_miss (all pairs) | 0.875 | 0.869 | 0.865 | 0.871 | 0.863 |
| miss, conditional on GT-danger | 0.939 | 0.931 | 0.927 | 0.934 | 0.925 |
| pred_empty | 0.594 | 0.587 | 0.594 | 0.586 | 0.608 |
| future-unknown IoU (danger) | 0.0955 | 0.0962 | 0.0859 | 0.0938 | 0.0819 |
| recall (danger) | 0.175 | 0.172 | 0.160 | 0.171 | 0.143 |
| precision (danger) | 0.748 | 0.746 | 0.734 | 0.741 | 0.750 |
| val300 IoU (h1) | 0.5118 | 0.5179 | 0.5137 | 0.5181 | 0.5156 |
| val300 NLL (h1) | 0.539 | 0.646 | 0.751 | 0.573 | 0.638 |

**Findings.** (i) No danger share produces a meaningful gain on the danger subset: miss moves by
at most 1.2 points (0.875→0.863 at 25%; not dose-ordered — 10% is worse than 1%), future-unknown
IoU/recall on danger windows do not improve (best IoU 0.0962 at 1% vs 0.0955 at 0%), and at 25%
recall falls 0.175→0.143. (ii) val300 IoU improves slightly (+0.4–0.6 pt) but NLL deteriorates at
every share (0.539→0.646/0.751/0.573/0.638), again without a dose-response. (iii) Single seed and
no confidence intervals → the ≤1-point variations are within noise. **Conclusion:** naive random
oversampling of mined danger windows does not fix the tiny-occupancy failure; targeting the actual
error mode (1–20-voxel near-path slivers) with loss/uncertainty weighting or explicit small-object
oversampling, plus multi-seed replication, remains to be tested.

**Observations.** (i) The oracle-input baseline predicts unknown occupancy at IoU 0.524 / Recall
0.705 on 4 horizons (per-horizon IoU peaks at 0.528 at h4), with NLL 0.510 substantially better
than chance (0.693 for a 50/50 prior) and ECE 0.121–0.132. (ii) Enlarging the training pool
(3k → 4k frames) with early-stop selection improves both detection and calibration over the
8-epoch baseline: IoU 0.5193→0.5243, Precision 0.6665→0.6745, NLL 0.5968→0.5096, ECE
0.1575→0.1321—at the cost of temporal consistency (tsc 0.8123→0.7618). (iii) Predicted unknown
volume exceeds GT (303.6 vs 168.1 voxels/region at h1) in flow runs; the over-prediction is worse
for regression (426.6) — precision, not recall, is the error source. (iv) Coverage/diversity grows
with horizon (div 0.217→0.258), pointing at horizon-conditional sampling as the next target.

**Stability.** Six failure modes were encountered and fixed: full-dataset feature pre-build OOM,
parallel train/eval OOM, late-run velocity-field explosion (fm 0.04→6906), last-epoch overfitting
(cls 1.47→1.51), a fixed-subseed sampling bug (cls 2.1→133), and a late-onset classification-loss
explosion (cls 1.45→163 from epoch 14 while fm stayed ~0.03 because only fm was clamped).
Early-stop selection recovered healthy weights (e.g., epoch 11 of 36 for G3b); the final pipeline
trains 30+ epochs with no NaNs, OOM, or skipped batches.

### 6. Limitations

- **Oracle input.** S1 uses GT-history features; numbers are upper bounds. S2 must re-evaluate
  under sensor noise.
- **Future GT conventions.** Cam4DOcc-v1 (axis-aligned inflation, static GO approximation)
  introduces smearing/rotation error for moving objects.
- **Perception-uncertainty channel (G2).** Original target learns salience, not risk; a
  risk-supervised variant (region-level future-error target) flips region Spearman −0.197→+0.120
  but yields no downstream gain (danger IoU .062 vs .0955; NLL worse). Claim still unsupported.
- **Flow matching not justified on point metrics (G3).** Its value must be argued on multimodal
  coverage; we report the mixed result rather than hiding it.
- **Single held-out class.** S1 isolates construction_vehicle; multi-held-out generalization and
  GO-only ablations are pending.
- **Rare true-unknown classes.** Eval-only lidarseg rare classes are extremely sparse; per-class
  statistics are noisy.
- **Long-tail danger windows.** On the 301 mined dangerous windows (5.6% of val) G3b misses 91% of
  GT-danger frame-horizon pairs (54% empty predictions); the failure concentrates on 1–20-voxel
  unknown slivers near the path (after controlling GT size, danger ≈ control).
- **Danger-window oversampling does not fix it.** In a 5-point sweep (0–25% danger windows in a
  1,500-frame pool, single seed) danger miss moves ≤1.2 pt without dose-response and
  future-unknown IoU/recall on danger windows do not improve; val300 NLL worsens. Targeted
  (small-occupancy / loss-weighted) augmentation and multi-seed replication are untested.

### 7. Conclusion

We framed open-world unknown-object future occupancy forecasting, proposed region-coupled sparse
latent flow matching with a decoupled uncertainty interface, and built a real-data pipeline whose
oracle-input baseline predicts unknown future occupancy at IoU 0.524 with NLL 0.510 / ECE 0.132.
The paper's claims are deliberately bounded: **protocol + method + oracle upper bound + three
decision gates (G1 positive, G2 negative, G3 mixed) + a reproducible stability recipe**. Scaling
to sensor input, redesigning the uncertainty channel with risk supervision, multi-held-out
classes and real rare-class evaluation is the immediate next stage.

## Figures

- **Figure 1 (architecture)**: region-coupled sparse latent flow matching with decoupled
  perception/motion conditioning — `docs/figs/uof_architecture_v2.drawio` (editable) /
  `paper_assets/fig_uof_arch.png`.
- **Figure 2 (metrics)**: S1 round comparison (IoU / NLL / ECE / tsc) — `docs/figs/fig_metrics.svg`.
- **Figure 3 (training curves)**: G3b 36-epoch curves with late-onset cls explosion and the
  early-stop recovered epoch — `docs/figs/fig_curves.svg`.
- **Figure 4 (qualitative BEV)**: input four-state vs predicted future unknown vs GT —
  `paper_assets/fig_uof_viz.png`.

## Appendix A — Training stability incidents

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | training never starts (no output, swap thrash) | all-scene one-hot pre-build (184 MB × 6.4k scenes ≈ 1.2 TB) | FeatureCache: lazy build + LRU cap (≈12 GB) |
| 2 | val eval killed silently (no traceback) | eval (≈93 GB) + training (≈105 GB) oversubscribe 188 GB RAM | serialize stages; split train/val directories |
| 3 | fm 0.04→4.5→52→1703→6906 (epochs 10–15) | late-run velocity-field divergence; grad clip only bounds total norm | per-horizon fm clamp + cosine LR + abnormal-batch skip + motion-stat normalization |
| 4 | final-epoch metrics degrade | last epochs overfit (cls 1.47→1.51) | per-epoch checkpoints + early-stop selection by training total |
| 5 | cls 2.1→133, skip storm | sample_per_epoch re-used a fixed RNG seed → identical subset every epoch | seed+epoch varies sampling each epoch |
| 6 | cls 1.45→163 over epochs 14–36, fm stays ~0.03 | late-run logit/weight drift; weighted CE (w≤25) amplifies rare-class errors; fm clamped but cls unprotected | early-stop selection recovered epoch 11; cls-loss clamp + logit-norm monitoring planned |

## Appendix B — Hyperparameters

`grid_size 200×200×16 @0.4m`; `T=4`, `T_fut=4`, `C=18`, `latent=16`, `d_feat=16`,
`flow_steps=8`, `batch=1`, Adam `lr=1e-3` (CFM arm ×0.1), `grad_clip=5`, `min_voxels=8`,
`region_thresh=0.5`, fallback 0.3, `eval_samples=4`, weights as §3.5; guards:
`fm_loss_clip=100`, cosine LR to `1e-4`, `loss_skip_threshold=200`, `motion_feat_norm`,
`sample_per_epoch=600–800`, `save_every=1`; calibration binning: linear (v0) / rank (G2 fix).

## Appendix C — Completion checklist

**Done in this version**
1. S1 real-data pipeline + oracle upper-bound baseline (5 training rounds, full val).
2. G1 decision gate: multi-frame history is necessary (positive result).
3. G2 decision gate: perception-uncertainty calibration fails at region granularity (negative
   result, refined with a voxel-vs-region diagnosis; BCE variant tested and reverted).
4. G3 decision gate: flow vs deterministic regression (mixed result; flow positioned as mechanism).
5. Six-incident stability appendix + reproducible training recipe.
6. Figures (architecture, metrics, curves, qualitative BEV) and GitHub repository
   (github.com/Maiersikedi/unknown_occ_forecast, tag v0.1).
7. **Ablation**: z1_norm / bootstrap / cfm_lr_scale / guards toggled individually — see C.1
   (all four completed).
8. Danger-subset evaluation (301 mined val windows, size-stratified control) and
   danger-augmentation sweep (0/1/5/10/25%, 1,500-frame pools) — negative result.
9. G2-fix attempt: region-level risk supervision — region Spearman −0.197→+0.120 (weak),
   downstream no benefit (danger IoU .062 vs .0955; NLL .603 vs .539).

**Remaining for a submission-ready paper**
1. Multi-held-out classes (construction_vehicle / trailer / bicycle / motorcycle) for
   cross-class generalization.
2. Real-unknown (lidarseg rare classes) eval-only section with explicit statistical caveats.
3. Optional diffusion baseline (G3 extension) and Go/No-Go on S2 sensor input.
4. Pre-submission re-check of concurrent work (TriO / SparseOccVLA / LOPR / FreeOcc / AGO / LOC).

## Appendix C.1 — Ablations: training recipe components

Protocol: same pool (3k frames), same 600/epoch sampling, 10 epochs (6,000 steps), same 300-frame
val subset. The baseline's selected epoch e11 corresponds to 6,600 steps — near-equal budget. Each
row toggles exactly one recipe component off (fm = flow-matching loss, train).

| Run | fm (train) | IoU | Recall | Precision | NLL↓ | ECE↓ | tsc |
|---|---|---|---|---|---|---|---|
| **baseline (all on)** | 0.03–0.05 | **0.5212** | 0.7044 | **0.6695** | **0.4994** | **0.1299** | 0.7580 |
| A: z1_norm off | **0.09–0.52** (≈10×, oscillating) | 0.5164 | 0.7026 | 0.6722 | 0.5091 | 0.1434 | 0.7171 |
| B: bootstrap = 0 | 0.04–0.08 | 0.5125 | 0.7131 | 0.6577 | **0.6293** | **0.1800** | 0.7881 |
| C: cfm_lr_scale = 1.0 | **0.015–0.023** (lower!) | 0.5078 | 0.7137 | 0.6455 | 0.5023 | 0.1705 | 0.8119 |
| D: guards off | 0.04–0.08 | 0.5060 | **0.7164** | 0.6396 | 0.5435 | 0.1849 | **0.8388** |

**What each ablation shows**

- **A (bounded latent)**: without the tanh on $z_1$ the OT target is unbounded; fm is an order of
  magnitude larger and oscillates, and IoU/NLL/ECE/tsc all degrade. Short runs stay mild (no
  explosion within 10 epochs), but the fm magnitude is direct evidence — consistent with the
  late-run explosion recorded in Appendix A (incident 3).
- **B (GT-region bootstrap)**: disabling the 2-epoch GT teacher costs **−0.9 IoU point and a large
  calibration hit (NLL +0.13, ECE +0.05)** — the bootstrap is what gives early regions and their
  probabilities usable quality.
- **C (CFM-arm LR scale)**: training fm is *lower* (0.015–0.023) yet downstream detection is worst
  after D's guards (−1.3 IoU, −2.4 precision, +0.04 ECE). **Lower training loss ≠ better
  generation** — the low CFM LR is necessary, not cosmetic.
- **D (guards)**: without fm clamp / cosine LR / abnormal-batch skip / motion normalization, IoU
  drops further (−1.5) and precision is the worst (−3.0); precision collapses because over-prediction
  grows. Short-run fm oscillation is visible (0.08 peaks).

All four components are necessary; none is a free lunch. (Recall rising in B/C/D while IoU and
precision fall is the over-prediction signature: predicting more unknown voxels catches more GT but
costs precision — precisely why the recipe keeps it in check.)

## Appendix D — Experiment matrix (actual runs)

| Run | Setting | Purpose | Status |
|---|---|---|---|
| recipe_probe | 120 frames, recipe on/off | fm explosion probe | done |
| s1_full (R1) | 8 ep × 1k | first upper-bound baseline | done |
| s1_guard1 | 30 ep × 1k + guards | long-run stability | done |
| s1_guard2c | 24 ep × 600 / 3k pool + early stop | pooled sampling + early stop | done |
| s1_guard3b | 36 ep × 600 / 4k pool + early stop | largest pool (OOM-capped) | done |
| s1_g1_t1 | 24 ep × 600 / 3k pool, T=1 | G1 single-frame control | done |
| s1_g3_reg | 24 ep × 600 / 3k pool, regression | G3 deterministic baseline | done |
| s1_uncfix | 10 ep, BCE uncertainty | G2 repair attempt (rejected) | done |
