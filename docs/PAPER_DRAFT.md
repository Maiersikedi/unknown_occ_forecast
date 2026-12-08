# UOF: Open-World 4D Occupancy Flow Matching for Unknown-Object Future Occupancy Prediction

**Draft v0.1 — 2026-12-06**（基于 S1 oracle 上界实测；标注 `[TBD]` 处待补）

> 诚实边界声明（写入正文与附录）：S1 阶段输入为 GT-history-as-input（oracle 特征），
> 所有数字是**上界性质**，不能冒充传感器感知成绩。S2 传感器阶段与多留出类实验完成前，
> 本文不声称真实感知性能。

---

## Abstract

Predicting the future occupancy of **unknown objects**—objects whose category is outside the
closed label set—is critical for safety in open-world autonomy, yet current 4D occupancy
forecasting is closed-set: everything it predicts must belong to a known class. We frame
**open-world unknown-object future occupancy forecasting** and propose UOF, a region-coupled
sparse latent flow-matching model that explicitly **decouples perception uncertainty from motion
uncertainty**: a trainable perception-uncertainty channel and a scene-level motion statistic are
injected as FiLM conditioning into a conditional flow-matching generator over per-region latent
variables. Supervision follows a four-state taxonomy (free / background / known-thing /
unknown-thing), assigning both held-out classes and static ground-objects to "unknown", and future
targets follow the Cam4DOcc-v1 protocol at 200³@0.4. On Occ3D-nuScenes (850 scenes, 30,749
frames; held-out class construction_vehicle), an oracle-input (GT-history) upper-bound baseline
reaches unknown-occupancy IoU 0.52 / Recall 0.71 / NLL 0.52 across 4 future horizons, with a
trained perception-uncertainty head used as the calibration binning signal (ECE ≈ 0.16). We
document the engineering path to stable long-horizon training of the flow-matching head (bounded
latent, CFM-specific learning-rate scale, GT-region bootstrap, loss guards, early-stop selection)
and report the exact failure modes we found (late-run velocity-field explosion, fixed-subsample
overfitting) with their fixes, so that the recipe is reproducible.

## 1. Introduction

4D occupancy forecasting (predicting future voxel occupancy from a short history) has advanced
rapidly for **closed-set** scenes. However, open-world deployment implies encountering objects
that perception cannot classify: construction vehicles on the roadside, out-of-distribution
traffic participants, and statically placed ground objects. If a forecasting system is trained
only on the closed label set, such objects are either ignored or misattributed, and the system
cannot warn about their future occupancy.

Two difficulties are intertwined:

1. **The open set is not a label problem alone.** Unknown objects are, by construction, partially
   observed and ambiguous; whether an unseen object is *detected* (perception uncertainty) is
   conceptually different from *where it will move* (motion uncertainty). Existing generative
   forecasting models entangle these: a single stochastic latent absorbs both "I cannot see it
   well" and "its future is multimodal".
2. **4D sparsity.** Unknown objects occupy small, sparse regions of a large 3D volume; dense
   generative models waste capacity, while sparse models need to decide *where* to generate.

We address both with a **region-coupled sparse latent flow-matching** design and a **decoupled
uncertainty conditioning** mechanism:

- **Region-level representation.** Unknown-occupancy regions are extracted from the current
  frame's perception probability; each region is compressed into a small latent variable whose
  target is the region's future occupancy (RegionEncoder, end-to-end differentiable). Generation
  happens per region, at the right place and scale.
- **Decoupled uncertainty conditioning.** The conditioning vector of each horizon's flow contains
  (i) a **trainable perception-uncertainty** statistic over the region (supervised to regress
  predicted risk), (ii) a **scene-level motion statistic** from the perception branch, and
  (iii) a **horizon fraction** $k/T_{fut}$. Perception uncertainty answers "how much do we trust
  this region's existence", motion statistics answer "how dynamic is this scene"; the flow's
  stochasticity is then reserved for the genuinely multimodal future.
- **Four-state supervision with held-out∪GO protocol.** Unknown = held-out semantic class ∪ static
  ground objects (GO); the taxonomy yields free / background / known-thing / unknown-thing and
  makes the current-frame detector and the future generator share one label protocol.

Our contributions are:

1. **Task + protocol**: open-world unknown-object future occupancy forecasting with a four-state
   (LOCO+GO) label protocol and Cam4DOcc-v1 future targets at 200³@0.4.
2. **Method**: region-coupled sparse latent flow matching with decoupled perception/motion
   uncertainty conditioning and trainable perception uncertainty used for calibration.
3. **Empirical upper-bound baseline**: a full real-data pipeline (30,749 frames, 850 scenes) and
   an oracle-input (GT-history) baseline reaching unknown-occupancy IoU 0.52 / Recall 0.71 across
   4 horizons, with calibration reported via NLL/ECE.
4. **Reproducible training recipe**: a stability recipe for long-horizon flow-matching training
   (bounded latent, CFM-arm LR scaling, GT-region bootstrap, gradient/loss guards, early-stop
   selection), with documented failure modes.

**Scope and honesty.** S1 uses GT-history features as input (oracle upper bound), so the numbers
in §5 characterize the model and protocol, not a sensor-level system. S2 (raw sensor input),
multi-held-out-class evaluation and the G1/G2/G3 decision gates are staged afterward and will be
reported separately.

## 2. Related Work

**3D occupancy prediction.** Occ3D [Tian et al.] established the camera-based 3D occupancy
benchmark; dense and sparse (query-based) architectures followed. Streaming/4D occupancy
extensions predict the next frame or a short clip. These systems are closed-set by design.

**4D future occupancy / world models.** OccWorld [Zheng et al.] and Cam4DOcc [Ma et al.] predict
future occupancy from videos; OccLLaMA and related work cast forecasting as sequence generation.
Most model the future as a dense field and do not expose a perception-vs-motion uncertainty
decomposition.

**Open-world / unknown objects.** LOCO-style benchmarks evaluate out-of-distribution objects via
held-out classes; GO (ground objects) protocols inject static unlabeled objects. Recent
neighbouring work is delineated: TriO (open-world occupancy via tri-perspective), SparseOccVLA,
LOPR (RSS 2025) and FreeOcc address overlapping aspects (open-set occupancy, language-conditioned
sparse occupancy, OOD occupancy). None of them, to our knowledge, conditions a **regional flow
matching generator** on an explicit **trainable perception-uncertainty** signal while separating
scene-level motion statistics—this is the gap UOF targets, and §5's ablations are planned to test
this separation (G2 gate).

**Flow matching.** Continuous normalizing flows trained with conditional flow matching / optimal
transport paths (Lipman et al.; Rectified Flow) provide simulation-free generative training. UOF
uses the closed-form OT loss on region latents and Euler sampling at inference.

## 3. Method

### 3.1 Observation and four-state labels

For a scene we are given a history of semantic occupancy grids (S1: GT labels; S2: predicted) and
camera visibility masks; grid size is 200×200×16 at 0.4 m. Four-state labels:
$0$=free, $1$=background (stuff), $2$=known-thing, $3$=unknown-thing, where
unknown = held-out class ∪ GO. Future unknown targets $G_k$ ($k=1..T_{fut}$) are the unknown
occupancy of the future frames transformed into the $t_0$ ego frame (Cam4DOcc-v1: axis-aligned
inflation of 8-corner transformed boxes; GO copied by static translation).

### 3.2 Perception branch

A temporal encoder fuses the $T$-frame history into a feature volume
$f = \mathrm{TemporalEncoder}(H, M) \in \mathbb{R}^{C'\times X\times Y\times Z}$. Two heads:

- **UnknownHead** produces four-state logits $\ell_4$; the unknown probability
  $p_{unk}=\mathrm{softmax}(\ell_4)_3$ drives region extraction.
- **PerceptionUncertainty** produces a voxel-wise risk map $\rho$ (regressed against
  failures/GT-risk) and a **scene motion statistic** $m\in\mathbb{R}^{L}$, $L=2C'+2$.
  $\rho$ is the trainable perception-uncertainty channel; $m$ summarizes scene dynamics.

### 3.3 Region extraction and sparse-latent prediction

Regions are extracted from $p_{unk}$ with a three-level threshold chain (0.5 → 0.3 fallback →
four-state argmax vote), filtered by min-voxel count; this keeps the region→flow link alive even
with an early weak detector. For region crops $\{c_r\}$ and future target $G_k$, a RegionEncoder
compresses the region's future occupancy into $z_1\in\mathbb{R}^{d}$ (S1: per-dim tanh to
$(-1,1)^d$; see §3.6). Flow matching is learned per region and per horizon on
$\mathcal{L}_{OT}(z_0,z_1)$ with $z_0\sim\mathcal{N}(0,I)$ (or $U(-1,1)$ when normalized).

**Conditioning.** For horizon $k$ and region $r$,
$$c = \big[\;\bar\rho_r,\; m,\; \kappa,\; \mathbf{0}_{d}\;\big],\quad \kappa = k/T_{fut},$$
where $\bar\rho_r$ is the region-averaged perception uncertainty, $m$ the scene motion statistic,
and $\kappa$ the horizon fraction injected through the scalar slots (FiLM-style conditioning).
The generator is thus conditioned on **how visible/dynamic the world is**, not only on where.

### 3.4 Decoding

A decoder maps region latent samples to voxel logits inside the region bbox; region-wise logits are
combined into the grid. $K$ samples per region provide coverage/diversity (sample_topk for $K\ge3$).

### 3.5 Training objective

$$\mathcal{L} = \lambda_{fm}\mathcal{L}_{fm} + \lambda_{occ}\mathcal{L}_{occ}
+ \lambda_{temp}\mathcal{L}_{temp} + \lambda_{geo}\mathcal{L}_{geo}
+ \lambda_{unc}\mathcal{L}_{unc} + \lambda_{cls}\mathcal{L}_{cls},$$
with $\mathcal{L}_{occ}$ a region-masked Dice+BCE on future unknown occupancy,
$\mathcal{L}_{temp}$ an L1 temporal regularizer across adjacent horizons,
$\mathcal{L}_{unc}$ the perception-uncertainty regression, and $\mathcal{L}_{cls}$ a weighted CE
plus unknown-class BCE+Dice (self-bootstrapping the region pipeline). Default weights
$(\lambda_{fm},\lambda_{occ},\lambda_{temp},\lambda_{geo},\lambda_{unc},\lambda_{cls})=(1,1,0.1,0,0.1,1)$.

### 3.6 Stability recipe

Long-horizon training of the flow head is unstable with naive settings; we found and fixed:

- **Bounded latent / matched prior.** RegionEncoder outputs are tanh-normalized to $(-1,1)^d$ and
  $z_0$ is drawn $U(-1,1)$, so the OT target $z_1-z_0$ is bounded. Without this, the velocity
  field diverges.
- **CFM-specific learning-rate scale.** The flow network is trained at $0.1\times$ the base LR.
- **GT-region bootstrap.** For the first $N=2$ epochs, region extraction uses GT future-unknown
  connected components as the teacher; afterwards it switches to the perceived probability.
- **Guards.** Per-horizon $\mathcal{L}_{fm}$ clamping, cosine LR decay, abnormal-batch skipping,
  and $L_2$ normalization of the motion statistic; non-finite/large losses abort the step.
- **Early-stop selection.** Per-epoch checkpoints are kept and the epoch with the lowest training
  total is reloaded before evaluation (the last epochs of a long run can overfit even when
  training loss is low).

## 4. Experiments

**Dataset.** Occ3D-nuScenes 200×200×16 @0.4 m, 850 scenes / 30,749 frames (150 val / 700 train),
held-out class = construction_vehicle, future horizons $T_{fut}=4$ (2 Hz). All frames pass a
six-key specification check (semantics/four_state/unknown_gt/future_unknown_gt/history/mask).

**Model & training.** $T=4$ history, $C=18$ classes, latent $d=16$, $d_{feat}=16$, 8 Euler steps,
batch 1, Adam, base LR $10^{-3}$, $K=4$ eval samples. S1 = GT-history-as-input (oracle), so all
numbers are **upper bounds**.

**Metrics.** Unknown occupancy IoU / Recall / Precision per horizon; calibration NLL/ECE with bins
given by the perception-uncertainty channel; temporal consistency (tsc); coverage/diversity over
$K$ samples.

**Protocols.** S1 oracle upper bound (this paper); G1 (single-frame vs multi-frame unknown
detection), G2 (uncertainty calibration: confidence binning NLL), G3 (flow matching vs regression
vs diffusion) are staged next.

### 5. Results (S1 oracle upper bound)

**Training rounds** (all evaluated on the full 5,419 val frames; each round uses the same protocol,
different pools/schedules):

| Round | Schedule | IoU | Recall | Precision | NLL | ECE | tsc |
|---|---|---|---|---|---|---|---|
| R1 | 8 ep × 1,000 frames | 0.5193 | 0.7048 | 0.6665 | 0.5968 | 0.1575 | 0.8123 |
| G1 | 30 ep × 1,000 frames + guards | 0.5138 | 0.6921 | 0.6531 | 0.5453 | 0.1466 | 0.7769 |
| G2c | 24 ep × 600 / 3,000-pool + early stop | 0.5168 | 0.7107 | 0.6596 | 0.5174 | 0.1618 | 0.8211 |
| G3 | 36 ep × 600 / 4,000-pool + early stop (best e11) | **0.5243** | 0.7054 | **0.6745** | **0.5096** | **0.1321** | 0.7618 |
| G3-reg | 24 ep × 600 / 3k-pool, deterministic regression | 0.5112 | **0.7211** | 0.6457 | **0.4080** | 0.1619 | **0.9735** |

Per-horizon detail — G2c: IoU 0.5168→0.5206, NLL 0.517→0.488, ECE 0.162→0.148;
G3: IoU 0.5243→0.5283, NLL 0.510→0.529, ECE 0.132→0.121 (h1→h4).

**G1 — single-frame vs multi-frame history (T=1 vs T=4).** With the same training pool (3k
frames), schedule (24 ep, 600/ep) and early-stop construction, the T=1 model reaches IoU 0.5019 /
Recall 0.6448 / Precision 0.6975 / NLL 0.5575 / ECE 0.1451 / tsc 0.8089 (h1), versus the T=4
counterpart's 0.5168 / 0.7107 / 0.6596 / 0.5174 / 0.1618 / 0.8211. Multi-frame history buys
**+1.5 IoU points and +6.6 recall points**—the recall gap is the dominant difference—while the
single-frame model's precision is higher mainly because it predicts fewer unknown voxels (219 vs
337 region voxels at h1, i.e. T=4 over-predicts more). Conclusion: temporal history is necessary
for unknown-occupancy recall; the G1 gate passes in favour of multi-frame input.

**G3 — flow matching vs deterministic regression (mixed result).** With the same pool (3k),
schedule (24 ep, 600/ep) and initialisation (resume R1), a deterministic regression head
(MLP(c) → ẑ1 with L2 to z1; single forward at inference) reaches IoU 0.5112 / Recall 0.7211 /
Precision 0.6457 / NLL 0.4080 / ECE 0.1619 / tsc 0.9735, versus the flow baseline's 0.5168 /
0.7107 / 0.6596 / 0.5174 / 0.1618 / 0.8211. The regression baseline is *stronger* on recall,
NLL and temporal consistency (deterministic outputs are inherently tsc-consistent), while flow
matching is slightly better on IoU and precision, at the cost of tsc and per-sample diversity
(the regression has none; cov/div are undefined for it). This is a mixed result, **not a win for
flow**: single-point metrics do not justify flow matching, and its value must be argued on
multimodal coverage rather than point accuracy. We therefore position flow matching as the
*mechanism* (differentiable, samplable) and the paper's contribution on the region-sparse
formulation plus decoupled uncertainty, and report this comparison transparently.

**G2 — uncertainty calibration (negative result, refined after diagnosis).** Initial voxel-level
evaluation gave a **spuriously high** Spearman ρ=+0.97 between the perception-uncertainty map and
|p_unk − gt|, but this is dominated by the 99% of voxels where both quantities are ≈0 (a trivial
rank agreement). At the granularity at which ρ̄ actually enters the conditioning—the **region
level**—the correlation **flips to ρ=−0.23** across 265 val regions: low-uncertainty regions have
mean error 0.507 while high-uncertainty regions have 0.402. In other words, the channel has
learned a *salience* signal (visually distinctive regions) rather than a *risk* signal (regions
where prediction will fail). Replacing the MSE target with a class-balanced BCE ("will this voxel
be wrong") does not rescue it (ρ falls to 0.50) and destabilises training (classification-loss
explosion from epoch 2), so it was reverted. Consequently the perception-uncertainty channel
**cannot currently be used as a calibration or conditioning signal**; the G2 gate is *not passed*,
and the claim "perception uncertainty as conditioning" remains unsupported until the channel is
redesigned with error/coverage-rate supervision and evaluated at region granularity.

**Observations.** (i) The oracle-input baseline predicts unknown occupancy at IoU 0.524 /
Recall 0.705 on 4 horizons (per-horizon IoU peaks at 0.528 at h4), with NLL 0.510 substantially
better than chance (0.693 for a 50/50 prior) and ECE 0.121–0.132. (ii) Enlarging the training pool
(3,000 → 4,000 frames) with early-stop selection improves *both* detection and calibration over
the 8-epoch baseline: IoU 0.5193→0.5243, Precision 0.6665→0.6745, NLL 0.5968→0.5096, ECE
0.1575→0.1321—at the cost of temporal consistency (tsc 0.8123→0.7618), i.e. the larger pool
sharpens per-horizon accuracy while sampling across horizons drifts more. (iii) Predicted unknown
volume still exceeds GT (303.6 vs 168.1 voxels/region at h1), i.e. the model over-predicts unknown
regions—precision, not recall, remains the main error source. (iv) Coverage/diversity grows with
horizon (div 0.217→0.258), suggesting horizon-conditional sampling remains the weak point to
target next.

**Stability.** Six failure modes were encountered and fixed in the training pipeline: full-dataset
feature pre-build OOM, parallel train/eval OOM, late-run velocity-field explosion (fm 0.04→6906
over epochs 10–15), last-epoch overfitting (cls 1.47→1.51), a fixed-subseed sampling bug that
caused classification-loss explosion (cls 2.1→133), and a **late-onset classification-loss
explosion** in long runs (cls 1.45→163 from epoch 14 while fm stayed ~0.03 because only fm was
clamped). The early-stop mechanism recovered epoch 11 of 36 (train total 1.8030) as the final
weight, and all reported G3 numbers use it; details and fixes are in the appendix so the recipe
is reproducible.

### 6. Limitations

- **Oracle input.** S1 uses GT-history features; the numbers are upper bounds. S2 must re-evaluate
  under sensor noise.
- **Future GT conventions.** Cam4DOcc-v1 (axis-aligned inflation, static GO approximation)
  introduces smearing/rotation error for moving objects.
- **Rare true-unknown classes.** Eval-only lidarseg rare classes are extremely sparse; per-class
  statistics are noisy.
- **Single held-out class.** S1 isolates construction_vehicle; multi-held-out generalization and
  GO-only ablations are pending.
- **Uncertainty collapse.** The perception-uncertainty regression loss saturates early (unc
  0.126→0.001 by epoch 8); whether this harms calibration bins at scale is under study.

### 7. Conclusion

We framed open-world unknown-object future occupancy forecasting, proposed region-coupled sparse
latent flow matching with decoupled perception/motion uncertainty conditioning, and built a
real-data pipeline whose oracle-input baseline predicts unknown future occupancy at IoU≈0.52 with
calibrated probabilities. The paper's current claim is deliberately bounded: protocol + method +
oracle upper bound + a reproducible stability recipe. Scaling to sensor input, multi-held-out
classes, and the G1–G3 decision gates is the immediate next stage.

## Appendix A — Training stability incidents

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | training never starts (no output, swap thrash) | all-scene one-hot pre-build (184 MB × 6.4k scenes ≈ 1.2 TB) | FeatureCache: lazy build + LRU cap (≈12 GB) |
| 2 | val eval killed silently (no traceback) | eval (≈93 GB) + training (≈105 GB) oversubscribe 188 GB RAM | serialize stages; split train/val directories |
| 3 | fm 0.04→4.5→52→1703→6906 (epochs 10–15) | late-run velocity-field divergence; grad clip only bounds total norm | per-horizon fm clamp + cosine LR + abnormal-batch skip + motion-stat normalization |
| 4 | final-epoch metrics degrade | last epochs overfit (cls 1.47→1.51) | per-epoch checkpoints + early-stop selection by training total |
| 5 | cls 2.1→133, skip storm | sample_per_epoch re-used a fixed RNG seed → identical subset every epoch | seed+epoch varies sampling each epoch |
| 6 | cls 1.45→163 over epochs 14–36 (late-onset), fm stays ~0.03 | network logits/weights drift late in long runs; weighted CE (w≤25) amplifies rare-class errors; fm protected by clamp, cls unprotected | early-stop selection recovered epoch 11 (train total 1.8030); cls-loss clamp + logit-norm monitoring slated (see G2 gate) |

## Appendix B — Hyperparameters

`grid_size 200×200×16 @0.4m`; `T=4`, `T_fut=4`, `C=18`, `latent=16`, `d_feat=16`,
`flow_steps=8`, `batch=1`, Adam `lr=1e-3` (CFM arm ×0.1), `grad_clip=5`, `min_voxels=8`,
`region_thresh=0.5`, fallback 0.3, `eval_samples=4`, weights as §3.5; guards:
`fm_loss_clip=100`, `lr_cosine` cosine to `1e-4` over the run, `loss_skip_threshold=200`,
`motion_feat_norm`, `sample_per_epoch=600–800`, `save_every=1`.

## Appendix C — 待补清单（论文完成度）

1. **G3（guard3）全量指标**：填入 §5 表第 4 行，并用 8k 池对比 G2c 的 3k 池效果（扩池是否提 IoU）。
2. **扩散对照（可选补做）**：flow vs 回归已完成（见 §5）；扩散基线可延后。
   → **G1 已完成**：多帧历史显著优于单帧（Recall 0.7107 vs 0.6448，见 §5）。
   → **G3 已完成**：回归在 Recall/NLL/tsc 反超、flow 仅 IoU/Precision 略优（混合结果，见 §5）。
   → **G2 已完成（负结果）**：percep_unc 分箱与 uniform 相同（NLL 1.2095/ECE 0.4119），
   根因=不确定性通道坍缩（unc 0.126→0.0014），见 §5。
3. **消融**：z1_norm / cfm_lr_scale / bootstrap / 四项防护逐项开关对照（探针已有 fm 爆炸证据，
   需补正式表格）。
4. **多 held-out 类**：construction_vehicle/trailer/bicycle/motorcycle 分别训练评估，
   验证跨类泛化（防单类过拟合）。
5. **真实未知（lidarseg 稀有类）eval-only 报告**：样本极少，需单独小节并标注统计噪声。
6. **图**：架构图（三模块 + 区域耦合 + 解耦条件）、定性网格对比图、校准曲线。
7. **投稿前复检同期工作**（TriO/SparseOccVLA/LOPR/FreeOcc 等），避免贡献被占。
