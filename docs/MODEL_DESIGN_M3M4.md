# UOF M3/M4 模型结构与训练框架设计（v0.1 草案）

> 日期 2026-12-02 ｜ 依据：立项提案 / PROJECT_CONTRACT.md §4 / 现有 v0 脚手架（55 测试绿）
> 状态：草案待评审；与数据下载路径（GD/镜像）无关，纯本地可实现并冒烟验证

## 0. 任务与输入输出

`O_{t-k:t} → p(O^unknown_{t+1:t+T} | ·, S)`，其中：

- 输入：历史 k 帧观测（Stage 依赖见 §2）+ 自车位姿
- 输出：未来 T=4 帧（2s@2Hz）的未知占据**分布**（逐 horizon 二值占据概率 + 多模态采样）
- 核心命题（G2 判死）：感知不确定性作为生成条件**系统性改变**未来分布的形状，未知类效应强于已知类

## 1. 总体结构（三模块，与 v0 脚手架一一对应）

```
[Stage 输入]
   │ features (T,C,X,Y,Z)  ← Stage-1: 标签 one-hot; Stage-2/3: 感知骨干特征
   ▼
┌────────────────────────────────────────────────────┐
│ A 时序开放世界感知 (perception/)                     │
│   TemporalEncoder v2: 时序注意力/递归聚合            │
│   UnknownHead: 四态 logits (4,X,Y,Z)               │
│   PerceptionUncertainty: 感知不确定性 (1,X,Y,Z)+motion │
└────────────────┬───────────────────────────────────┘
                 ▼  p_unknown / feat
┌────────────────────────────────────────────────────┐
│ B 区域级表示 (forecast/regions + encoder/decoder)   │
│   extract_regions(p_unknown) → region bbox 集       │
│   RegionEncoder: bbox 未来占据 → z1 (d_latent)      │
│   Decoder: z1 + 局部坐标 → 区域占据 logits           │
└────────────────┬───────────────────────────────────┘
                 ▼  z1, 条件 c
┌────────────────────────────────────────────────────┐
│ C 条件 flow 未来占据 (forecast/cfm + sampler)        │
│   make_cond(percep_unc, motion, unknown_frac,       │
│             horizon_fraction=k/T_fut)               │
│   CFMNet v_θ(z_s, s, c) + euler_sample → z1_k       │
│   → Decoder → pred_occ_k (X,Y,Z) 逐 horizon          │
└────────────────────────────────────────────────────┘
```

设计要点（承接研判定稿）：
- **flow matching 是机制不是卖点**；卖点是"感知不确定性条件化改变未来分布形状"（G2 判死实验）
- 区域级稀疏潜变量（不实例化），实例化为增强（Cam4DOcc 链路可派生）
- 现有 v0 模块接口（perception/forecast/eval）**不改**，只在其上装配与调参；缺的部分只有 Stage 输入与训练框架

## 2. 阶段性输入策略（关键工程决策）

| Stage | 输入 | 目的 | 数据需求 |
|---|---|---|---|
| **S1 GT-history-as-input** | 历史 k 帧 Occ3D 语义 one-hot (T,18,X,Y,Z) | 打通真实数据全链（加载→训练→评测）、验证时序融合与未来占据机制、为 G1/G2 建立"完美观测"上界 | 仅 Occ3D gts + nuScenes 元数据（**服务器已有**）+ 未来 GT 管线（M1 已实现） |
| **S2 传感器输入** | LiDAR 体素化/点级特征（或占用骨干输出） | G1 关键实验：未知道别是否随时序提升（真感知噪声下） | nuScenes trainval 原始 LiDAR sweeps（~300GB，需下载/拷贝） |
| **S3 开放词汇增强** | S2 特征 + CLIP/LLM 对齐（PromptBank 接线） | 论文叙事增强（已知→未知语义迁移），可选 | 无额外数据 |

- **S1 先行**：synthetic 冒烟已证接口；把 M1 real 数据管线切进 S1，即可在 mini gts 上跑出第一版真实数字（该数字是"上界性质"，报告中必须明示）
- S2 需求最重（300GB + 骨干 + 显存），放 M3 中段；GPU 4×3090 可支撑

## 3. 各模块关键设计

### A 时序开放世界感知
- TemporalEncoder v2 升级路径：v0 的 softmax 加权时间聚合（einsum）→ **时序注意力**（可学习时间权重 + mask 双重掩膜），保持输入 (T,C,X,Y,Z) 布局兼容
- UnknownHead：1×1×1 conv（保持）；四态 CE 用反频率权重（已实现）+ 未知类 Dice/BCE（已实现）
- PerceptionUncertainty：v0 训练目标 = |softmax_未知 − unknown_GT| + 距离/遮挡调制（已实现）；S2 后校准到真感知置信度
- **G1 实验设计**：Fix k=1 单帧 vs k=4 多帧，未知 IoU/Recall 差；分层（距离×遮挡）报告，判死阈值 Recall +5pt 或 unknown mIoU 显著

### B 区域级表示
- extract_regions：26 邻域连通域（已实现，并查集）；region_thresh 0.5→0.3→argmax 三级兜底（已实现）
- RegionEncoder：自适应池化 4³ → MLP → z1（已实现）；**待改进：z1 归一化到单位球/标准缩放**（v0 探针发现的 CFM 爆炸根因）
- Decoder：隐函数解码 + bbox 外 −inf + 重叠取 max（已实现）
- 实例化增强（可选）：区域 bbox ↔ Cam4DOcc 实例 id 关联；PanoBench 协议作评估备选

### C 条件 flow 未来占据
- CFMNet v_θ：FiLM 条件 + 时间 t 嵌入（已实现）；**待改：v_θ 输出层缩放（tanh/乘 σ）避免大梯度**
- horizon 条件：make_cond 第 3 标量槽 = k/T_fut（已实现）
- 训练：闭式 OT 损失（已实现）；**sampling-free 训练 + eval 时 euler_sample**（已实现）
- 数值配方（探针结论，M4 正式调参必改项）：
  1. z1 ∈ [−1,1]^d（归一化或 tanh）
  2. CFM 臂独立学习率（相对 cls 低 1–2 个量级）或损失缩放 λ_fm 自适应
  3. 区域 bootstrap：训练前 1–2 epoch 用 GT 未知区域教师强制（region 从 unknown_gt 提取），避免"软概率不过阈值 → 区域为空 → CFM 无梯度"死锁
- **G2 判死实验**：percep_unc 按置信度分箱 → 逐箱 NLL/ECE（nll_ecal 已实现）；拒绝域 = 无显著差异
- **G3 最小对照**：flow vs 直接回归（l2 预测 z1）vs 扩散（DDPM 同结构）——同一数据/指标/预算

## 4. 训练框架结构（要搭建的部分）

```
unknown_occ_forecast/
  configs/train_occ3d.yaml       # S1 真数据训练配置（见 §5）
  src/uof/
    train/dataset.py             # Occ3DDataset：M1 npz/原始 labels.npz → SceneData 批
    train/trainer.py             # 扩展：GPU 设备、batch 校验、epoch 循环、ckpt/resume、val
    cli/train.py                 # 扩展：--dataset-dir / --device / --resume
    cli/eval.py                  # 扩展：--split val
  docs/MODEL_DESIGN_M3M4.md      # 本文档
  scripts/run_train.sh           # 服务器端启动模板（先查 nvidia-smi 空闲卡，--gpus 指定）
```

框架要求：
- 纯 PyTorch（禁 PL）；device 自动（cuda:0..3 可配）；DDP 可选先不做（单卡 batch 1–2 起步）
- checkpoint：`model.pt{epoch}` + `best.pt`（按 val unknown-IoU 选）；resume 恢复 optimizer/epoch
- 日志：JSONL 训练曲线 + 分层评测 JSON（复用 eval 层）；每 epoch 打印 loss 分量
- 数据：`--dataset-dir` 指向 M1 产物目录（npz 按 scene 存）或原始 Occ3D gts 目录（S1 直接读 labels.npz + annotations.json 拼历史帧）
- 验证：`--dataset-dir` 目录下 `val_split` 列表（annotations.json 的 val_split）自动切

## 5. 显存/算力预算（200³@0.4，640k 体素）

| 项 | 估算 |
|---|---|
| S1 输入 one-hot (T=4,18,X,Y,Z) float32 | 640k×18×4B ≈ 46MB/帧 → 4 帧 ≈ 184MB/样本 |
| 模型（感知+区域+CFM，~5–20M 参数） | 权重 <200MB；激活为主 |
| batch=1（S1，3090 24GB） | 峰值 <6GB，安全 |
| batch=2–4（S1） | <16GB，可行；先 batch=1 起步实测 |
| S2 骨干（LiDAR 稀疏卷积/体素 CNN） | 另行预算，预估 24GB 单卡 batch≤2 |

- 4 卡策略：先单卡跑通 → 数据并行（DataParallel，代码兼容）→ 需要时 DDP
- 共享礼仪：启动前 `nvidia-smi` 查空闲卡，`CUDA_VISIBLE_DEVICES=<空闲>` 指定；长任务 nohup + 日志

## 6. 阶段计划与决策门

1. **框架落地**（本次）：S1 数据加载 + GPU 训练 + ckpt/resume + 分层评测，synthetic 32³ 冒烟回归（55 测试全绿保持）
2. **S1 mini 实验**（等 gts 到位）：mini 17 场景端到端训练，G1 单帧 vs 多帧未知 IoU/Recall；同时调 §C3 数值配方（z1 归一化、CFM lr、GT 区域 bootstrap）——**冒烟探针已有具体证据，配方清单是明确的**
3. **S2 传感器**（M3 中段，需 raw LiDAR）：骨干选型（LiDAR 体素化轻骨干 vs 视觉）在 G1 平台上对比
4. **M4**：G2 判死（置信度分箱 NLL/校准）+ G3 flow vs 回归 vs 扩散对照
5. **M5**：分层评测 + 论文

## 7. 诚实边界（写入文档与后续报告）

- S1 输入是 GT 标签（oracle 特征），其数字是"上界性质"，不能冒充真实感知成绩；报告必须明示
- future GT 为 Cam4DOcc v1 口径（轴对齐膨胀 + GO 静态近似），旋转/移动 GO 精度受限
- 真未知（lidarseg 稀有类）仅 eval 标杆，样本极少、统计噪声大
- 同期竞争：投稿前复检，被占则降级

## 8. S1 真实数据训练实测记录（Occ3D 200³@0.4，850 场景 30,749 帧）

### 8.1 全量数据与训练规模
- 全量数据集：30,749 帧（850 场景全覆盖；150 val + 700 train；每场景尾帧未来不足
  被跳过 ~4 帧属设计行为），六键规格验证通过（semantics/four_state/unknown_gt/
  future_unknown_gt/history_semantics/mask_camera）
- 训练子集策略：全量 25k train 帧/epoch 单卡不可行（IO+计算双重瓶颈）；
  采用「训练池 + 每 epoch 随机抽样」：池 3,000 帧、每 epoch 抽 600 帧、
  24 epoch = 14,400 步（样本不重复→稀释过拟合），数据分离
  （train_only 目录训练、val_only 目录评估，防 val 常驻内存 OOM）

### 8.2 训练稳定性工程链（本轮事故与修复，按发生顺序）
1. **全量特征预建 OOM**：make_history_features 给 6,419 场景一次性预建
   4×200³×18 one-hot ≈184MB/场景 → 1.2TB 需求 >> 188GB 内存，启动即换页卡死。
   修复：FeatureCache 按需构建 + LRU 上限（cfg feature_cache=64, ~12GB）。
2. **val eval 期间 OOM**：全量 val eval（~93GB）与训练（~105GB）并行 ≈200GB 撞
   内存上限，eval 被 OOM killer 静默杀死（无 traceback）。修复：严格串行 +
   训练/评估数据分离（train_only 3000 帧 / val_only 5419 帧）。
3. **长训 fm 晚发爆炸**（R2）：e10 起 fm 0.04→4.5→52→1703→6906 指数爆，
   grad_clip 挡不住单样本巨大损失。修复（四项防护，cfg 全开）：
   fm 逐 horizon loss clamp（fm_loss_clip=100）、LR 余弦退火（lr_cosine，
   eta_min=lr×0.1）、异常 batch 跳过（loss_skip_threshold=200）、
   motion_feat L2 归一化（motion_feat_norm）。
4. **guard1 30ep 末段过拟合**：e25–30 total/cls 回升（1.85→1.89、1.47→1.51），
   最终权重被末段拖累。修复：每 epoch 中间 checkpoint + 训练后按 train total
   最低 epoch 回载（早停选优，run.json 记录 best_epoch）。
5. **抽样固定 seed bug**（guard2b）：sample_per_epoch 沿用固定 seed → 每
   epoch 抽到同一 600 帧 → 反复过拟合 → **cls 分类损失指数爆炸**（2.1→133，
   skip 风暴 160+/epoch）。防护只挡 fm 挡不住 cls。修复：seed+epoch 变化
   （每轮不同抽样，新增 3 个回归测试）。

### 8.3 各轮实验指标（全量 5,419 帧 val，h=1 / 各 horizon 稳定）

| 轮次 | 配置 | IoU | Recall | Prec | NLL | ECE | tsc | 说明 |
|---|---|---|---|---|---|---|---|---|
| R1 | 8ep×1000帧，配方三件套 | 0.5193 | 0.7048 | 0.6665 | 0.5968 | 0.1575 | 0.8123 | 首个可信基线 |
| guard1 | 30ep×1000帧，+四项防护 | 0.5138 | 0.6921 | 0.6531 | 0.5453 | 0.1466 | 0.7769 | 数值稳、校准好、检测略降（末段过拟合） |
| guard2c | 24ep×600/3000帧池 + 早停选优 | 0.5168 | 0.7107 | 0.6596 | 0.5174 | 0.1618 | 0.8211 | 综合最优：Recall/NLL/tsc 最佳，IoU 与 R1 持平 |

### 8.4 当前工程结论
- 训练框架已可稳定支撑 ≥30 epoch 长训（零爆炸/零 OOM/零跳过；含中间
  checkpoint、早停选优、resume、数据分离）
- 短轮（8ep/1000 帧）基线 IoU≈0.52 / Recall≈0.70；校准指标随训练改善
  （NLL 0.597→0.545、ECE 0.158→0.147），过预测未知显著减少
  （pred 300→267 vs gt 168）
- 待解：检测指标对末段权重敏感（早停选优后验证）；unc 通道早期坍缩
  （0.126→0.0014）值得独立观察（感知不确定性学习是否饱和）；tsc 随
  horizon 下降（0.81→0.78），时序一致性是下一轮改进方向
- 训练速度：数据分离 + 抽样后 ~5 分钟/epoch（1,000 步级），比全量常驻
  提升约 8×（37→5 分钟），使多轮迭代可行
