# CARLA 危险场景仿真方案设计（UOF 数据增广）

**目标**：生成 UOF 格式的「危险未知物体」场景（200³@0.4 语义占据 + 四态 + 未来未知 GT + ego 轨迹 + 危险标注），
用于训练增广与危险评估压力测试。

**状态**：方案设计（2026-12-10）；实现待资源确认。

---

## 0. 资源现状（已核查）

| 项 | 现状 | 结论 |
|---|---|---|
| CARLA | 未安装 | 需装（Linux 版 ~20–40 GB） |
| 磁盘 | hezhh 配额 **20 GB**（/home 根分区有 891G 空闲但配额限制） | **装不下** → 需 root 装到 `/opt` 或扩配额/换盘 |
| GPU | 4×RTX 3090 24G（当前全空） | 够用（CARLA 渲染 ~8–12G） |
| 网络 | carla.org 可达 | 可下载 |
| Python | 3.10（系统）+ 无 carla 包 | 需 `pip install carla` |

> **决策点**：CARLA 的安装位置需要你确认（root 权限装 `/opt/carla`，或给 hezhh 扩配额/挂新盘）。

---

## 1. 环境与依赖

- **CARLA 0.9.15/0.9.16**（Linux 压缩包 + Additional Maps，~20–40 GB）
- 无头渲染：`./CarlaUE4.sh -opengl`（服务器无显示器；需要 Vulkan/OpenGL 驱动，3090 支持）
- Python client：`pip install carla==0.9.15` + numpy
- 数据转换：复用现有 UOF 工具链（io/pose、io/loco、io/cc、future_gt）

## 2. 数据生成管线（CARLA → UOF 格式）

```
[1] CARLA server（无头，1 卡）
      ↓ Python client 每 0.5s 采一帧
[2] 6 路相机：语义分割 + 深度（GT）→ 深度反投影 → 点云 → 体素化 200³@0.4
      或直接 CARLA 的 GT instance 标签（更准）
      ↓
[3] 语义类映射：CARLA 类 → Occ3D 17 类 + free（映射表固定）
      ↓
[4] 四态标签：held_out（construction_vehicle 等）∪ GO → unknown_thing
      ↓
[5] 未来未知 GT：未来 4 帧（2Hz）的未知物体占据 → 对齐到 t0 ego 系
      ↓
[6] ego 轨迹：每帧 ego_pose（世界系）→ t0 系
      ↓
[7] 危险标注：未知占据 vs ego 未来轨迹 → clearance / intrusion / occupancy-TTC
      （直接复用 scripts/mine_danger.py）
      ↓
[8] 输出：每帧 npz（M1 六键 + ego_poses）+ danger_windows.json
```

## 3. 危险场景生成（核心）

用 CARLA 脚本控制目标 actor，参数化生成五类危险：

| 类型 | 场景 | 触发条件 | 对应 UOF 未知物体 |
|---|---|---|---|
| **cut-in** | NPC 从相邻车道切入自车路径 | ego 距 NPC < 15 m | 未知类别车辆（如改装车/施工车） |
| **crossing** | NPC 横穿自车前方 | ego 距路口 < 20 m | 未知类别（行人/非机动车/工程车） |
| **鬼探头** | NPC 从遮挡物后突然出现 | 遮挡距离 < 10 m | 任意未知类 |
| **施工占道** | 静态施工车/锥桶占据路径 | 距障碍 < 30 m | construction_vehicle |
| **路径前突现** | NPC 在自车路径前方突然减速/停车 | TTC < 2 s | 任意未知类 |

- 自车：CARLA autopilot（或固定规划避免撞车），**只记录不控制**
- 触发即**未来 2 秒内 TTC < 2 s**（保证"即将碰撞"）
- 参数化采样：城区（Town01-07）× 天气（晴/雨/夜）× 目标速度/角度 → 每类 100 场景
- 每个场景记录 40 帧（20 s 历史 + 危险后 2 s）

## 4. 规模与预算

| 项 | 目标 | 估算 |
|---|---|---|
| 场景数 | 500（5 类 × 100） | — |
| 帧数 | 500 × 40 = 20,000 帧 | 生成 ~2–4 h（渲染 1–5 fps） |
| 危险窗口 | 500（每场景 1 个） | 与真实 val 301 个同量级 |
| 磁盘（生成后） | 20,000 帧 × ~160KB ≈ 3.2 GB + CARLA 20–40G | 需规划 |

## 5. 与 UOF 训练/评估的对接

- **训练增广**：与 nuScenes 真实数据按比例混合（如 0/1/5/10/25%），**scene-level 隔离**（CARLA 场景不进真实 val）
- **评估**：CARLA 危险子集单独报（合成），不混入真实指标；可与真实危险子集对比"sim-to-real gap"
- **指标**：危险漏报率、clearance 误差、危险子集 IoU/Recall/NLL/ECE（复用 eval_danger 设计）

## 6. 风险与诚实边界（必须写进论文/汇报）

1. **sim-to-real gap**：CARLA 渲染/语义分布与 nuScenes 不同 → 只能证明"危险场景鲁棒性"，不能证明真实性能
2. **类别映射误差**：CARLA 类到 Occ3D 17 类的映射不完全（如 construction_vehicle 用静态障碍近似）
3. **物理真实性上限**：NPC 行为是脚本化的，不能完全复现真实人类行为的长尾
4. **合成标注**：所有 CARLA 数据必须标记 `source: carla`，评估时单独报告

## 7. 备选/降级方案（若 CARLA 资源不可行）

**方案 B：nuScenes 危险场景注入**（零新依赖，1–2 天）
- 在现有 nuScenes 帧的语义占据里**注入未知物体体素轨迹**（cut-in/crossing/施工占道）
- 注入物体：用 construction_vehicle 的体素形状（从真实 GT 采样）沿物理合理轨迹运动
- 未来未知 GT：物体在未来 4 帧的占据（与 ego 路径冲突 → 危险）
- 优点：与真实数据同分布、零环境成本；缺点：合成痕迹需标注（同样是 synthetic）

**方案 C：公开 CARLA 合成占据数据**
- 若存在公开的 CARLA 3D occupancy 数据集（如 OccSim/CARLA-Occ 类），直接下载转换（需调研许可）

## 8. 执行顺序

1. **确认资源**：CARLA 装 `/opt`（root）或扩配额/新盘
2. 装 CARLA + 无头渲染验证（跑通一帧语义/深度）
3. 写生成管线（相机→体素 或 GT 标签→体素）+ 类映射
4. 写危险场景脚本（5 类 × 参数化）
5. 生成 500 场景 → 转 UOF 格式 → mine_danger 标危险
6. 训练增广实验（0/1/5/10/25%）+ 评估

**预计工时**：环境 1–2 天 + 管线 3–5 天 + 生成 1 天 + 实验 3–5 天 ≈ 2 周（若资源就绪）。
