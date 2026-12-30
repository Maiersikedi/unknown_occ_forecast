# CARLA → UOF 数据补充指南（Windows 本机，CARLA 0.9.16）

> 目的：用 CARLA 合成「危险未知物体」场景，转成 UOF 的 200³@0.4 四态数据，作为
> 「sim-to-real 补充」加入训练（数据和真实 nuScenes 分开标注、分开评估）。
>
> 状态：**CARLA 0.9.16 已装好在本机；采集→转换→UOF 格式链路已跑通（60 帧样例）**。
> 5 类「危险 NPC 场景脚本」还没写（设计见 `docs/CARLA_SCENARIO_DESIGN.md`）。

---

## 0. 已装好的环境（不用重装）

| 项 | 路径 / 值 |
|---|---|
| CARLA | `C:\carla\CarlaUE4.exe`（0.9.16，~19GB，解压自 `C:\carla_dl\CARLA_0.9.16.zip`） |
| 启动参数 | `-quality-level=Low -RenderOffScreen -ResX=800 -ResY=600` |
| Python client | 已装进 bundled Python：`C:\Users\Mkd\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`（carla-0.9.16-cp312 wheel） |
| 现有采集样例 | `C:\carla\seq\frame_0000..0059.npz`（60 帧，6 相机，0.1s/帧，Town10HD，autopilot） |
| 现有 UOF 样例 | `C:\carla\uof2\uof_0005.npz`（修正类映射后的版本；`C:\carla\uof\uof_0005.npz` 是旧映射，别用） |
| 脚本（仓库） | `carla/carla_verify.py` / `carla/carla_capture_seq.py` / `carla/carla_seq_to_uof.py` |
| 脚本（可直接运行副本） | `C:\carla\scripts\`（PowerShell 拷过去即可；见下） |

---

## 1. 启动 CARLA server（PowerShell）

```powershell
# 先确保没有旧进程
Get-Process CarlaUE4* -ErrorAction SilentlyContinue | Stop-Process -Force

$p = Start-Process -FilePath "C:\carla\CarlaUE4.exe" `
     -ArgumentList "-quality-level=Low","-RenderOffScreen","-ResX=800","-ResY=600" `
     -WorkingDirectory "C:\carla" -PassThru
Start-Sleep -Seconds 90                       # 等 ~60-90s 初始化 (server 起得慢)
Test-NetConnection 127.0.0.1 -Port 2000       # TcpTestSucceeded 应为 True
```

要点：
- **必须带 `-RenderOffScreen`**（无显示器）；`-quality-level=Low` 对 2060S 8G 合适。
- server 进程名会出现两个：`CarlaUE4` + `CarlaUE4-Win64-Shipping`（真正干活的）。
- 别频繁 `client.load_world(...)`（会超时/卡 60s+）；默认用当前 world（Town10HD）即可。
- 结束时：`Get-Process CarlaUE4* | Stop-Process -Force`。

---

## 2. 验证（同步模式）

```powershell
$py = "C:\Users\Mkd\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $py "C:\Users\Mkd\AppData\Local\Temp\carla_pack\carla_verify.py" --out "C:\carla\verify_sync.npz"
```

期望看到：`server: 0.9.16`、`rgb mean ~100 std ~50`、`depth median ~10-30 m`。
如果 `rgb` 全黑 / 有横条纹 → **没有开同步模式**（历史坑：异步模式下相机读到撕裂帧）。

同步模式必须：
```python
s = world.get_settings()
s.synchronous_mode = True
s.fixed_delta_seconds = 0.1
s.max_substep_delta_time = 0.01
s.max_substeps = 10           # 必须在 [1,16]；dt=0.1/0.01 → 10
world.apply_settings(s)
```

---

## 3. 采集一段序列（6 相机 语义+深度）

```powershell
& $py "...\carla_pack\carla_capture_seq.py" --frames 60 --dt 0.1 --out "C:\carla\seq2"
```

- 6 相机：FRONT / FRONT_RIGHT / FRONT_LEFT / BACK / BACK_RIGHT / BACK_LEFT，
  400×300，fov=90°，attach 在 ego（tesla.model3）上
- 默认 `ego.set_autopilot(True)` → 车会自己开（序列有运动；否则所有帧一样）
- 输出 `frame_XXXX.npz`，每帧键：
  `{CAM}_sem` uint8 (H,W) — CARLA 类别 id；`{CAM}_dep` float32 (H,W) — 深度（米）；
  `{CAM}_T` (4,4) — 相机→世界；`ego_T` (4,4)；`ego_translation` (3,)
- 时长换算：`--frames 60 --dt 0.1` = 6 秒 → 2Hz 下 12 个时刻
  （转换脚本取每 5 帧 = 0.5s，`t0=5`，需要 ≥ t0+4*5 帧）

---

## 4. 转成 UOF 格式（200³@0.4，四态 + 未来未知 GT）

```powershell
& $py "...\carla_pack\carla_seq_to_uof.py" --seq "C:\carla\seq" --out "C:\carla\uof3" --t0 5
```

输出 `uof_0005.npz`（与 nuScenes 的 UOF 数据**同 schema**）：

| key | shape | dtype | 含义 |
|---|---|---|---|
| `semantics` | (200,200,16) | int16 | Occ3D 17 类 index（0..16）+ free=17 |
| `four_state` | (200,200,16) | uint8 | 0 free / 1 background / 2 known / 3 unknown |
| `unknown_gt` | (200,200,16) | bool | = four_state==3 |
| `future_unknown_gt` | (4,200,200,16) | uint8 | 未来 4 个 horizon 的 unknown |
| `history_semantics` | (4,200,200,16) | int16 | t0 前 4 个 2Hz 帧的 semantics（对齐到 t0 ego 系） |
| `mask_camera` | (200,200,16) | bool | CARLA 这里全 True（没有可见性掩膜） |
| `ego_poses` | (4,4) | float64 | t0 的 ego→world |
| `manifest.json` | — | — | `{"held_out": "construction_vehicle", "n_frames": 1}` |

**重要（我们踩过的坑）**：
- **unknown 要用 GO 类（0="others"）表示，不是 18！** CARLA 的 `Static(20)`/`Dynamic(21)`
  必须映射成 **0 (others/GO)** → `unknown = GO(0) ∪ held-out(5)` 的口径才成立；
  `make_history_features` 的 one-hot 只接受 0..17，旧版把它写成 18 会炸。
- 映射表见 `carla_seq_to_uof.py` 的 `CARLA_TO_OCC3D`（CARLA CityObjectLabel → Occ3D index）：
  e.g. car 14→4, truck 15→10, bus 16→3, pedestrian 12→7, bicycle 19→2, motorcycle 18→6,
  roads 1→11, sidewalk 2→13, vegetation 9→16 … static/dynamic 20,21→0
- 转换验证（刚跑过）：`unknown_t0=917`，future_unknown `[886,838,849,844]`，
  `four_state` hist `{0:620599, 1:18484, 3:917}`，semantics max=17 ✓

---

## 5. 把补充数据导入训练（在服务器 u02 上）

```bash
# 本机 → 服务器（WSL 里执行）
ssh -i /home/mkd/project/60002_hezhh.txt -p 22 hezhh@u02.hitaiot.de \
  "mkdir -p /mnt/disk2/hezhh/dataset_carla_sim"
scp -i /home/mkd/project/60002_hezhh.txt -P 22 C:/carla/uof3/uof_0005.npz \
  hezhh@u02.hitaiot.de:/mnt/disk2/hezhh/dataset_carla_sim/
# 写 manifest（必须有 held_out —— 否则触发现象：perceive 的默认 9=trailer）
echo '{"held_out":"construction_vehicle","n_frames":N}' > .../dataset_carla_sim/manifest.json
```

**混合成训练池**（例：90% nuScenes + 10% CARLA）：
```bash
# 服务器上：用 symlink 建一个池（文件名尽量 <scene>__<token>.npz 形式；可直接改名）
# 最简单：把 CARLA npz 的 uof_0005.npz 改名成 scene_sim_0001__token.npz
```
然后用同一个训练命令：
```bash
cd /mnt/disk3/hezhh/uof/unknown_occ_forecast
export PYTHONPATH=/mnt/disk3/hezhh/uof/unknown_occ_forecast/src:$HOME/.local/lib/python3.10/site-packages
python3 -m uof.cli.train --config configs/train_occ3d.yaml \
  --dataset-dir /mnt/disk2/hezhh/dataset_mix_carla \
  --device cuda:0 --epochs 10 --run-id carla_mix10
```
评估：`python3 -m uof.cli.eval ... --dataset-dir /mnt/disk2/hezhh/dataset_val300`
（真实 nuScenes val300）——**CARLA 数据单独标 source，不混进真实 val 指标**。

---

## 6. 「危险场景」怎么造（目前还没写脚本）

设计见 `docs/CARLA_SCENARIO_DESIGN.md`（5 类）：
cut-in（切入）、crossing（横穿）、鬼探头（遮挡后突现）、施工占道（静态 unknown）、路径前突现（TTC<2s）。

思路（用 CARLA Python API）：
1. `world.spawn_actor(bp, transform)` 在 ego 前方/相邻车道 spawn 一个 NPC（vehicle.* / walker.*）
2. NPC 用 `npc.set_autopilot(True)` 或 `carla.Waypoint` + `npc.set_transform` 逐帧推；
   触发条件 = ego 距 NPC 的距离 / TTC 阈值（可从 ego.get_transform 与 npc.get_transform 算）
3. 同时还是 `carla_capture_seq.py` 的 6 相机采集循环 → 存 seq → `carla_seq_to_uof.py` 转换
4. 只有「未知物体」才会进 `future_unknown_gt`：CARLA 里 Static/Dynamic 才映射成 unknown；
   要造「未知车辆」需要把对应 CARLA 类（如 vehicle.* 里的某类）在映射表里改成 0（GO）
   —— 即 `CARLA_TO_OCC3D` 里把该类映射成 0，并在文档里标 `source: carla`。

---

## 7. 常见坑（按踩过的排序）

1. **异步模式相机帧撕裂**（全黑/条纹）→ 必须 synchronous_mode + 等数据到齐
2. `max_substeps` 超出 [1,16] → 设置不生效 warning（dt=0.5/0.01=50 会报）；用 dt=0.1 + substeps=10
3. spawn 点被占（`Spawn failed because of collision at spawn position`）→ 循环换 spawn 点
4. `ego.set_autopilot(True)` 忘了 → 所有帧一样（车没动）
5. 在 destroy actor 之后再调 `get_transform()` → RuntimeError（meta 要在 destroy 前写）
6. 服务器上 `dataset` 的 `manifest.json` **必须**带 `held_out` 字段（见 §5）
7. `load_world` 超时：用 `client.get_world()`，别反复 load


---

## 8. 排障：常见「指令用不了」的两种情况（2026-12-30 实测）

### 8.1 `ModuleNotFoundError: No module named 'carla'`
bundled Python 被发现被重置过（之前装的 carla 包没了）。重装本机 wheel（不用联网）：
```powershell
$py = "C:\Users\Mkd\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $py -m pip install --no-deps "C:\carla\PythonAPI\carla\dist\carla-0.9.16-cp312-cp312-win_amd64.whl"
& $py -c "import carla; print('carla import OK')"
```
`run_pipeline.ps1` 里已经内置了这个检查+自动重装。

### 8.2 在 WSL bash 里敲 PowerShell 命令 → 语法错
`$py = "..."`、`Start-Process`、`-ArgumentList` 都是 PowerShell 语法，WSL bash 不认。
**两条路都行**：

- **Windows（PowerShell / Windows Terminal）一键跑**：
  ```powershell
  powershell -ExecutionPolicy Bypass -File C:\carla\scripts\run_pipeline.ps1 -Frames 40 -SeqOut C:\carla\seq2 -UofOut C:\carla\uof2
  ```
- **WSL 里**（调用 Windows 的 powershell.exe）：
  ```bash
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'C:\carla\scripts\run_pipeline.ps1' -Frames 40 -SeqOut 'C:\carla\seq2' -UofOut 'C:\carla\uof2'
  ```
  （2026-12-30 已实测：WSL 里跑这条 → 产出 `C:\carla\uof_wsl\uof_0005.npz`）

`run_pipeline.ps1` 做：停旧 server → 启 server（等 2000 端口）→ 检查/重装 carla 包 → verify →
capture → convert → 停 server。参数：`-Frames`（帧数）、`-Dt`、`-SeqOut`、`-UofOut`、`-T0`。

### 8.3 手动分步（server 已在运行时）
```powershell
$py = "C:\Users\Mkd\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $py C:\carla\scripts\carla_verify.py --out C:\carla\verify_sync.npz
& $py C:\carla\scripts\carla_capture_seq.py --frames 60 --dt 0.1 --out C:\carla\seq2
& $py C:\carla\scripts\carla_seq_to_uof.py --seq C:\carla\seq2 --out C:\carla\uof2 --t0 5
```
（server 没起时先：`Start-Process C:\carla\CarlaUE4.exe -ArgumentList "-quality-level=Low","-RenderOffScreen","-ResX=800","-ResY=600" -WorkingDirectory C:\carla`，等 60-90 秒）

### 8.4 已验证的一次输出（参考）
`C:\carla\uof_run\uof_0005.npz`（40 帧 seq 转）：`unknown_t0=981`，
`future_unknown=[918,963,1084,1060]`，class hist `{0:981, 4:177, 11:7502, 13:5399, 14:364, 15:6791, 16:416, 17:618370}`。
