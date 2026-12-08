"""S1 训练配方三件套（探针三大数值问题修复，设计文档 §C3）单测。

覆盖：
  1) z1_norm：RegionEncoder 输出有界（tanh，max|z1| <= 1 < 2）且范数比未归一化
     显著更小；z1_norm=False（默认）时输出 = 原始 MLP 输出（基线不变）；
     z1_norm=True 时 compute_losses 端到端可反向、CFM z0 同步取 U(-1,1)。
  2) cfm_lr_scale：CFM 臂（参数名 "cfm." 前缀）lr = base*scale（scale=0.1 双组），
     scale=1.0（默认）单组且 lr=base（行为与旧版一致）——含真实 fit 的 optimizer 检查。
  3) gt_region_bootstrap_epochs：训练 epoch 1..N 区域提取用 GT 未来未知区域教师
     （sc.unknown_gt 26 邻域连通域 + min_voxels），epoch>N 切回感知概率路径；
     fit epochs=2/3 均不抛错且损失有限（弱断言不 NaN），eval 路径不受影响。
  4) 回归：三开关全默认（false/1.0/0）时 compute_losses 输出与不带开关的旧版 cfg
     逐位一致（基线不变）；configs/smoke.yaml 既有链路不受影响。
运行：.venv/bin/python -m pytest tests/test_recipe.py -q
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from uof.forecast import RegionEncoder, extract_regions, uniform_z0  # noqa: E402
from uof.io.synthetic import make_synthetic_scene  # noqa: E402
from uof.train import UOFTrainableModel, compute_losses, fit, SceneLoader  # noqa: E402
from uof.train.trainer import CFM_PARAM_PREFIX, build_param_groups  # noqa: E402

CFG = {
    "grid_size": (32, 32, 8),
    "voxel_size": 0.2,
    "origin": (-3.2, -3.2, -0.8),
    "T": 4,
    "T_fut": 4,
    "C": 6,
    "held_out_class": 9,
    "latent": 16,
    "d_feat": 16,
    "min_voxels": 8,
    "lambda": {"fm": 1.0, "occ": 1.0, "temp": 0.1, "geo": 0.0},
    "lambda_unc": 0.1,
    "lambda_cls": 1.0,
    "batch": 2,
}


def _scenes(n: int = 2) -> list:
    return [make_synthetic_scene(seed=i, cfg=CFG) for i in range(n)]


@pytest.fixture()
def _adam_recorder(monkeypatch):
    """捕获 fit() 内部构造的 Adam（fit 不返回 optimizer，用打点方式验证 param_groups）。"""
    instances = []

    class _Adam(torch.optim.Adam):
        def __init__(self, params, **kw):
            super().__init__(params, **kw)
            instances.append(self)

    monkeypatch.setattr(torch.optim, "Adam", _Adam)
    return instances


# --------------------------------------------------------------------------- #
# 1) z1_norm
# --------------------------------------------------------------------------- #
def test_z1_norm_bounded_and_smaller():
    """z1_norm=True：输出 = tanh(原始 MLP 输出)，逐维有界（<=2，实际 <=1）且范数更小。"""
    sc = make_synthetic_scene(seed=0, cfg=CFG)
    prob = np.zeros(sc.semantics.shape, dtype=np.float32)
    prob[sc.unknown_gt] = 0.9
    _, n, crops = extract_regions(prob, min_voxels=8)
    assert n >= 1, "合成场景应有未知区域"
    occ = sc.future_unknown_gt[0]

    enc_raw = RegionEncoder(d_latent=16, z1_norm=False)
    # 放大输出层，让原始输出有明显幅值（tanh 收缩效应可观测）
    with torch.no_grad():
        enc_raw.mlp[-1].weight.mul_(4.0)
        enc_raw.mlp[-1].bias.mul_(4.0)
    enc_norm = RegionEncoder(d_latent=16, z1_norm=True)
    enc_norm.load_state_dict(enc_raw.state_dict())  # 同一权重，对照归一化效果

    z_raw = enc_raw(crops, occ)      # 基线：原始 MLP 输出（值域不定）
    z_norm = enc_norm(crops, occ)    # 配方：tanh 归一化

    # False（基线）：形状/有限性不变
    assert z_raw.shape == (n, 16)
    assert torch.isfinite(z_raw).all()

    # True：恰好等于逐维 tanh(raw)，有界
    assert torch.allclose(z_norm, torch.tanh(z_raw), atol=1e-6)
    assert float(z_norm.detach().abs().max()) <= 1.0 + 1e-6   # tanh -> (-1,1)
    assert float(z_norm.detach().abs().max()) <= 2.0          # 任务要求的有界阈值

    # 归一化后范数严格更小（|tanh(x)| < |x|，x != 0 时逐维收缩）
    assert float(z_norm.detach().norm()) < float(z_raw.detach().norm())


def test_z1_norm_default_off_and_wiring():
    """默认（cfg 无 z1_norm 键 / False）：编码器与模型均不归一化（v0 基线）。"""
    assert RegionEncoder(d_latent=16).z1_norm is False          # 构造默认 False
    model = UOFTrainableModel(CFG)                               # cfg 无 z1_norm 键
    assert model.region_encoder.z1_norm is False
    model_on = UOFTrainableModel({**CFG, "z1_norm": True})       # 显式打开
    assert model_on.region_encoder.z1_norm is True


def test_z1_norm_end_to_end_step():
    """z1_norm=True：compute_losses 一步前向+反向，RegionEncoder 拿到有限梯度。

    感知概率路径可能因随机初始化无区域（bootstrap 延时）而跳过 CFM 分支；
    故用 GT 区域教师窗口（epoch=1）保证 CFM 分支（含 z1 归一化与 z0~U(-1,1)）
    真正执行并回传梯度。
    """
    torch.manual_seed(0)
    cfg = {**CFG, "z1_norm": True, "gt_region_bootstrap_epochs": 1}
    model = UOFTrainableModel(cfg)
    losses = compute_losses(_scenes(), model, cfg, "cpu", epoch=1)
    assert torch.isfinite(losses["total"])
    assert losses["n_with_regions"] == 2  # bootstrap 窗口：两个 scene 都有 GT 区域
    losses["total"].backward()
    grads = [p.grad for p in model.region_encoder.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


def test_uniform_z0_helper():
    """uniform_z0：U(-1,1) 有界起点（z1_norm 评测配套），形状/设备/值域正确。"""
    z = uniform_z0((4, 16))
    assert z.shape == (4, 16)
    assert float(z.min()) >= -1.0 and float(z.max()) < 1.0
    d = torch.device("cpu")
    z2 = uniform_z0((3, 8), device=d, dtype=torch.float32)
    assert z2.device == d and z2.dtype == torch.float32


# --------------------------------------------------------------------------- #
# 2) cfm_lr_scale
# --------------------------------------------------------------------------- #
def test_cfm_lr_scale_two_groups():
    """cfm_lr_scale=0.1：双参数组——CFM 臂 lr=base*0.1，其余 base；覆盖全部可训练参数。"""
    base_lr = 1e-3
    cfg = {**CFG, "cfm_lr_scale": 0.1}
    model = UOFTrainableModel(cfg)

    # 参数名匹配规则自证：CFM 臂 = named_parameters 键以 "cfm." 开头
    cfm_names = {n for n, _ in model.named_parameters() if n.startswith(CFM_PARAM_PREFIX)}
    assert cfm_names, f"应匹配到 CFM 臂参数（前缀 {CFM_PARAM_PREFIX!r}）"
    assert all(n.startswith("cfm.") for n in cfm_names)

    groups = build_param_groups(model, base_lr, 0.1)
    assert len(groups) == 2
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    for name, p in model.named_parameters():
        want = base_lr * 0.1 if name.startswith("cfm.") else base_lr
        assert lr_of[id(p)] == pytest.approx(want)
    n_covered = sum(len(g["params"]) for g in groups)
    n_train = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_covered == n_train


def test_cfm_lr_scale_default_single_group(_adam_recorder):
    """cfm_lr_scale=1.0（默认）：单参数组且 lr=base，与旧版 Adam(..., lr) 一致。"""
    base_lr = 1e-3
    model = UOFTrainableModel(CFG)

    groups = build_param_groups(model, base_lr, 1.0)
    assert len(groups) == 1
    assert groups[0]["lr"] == pytest.approx(base_lr)
    assert len(groups[0]["params"]) == sum(
        1 for p in model.parameters() if p.requires_grad
    )

    cfg = {**CFG, "epochs": 1, "lr": base_lr}  # cfg 无 cfm_lr_scale 键 -> 默认 1.0
    log = fit(model, SceneLoader(_scenes(), 2, seed=0), cfg, "cpu")
    assert log["steps"] == 1
    opt = _adam_recorder[0]
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["lr"] == pytest.approx(base_lr)


def test_cfm_lr_scale_two_groups_fit_recorded(_adam_recorder):
    """真实 fit（1 epoch）后 optimizer.param_groups：CFM 组 lr=base*0.1、其余 base。"""
    base_lr = 5e-4
    cfg = {**CFG, "epochs": 1, "batch": 2, "lr": base_lr, "cfm_lr_scale": 0.1}
    model = UOFTrainableModel(cfg)
    log = fit(model, SceneLoader(_scenes(), 2, seed=0), cfg, "cpu")
    assert log["steps"] == 1
    assert np.isfinite(log["final"]["total"])
    opt = _adam_recorder[0]
    assert len(opt.param_groups) == 2
    cfm_ids = {id(p) for p in model.cfm.parameters()}
    lrs = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        want = base_lr * 0.1 if name.startswith("cfm.") else base_lr
        assert lrs[id(p)] == pytest.approx(want)


# --------------------------------------------------------------------------- #
# 3) gt_region_bootstrap_epochs
# --------------------------------------------------------------------------- #
def test_gt_region_bootstrap_within_window_and_gt_source():
    """bootstrap=2、epochs=2：小训练不抛错、损失有限；窗口内区域 = GT 教师。"""
    cfg = {**CFG, "epochs": 2, "batch": 2, "lr": 1e-3, "gt_region_bootstrap_epochs": 2}
    model = UOFTrainableModel(cfg)
    scenes = _scenes()
    log = fit(model, SceneLoader(scenes, 2, seed=0), cfg, "cpu")
    assert len(log["losses"]) == 2 and log["epochs"] == 2
    assert all(np.isfinite(r["total"]) and np.isfinite(r["fm"]) for r in log["losses"])

    # perceive(region_source="gt") = unknown_gt 连通域提取（确定性参照）
    sc = scenes[0]
    per_gt = model.perceive(sc, "cpu", min_voxels=int(CFG["min_voxels"]), region_source="gt")
    rid_ref, n_ref, _ = extract_regions(
        np.asarray(sc.unknown_gt, dtype=np.float32),
        min_voxels=int(CFG["min_voxels"]), thresh=0.5,
    )
    assert n_ref >= 1, "合成场景 unknown_gt 应有区域"
    assert per_gt["n_regions"] == n_ref

    # 非法 region_source 报错
    with pytest.raises(ValueError):
        model.perceive(sc, "cpu", min_voxels=8, region_source="bogus")

    # 窗口内 compute_losses(epoch<=2)：bootstrap 区域非空（两个 scene 都有 GT 区域）
    l2 = compute_losses(scenes, model, cfg, "cpu", epoch=2)
    assert l2["n_with_regions"] == len(scenes)
    assert torch.isfinite(l2["total"])


def test_gt_region_bootstrap_switch_to_prob():
    """bootstrap=2、epochs=3：epoch3 起切回感知概率路径（弱断言：不 NaN）。

    epoch 语义：compute_losses(epoch) 的 epoch ∈ [1,N] 用 GT 教师，>N 用感知
    概率；eval/val 的 perceive 不传 region_source，默认 "prob"，不受开关影响。
    """
    import inspect

    cfg = {**CFG, "epochs": 3, "batch": 2, "lr": 1e-3, "gt_region_bootstrap_epochs": 2}
    model = UOFTrainableModel(cfg)
    scenes = _scenes()
    log = fit(model, SceneLoader(scenes, 2, seed=0), cfg, "cpu")
    assert len(log["losses"]) == 3
    assert all(np.isfinite(r["total"]) for r in log["losses"])  # 含 epoch3 切回期

    # eval 路径恒走感知概率：perceive 的 region_source 默认 "prob"（cli/eval 不传）
    sig = inspect.signature(model.perceive)
    assert sig.parameters["region_source"].default == "prob"

    # 窗口边界：epoch=1（窗口内）与 epoch=3（窗口外）都能算、不 NaN
    l1 = compute_losses(scenes, model, cfg, "cpu", epoch=1)
    l3 = compute_losses(scenes, model, cfg, "cpu", epoch=3)
    assert np.isfinite(float(l1["total"].detach())) and np.isfinite(float(l3["total"].detach()))


# --------------------------------------------------------------------------- #
# 4) 回归：默认开关 = 基线
# --------------------------------------------------------------------------- #
def test_default_switches_keep_baseline():
    """三开关全默认（false/1.0/0）：compute_losses 输出与不带开关的旧版 cfg 一致。"""
    model = UOFTrainableModel(CFG)  # cfg 不带新键（旧版行为）
    scenes = _scenes()

    def _run(cfg):
        torch.manual_seed(0)  # compute_losses 内部 randn/rand 同种子 -> 逐位一致
        return compute_losses(scenes, model, cfg, "cpu")

    def _val(d, k):
        v = d[k]
        return float(v.detach()) if isinstance(v, torch.Tensor) else float(v)

    base = _run(CFG)
    cfg_defaults = {**CFG, "z1_norm": False, "cfm_lr_scale": 1.0,
                    "gt_region_bootstrap_epochs": 0}
    with_keys = _run(cfg_defaults)
    for k in ("fm", "occ", "temp", "unc", "cls", "total"):
        assert _val(base, k) == pytest.approx(_val(with_keys, k), abs=1e-9)
    assert base["n_with_regions"] == with_keys["n_with_regions"]

    # 默认 bootstrap=0：显式传 epoch 也不改变行为（恒走感知概率）
    torch.manual_seed(0)
    again = compute_losses(scenes, model, cfg_defaults, "cpu", epoch=7)
    assert _val(again, "total") == pytest.approx(_val(base, "total"), abs=1e-9)


def test_smoke_config_defaults_regression():
    """configs/smoke.yaml 既有链路不受影响：加默认三键后输出不变 + 1 epoch fit 跑通。"""
    import yaml

    cfg_path = pathlib.Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
    smoke_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    scenes = [make_synthetic_scene(seed=i, cfg=smoke_cfg) for i in range(2)]
    model = UOFTrainableModel(smoke_cfg)

    torch.manual_seed(0)
    base = compute_losses(scenes, model, smoke_cfg, "cpu")
    cfg2 = {**smoke_cfg, "z1_norm": False, "cfm_lr_scale": 1.0,
            "gt_region_bootstrap_epochs": 0}
    torch.manual_seed(0)
    with_keys = compute_losses(scenes, model, cfg2, "cpu")

    def _val(d, k):
        v = d[k]
        return float(v.detach()) if isinstance(v, torch.Tensor) else float(v)

    for k in ("fm", "occ", "temp", "unc", "cls", "total"):
        assert _val(base, k) == pytest.approx(_val(with_keys, k), abs=1e-9)

    log = fit(model, SceneLoader(scenes, 2, seed=0), {**cfg2, "epochs": 1}, "cpu")
    assert log["steps"] == 1
    assert np.isfinite(log["final"]["total"])