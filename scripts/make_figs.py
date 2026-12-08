# -*- coding: utf-8 -*-
"""生成论文图（纯 Python → SVG，无 matplotlib 依赖）。

- fig_metrics.svg：四轮 S1 实验的 IoU / NLL / ECE / tsc 对比柱状图
- fig_curves.svg：guard3b 36-epoch 训练曲线（total/fm/cls，标记 cls 晚发爆炸与早停 best epoch）
"""
import pathlib

OUT = pathlib.Path("/home/mkd/project/unknown_occ_forecast/docs/figs")
OUT.mkdir(parents=True, exist_ok=True)

ROUNDS = ["R1 (8ep)", "G1 (30ep)", "G2c (24ep)", "G3b (36ep)"]
METRICS = {
    "IoU": [0.5193, 0.5138, 0.5168, 0.5243],
    "NLL↓": [0.5968, 0.5453, 0.5174, 0.5096],
    "ECE↓": [0.1575, 0.1466, 0.1618, 0.1321],
    "tsc": [0.8123, 0.7769, 0.8211, 0.7618],
}
COLORS = ["#5b8fd4", "#e0913a", "#4fae7a", "#b45bc4"]
W, H = 720, 420
PAD_L, PAD_R, PAD_T, PAD_B = 60, 20, 50, 60


def panel_svg(metrics):
    n = len(ROUNDS)
    pw = (W - PAD_L - PAD_R) / len(metrics)
    ph = H - PAD_T - PAD_B
    parts = []
    for mi, (name, vals) in enumerate(metrics.items()):
        x0 = PAD_L + mi * pw
        vmax = max(vals) * 1.15
        bw = pw * 0.16
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{PAD_T - 12}" class="tb" text-anchor="middle">{name}</text>')
        base = H - PAD_B
        for i, v in enumerate(vals):
            bh = ph * v / vmax
            bx = x0 + pw * 0.14 + i * (bw + pw * 0.045)
            by = base - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{COLORS[i]}" opacity="0.9"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" class="tv" text-anchor="middle">{v:.3f}</text>')
        parts.append(f'<line x1="{x0 + 4:.1f}" y1="{base}" x2="{x0 + pw - 4:.1f}" y2="{base}" stroke="#99a"/>')
    # legend
    lx = PAD_L
    for i, r in enumerate(ROUNDS):
        parts.append(f'<rect x="{lx}" y="{H - 26}" width="12" height="12" fill="{COLORS[i]}"/>')
        parts.append(f'<text x="{lx + 18}" y="{H - 16}" class="tv">{r}</text>')
        lx += 150
    return "\n".join(parts)


FULL = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <style>
    .tb {{ font-family:Consolas,monospace; font-size:13px; font-weight:bold; fill:#223; }}
    .tv {{ font-family:Consolas,monospace; font-size:10.5px; fill:#334; }}
    .t {{ font-family:Consolas,monospace; font-size:12px; fill:#334; }}
  </style>
  <rect width="{W}" height="{H}" fill="#fdfdff"/>
  <text x="16" y="24" class="tb" font-size="15">S1 oracle-upper-bound: metric comparison (full 5,419-frame val, h=1)</text>
{panel_svg(METRICS)}
</svg>
'''
(OUT / "fig_metrics.svg").write_text(FULL, encoding="utf-8")
print("fig_metrics.svg OK")


# ---------- 训练曲线（guard3b 36 epoch） ----------
TOTAL = [1.9222, 1.8807, 1.8842, 1.8459, 1.8308, 1.8401, 1.8623, 1.8540, 1.8497, 1.8509,
         1.8030, 1.8433, 1.8835, 2.0541, 2.3341, 2.7732, 4.0547, 4.6424, 10.2601, 19.8875,
         28.2384, 30.9260, 35.9780, 46.7500, 50.6799, 52.9875, 48.6201, 54.7086, 37.1106,
         51.9112, 38.9794, 43.1232, 31.5481, 163.8805, 44.7907, 31.2425]
CLS = [1.4846, 1.4488, 1.4787, 1.4618, 1.4713, 1.4707, 1.4491, 1.4812, 1.4793, 1.4876,
       1.4651, 1.4757, 1.5045, 1.6672, 1.9473, 2.4150, 3.6243, 4.2981, 9.9236, 19.4839,
       27.8701, 30.5134, 35.6055, 46.3283, 50.2374, 52.5802, 48.2262, 54.2511, 36.7060,
       51.4273, 38.5648, 42.6567, 31.1124, 163.1408, 44.3362, 30.7795]
BEST = 11  # e11 total 1.8030

W2, H2 = 760, 400
PL, PR, PT, PB = 64, 20, 46, 52
pw, ph = W2 - PL - PR, H2 - PT - PB
vmax = 170.0
n = len(TOTAL)


def xy(i, v):
    x = PL + pw * i / (n - 1)
    y = PT + ph * (1 - min(v, vmax) / vmax)
    return x, y


pts_t = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(i, v) for i, v in enumerate(TOTAL)))
pts_c = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(i, v) for i, v in enumerate(CLS)))
# 对数参考线（v=1.9 与 v=50）
lines = []
for ref, lab in ((1.9, "1.9"), (50.0, "50")):
    _, yref = xy(0, ref)
    lines.append(f'<line x1="{PL}" y1="{yref:.1f}" x2="{PL + pw}" y2="{yref:.1f}" stroke="#ccd" stroke-dasharray="4 4"/>')
    lines.append(f'<text x="{PL - 8}" y="{yref + 4:.1f}" class="tv" text-anchor="end">{lab}</text>')
bx, _ = xy(BEST - 1, 1.9)
bx_lbl = f'<line x1="{bx:.1f}" y1="{PT}" x2="{bx:.1f}" y2="{PT + ph}" stroke="#4a7" stroke-width="2" stroke-dasharray="5 4"/>'
bx_txt = f'<text x="{bx + 6:.1f}" y="{PT + 14}" class="tv" fill="#376">best epoch 11</text>'
curve = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W2}" height="{H2}" viewBox="0 0 {W2} {H2}">
  <style>
    .tb {{ font-family:Consolas,monospace; font-size:13px; font-weight:bold; fill:#223; }}
    .tv {{ font-family:Consolas,monospace; font-size:10.5px; fill:#445; }}
    .ax {{ stroke:#778; stroke-width:1.2; }}
  </style>
  <rect width="{W2}" height="{H2}" fill="#fdfdff"/>
  <text x="14" y="22" class="tb" font-size="14">G3b training curves (36 epochs): late-onset cls explosion, early-stop recovery</text>
  <text x="14" y="38" class="tv">total (blue) / cls (red); dashed refs at 1.9 and 50; green = selected best epoch</text>
  <line x1="{PL}" y1="{PT + ph}" x2="{PL + pw}" y2="{PT + ph}" class="ax"/>
  <line x1="{PL}" y1="{PT}" x2="{PL}" y2="{PT + ph}" class="ax"/>
  {"".join(lines)}
  {bx_lbl}
  {bx_txt}
  <polyline points="{pts_t}" fill="none" stroke="#2d6fd6" stroke-width="2"/>
  <polyline points="{pts_c}" fill="none" stroke="#c43b3b" stroke-width="2"/>
  <text x="{PL + pw/2:.1f}" y="{H2 - 26}" class="tv" text-anchor="middle">epoch</text>
</svg>
'''
(OUT / "fig_curves.svg").write_text(curve, encoding="utf-8")
print("fig_curves.svg OK")