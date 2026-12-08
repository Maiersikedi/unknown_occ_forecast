"""UOF 评测层：分层指标与校准（纯 numpy，屏蔽 torch）。

契约 §4（eval/metrics.py、eval/calibration.py）的唯一实现入口。
本包提供：

- ``unknown_iou`` / ``stratified_report``：未知占据的 IoU/Recall/Precision 及
  按 (类别 × 预测时域 × 距离 × 遮挡) 分层的报告；
- ``temporal_consistency``：相邻预测时域的时序一致性；
- ``chamfer_d``：稀疏点云最近邻平均距离（纯 numpy，禁止 scipy）；
- ``coverage_diversity``：生成样本覆盖度与多样性；
- ``nll_ecal``：按感知不确定性分箱的二分类 NLL 与 ECE 可靠性曲线。

所有函数签名与契约 §4 一致，可直接被 cli/eval.py 复用。
"""

from .metrics import (
    chamfer_d,
    coverage_diversity,
    stratified_report,
    temporal_consistency,
    unknown_iou,
)
from .calibration import nll_ecal

__all__ = [
    "unknown_iou",
    "stratified_report",
    "temporal_consistency",
    "chamfer_d",
    "coverage_diversity",
    "nll_ecal",
]