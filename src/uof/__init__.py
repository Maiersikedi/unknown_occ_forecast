"""UOF —— Open-World 未知物体未来占据预测（unknown_occ_forecast）。

包结构（各子代理实现，接口见 PROJECT_CONTRACT.md §4）：
  io/        数据层：SceneData 统一格式 / Occ3D 加载 / LOCO 四态 / 合成 / 未来 GT / 连通域
  perception/感知层：时序编码、四态未知头、感知不确定性、prompt 占位
  forecast/  预测层：区域提取 + 条件流匹配 + ODE 采样 + 解码 + 区域编码
  eval/      评测层：分层指标、时序一致性、覆盖-多样性、NLL/ECE 校准
  train/     训练层：模型装配、损失合成、最小训练循环
  cli/       命令行：train / eval / smoke
"""

from uof import io, perception, forecast, eval, train, cli  # noqa: F401

__version__ = "0.1.0"
__all__ = ["io", "perception", "forecast", "eval", "train", "cli"]