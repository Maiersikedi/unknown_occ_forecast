"""uof.forecast —— 预测层模块（契约 §4 forecast/*）。

未知占据区域 -> 区域级稀疏潜变量 -> 条件流匹配生成未来占据潜 -> 解码回稀疏体素。
v0 目标为"区域级"（不做实例化）。

导出：
    extract_regions            区域提取（uof.forecast.regions）
    Conditioning / make_cond   FiLM 条件注入与条件向量构造（conditioning）
    CFMNet                     条件流匹配网络：velocity / loss_ot（cfm）
    euler_sample / sample_topk ODE 采样 / Top-k 多样性采样（sampler）
    uniform_z0               有界噪声先验起点 U(-1,1)（z1_norm 评测配套，sampler）
    Decoder                    区域潜 -> 体素占用 logits（decoder）
    RegionEncoder              区域占据 -> 潜变量 z1（encoder，CFM 目标端压缩，
                               集成代理新增，见 UOF 训练链路）
"""

from uof.forecast.regions import extract_regions
from uof.forecast.conditioning import Conditioning, make_cond
from uof.forecast.cfm import CFMNet
from uof.forecast.sampler import euler_sample, sample_topk, uniform_z0
from uof.forecast.decoder import Decoder
from uof.forecast.encoder import RegionEncoder

__all__ = [
    "extract_regions",
    "Conditioning",
    "make_cond",
    "CFMNet",
    "euler_sample",
    "sample_topk",
    "uniform_z0",
    "Decoder",
    "RegionEncoder",
]