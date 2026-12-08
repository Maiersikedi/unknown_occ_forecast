"""UOF 感知层（perception）包。

职责：把多帧体素特征编码成单帧时空特征，产出四态未知占据 logits、
感知不确定性（percep_unc ∈ (0,1)）与场景级运动统计向量，以及供后续
VLM 对齐用的 prompt embedding 占位。

模块边界见 PROJECT_CONTRACT.md §3/§4：本包只依赖 torch，不依赖
io/forecast/eval/train 等其他子代理模块（保证可独立编译与测试）。

对外接口：
- TemporalEncoder(d_in, d_out, T_in).forward(x (T,C,X,Y,Z), mask (X,Y,Z) bool) -> feat (C',X,Y,Z)
- UnknownHead(d_feat, n_state=4).forward(feat (C',X,Y,Z)) -> logits (4,X,Y,Z)
- PerceptionUncertainty(d_feat).forward(feat) -> (percep_unc (1,X,Y,Z), motion_feat (L,))
- PromptBank(n_prompts=5, D=256) -> embeddings (5, D)
"""

from .temporal_encoder import TemporalEncoder
from .unknown_head import UnknownHead
from .uncertainty import PerceptionUncertainty
from .prompt_bank import PromptBank

__all__ = [
    "TemporalEncoder",
    "UnknownHead",
    "PerceptionUncertainty",
    "PromptBank",
]