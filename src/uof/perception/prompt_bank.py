"""PromptBank —— 五组 prompt embedding 占位（v0）。

职责（契约 §4）：返回 known/unknown/obstacle/risk/free 五组 prompt 的
embedding 占位，形状 (n_prompts, D)，每行对应一组概念。可学习（nn.Parameter）。

后续接 VLM 对齐（docstring 声明，v0 不实现）：
1. 把每组 prompt 的文本经 VLM/CLIP 文本编码器得到 e_i (D,)；
2. 训练目标 = 拉近本组可学习 embedding 与该文本 embedding 的余弦距离，
   并拉远与其他组的距离（contrastive / cosine alignment loss）；
3. 生成侧把 (5, D) 作为条件注入 CFM 的 Conditioning（FiLM）层。

初始化：固定随机种子（seed 参数）的 randn*0.1，保证可复现。
"""

from __future__ import annotations

import torch
import torch.nn as nn

# 五组概念名（顺序锚定，不可改动）
PROMPT_GROUPS: tuple[str, ...] = ("known", "unknown", "obstacle", "risk", "free")


class PromptBank(nn.Module):
    """五组 prompt 的可学习 embedding 占位。

    Args:
        n_prompts: 组数，默认 5（与 PROMPT_GROUPS 对齐；若不等于 5 仅告警，
            仍按 n_prompts 建表，供未来扩展）。
        D: embedding 维度（后续 VLM 对齐时的对齐空间维度），默认 256。
        seed: 固定随机种子，保证初始化可复现。
    """

    def __init__(self, n_prompts: int = 5, D: int = 256, seed: int = 0) -> None:
        super().__init__()
        if n_prompts <= 0 or D <= 0:
            raise ValueError(f"n_prompts/D 必须为正，got ({n_prompts}, {D})")
        if n_prompts != len(PROMPT_GROUPS):
            # 契约固定五组；扩展维度时仅告警不报错
            import warnings

            warnings.warn(
                f"n_prompts={n_prompts} != 契约组数 {len(PROMPT_GROUPS)}，"
                "默认五组概念名不再一一对应，请确认用途"
            )
        self.n_prompts = int(n_prompts)
        self.D = int(D)
        self.group_names: tuple[str, ...] = PROMPT_GROUPS
        gen = torch.Generator().manual_seed(int(seed))
        # 可学习占位：randn*0.1 保持小模长，避免初始即主导梯度
        self.embeddings = nn.Parameter(
            torch.randn(self.n_prompts, self.D, generator=gen) * 0.1
        )

    def forward(self) -> torch.Tensor:
        """返回五组 prompt 的 embedding。

        Returns:
            emb: (n_prompts, D) float，requires_grad=True 的可学习参数张量。
        """
        return self.embeddings

    def group(self, name: str) -> torch.Tensor:
        """取某一组的 embedding 向量。

        Args:
            name: PROMPT_GROUPS 中的一个组名。

        Returns:
            vec: (D,) float。
        """
        if name not in PROMPT_GROUPS:
            raise KeyError(f"未知组名 {name!r}，可选 {list(PROMPT_GROUPS)}")
        return self.embeddings[PROMPT_GROUPS.index(name)]