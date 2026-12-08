"""LOCO 标签重映射：四态（free/background/known/unknown），契约 §1/§2。"""
from __future__ import annotations

import numpy as np

from .occ3d_loader import GO_IDX, FREE_IDX, THING_CLASSES, STUFF_CLASSES

# 四态编码（契约唯一真源）
FREE, BACKGROUND, KNOWN, UNKNOWN = 0, 1, 2, 3


def make_loco_labels(semantics: np.ndarray, held_out: int) -> tuple:
    """把 Occ3D 语义类重映射为四态 + 未知 GT。

    规则（契约 §1）：
        held_out 类 ∪ GO(0) → 3 unknown_thing
        thing 类（除 held_out、GO）→ 2 known_thing
        stuff 类（11..16）  → 1 background
        free(17)            → 0 free

    Args:
        semantics: int (X,Y,Z) Occ3D 类索引。
        held_out:  留出类索引（LOCO），如 9=trailer；可取 0 表示"仅 GO 为未知"。

    Returns:
        four_state: int64 (X,Y,Z) 四态编码。
        unknown_gt: bool (X,Y,Z) 未知占据 GT。
    """
    sem = np.asarray(semantics, dtype=np.int64)
    four = np.full(sem.shape, FREE, dtype=np.int64)
    four[np.isin(sem, list(STUFF_CLASSES))] = BACKGROUND
    known = np.isin(sem, [c for c in THING_CLASSES if c != held_out])
    four[known] = KNOWN
    if held_out == GO_IDX:
        unk_mask = sem == GO_IDX
    else:
        unk_mask = (sem == held_out) | (sem == GO_IDX)
    four[unk_mask] = UNKNOWN
    return four, unk_mask
