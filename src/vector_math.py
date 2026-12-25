"""Shared vector math utilities for campaign and memory retrieval."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cosine_similarity(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Return the cosine similarity between two 1-D numeric vectors.

    Converts inputs to ``np.float32`` arrays (zero-copy when already float32)
    and returns ``0.0`` when either vector is empty or has zero norm.
    """
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.size == 0 or vb.size == 0:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    denom = na * nb
    if na == 0.0 or nb == 0.0 or denom == 0.0:
        return 0.0
    return float(np.dot(va, vb)) / denom
