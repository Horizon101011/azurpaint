"""Shared Unity Sprite helpers for independent UI icon renderers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _refid(value: Any) -> int:
    if isinstance(value, dict):
        return int(value.get("m_PathID", value.get("path_id", 0)))
    if isinstance(value, int):
        return value
    raise TypeError(f"Unsupported Unity object reference: {value!r}")


def _rgba_image(value: Image.Image | str | Path) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGBA")
    with Image.open(value) as src:
        return src.convert("RGBA")


def _over(bg: np.ndarray, icon: np.ndarray) -> np.ndarray:
    """Legacy-compatible straight-alpha composite, returning BGR RGB data.

    Preserve the old pipeline's convention of discarding final Alpha after
    overlay, so geometry (not compositing convention) is the changed variable.
    """
    src = icon.astype(np.float32) / 255.0
    dst = bg.astype(np.float32) / 255.0
    src_a = src[:, :, 3:4]
    dst_a = dst[:, :, 3:4]
    out_a = src_a + dst_a * (1 - src_a)
    pre = src[:, :, :3] * src_a + dst[:, :, :3] * dst_a * (1 - src_a)
    rgb = np.divide(pre, out_a, out=np.zeros_like(pre), where=out_a > 1e-8)
    out = np.concatenate([rgb, out_a], axis=2)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)[:, :, :3]
