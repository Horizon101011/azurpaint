"""Offline portrait renderer for Azur Lane Painting prefabs.

This module deliberately bypasses ``azurpaint.create(trim=True, downscale=True)``.
It composes the pre-existing scene layers into an untrimmed in-memory canvas,
then maps the Prefab's ``frameContain/biandui`` marker to a fixed 154x190
portrait ROI used by the downstream hashing pipeline.

Dependencies (optional to the base azurpaint install): numpy,
opencv-python-headless.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
  from .main import Azurpaint


PORTRAIT_SIZE = (154, 190)
CROP_Y = 181.0
UI_SCALE = 2.0 / 3.0
PORTRAIT_BG_SPRITE_PATH_ID = 6399283687414366503
# Keep the legacy vanguard-aligned registration as the single canonical target.
MASK_X = 687.666666666667
CROP_X = 688.0


def _node_biandui(root: Any) -> Any:
  """Use the actual frameContain/biandui marker, not a same-named sibling."""
  frame = root.find_child("frameContain")
  marker = frame.find_child("biandui") if frame is not None else None
  if marker is None or marker.RectTransform is None:
    raise ValueError("Painting Prefab is missing frameContain/biandui RectTransform")
  return marker



def _marker_canvas_geometry(marker: Any) -> tuple[float, float, float, float]:
  """Locate biandui in the untrimmed Painting canvas."""
  rect = marker.RectTransform
  bw = rect.size_delta.x * marker.scale.x
  bh = rect.size_delta.y * marker.scale.y

  root = marker.root
  frame = marker.parent
  anchor_pos = rect.anchor_pos

  if root.RectTransform is None:
    raise ValueError("Painting root RectTransform missing")

  if frame is None or frame.name != "frameContain":
    raise ValueError("Expected frameContain/biandui")

  root_rect = root.RectTransform
  rw = root_rect.size_delta.x
  rh = root_rect.size_delta.y

  cx = root.global_offset.x + rw / 2 + anchor_pos.x * frame.scale.x
  cy = root.global_offset.y + rh / 2 - anchor_pos.y * frame.scale.y

  if bw <= 0 or bh <= 0:
    raise ValueError(f"Invalid biandui size: {(bw, bh)}")

  return cx, cy, bw, bh



def portrait_painting_matrix(
  marker: Any, *, ui_scale: float = UI_SCALE
) -> tuple[np.ndarray, dict[str, Any]]:
  """Map untrimmed azurpaint canvas pixels into the fixed portrait ROI."""
  if ui_scale <= 0:
    raise ValueError("ui_scale must be positive")

  cx, cy, bw, bh = _marker_canvas_geometry(marker)
  scale = 232.0 * ui_scale / bw
  target_x = MASK_X + 232.0 * ui_scale / 2.0 - CROP_X
  target_y = 156.333333333333 + (650.0 / 2.0 - 12.5) * ui_scale - CROP_Y
  matrix = np.array([
    [scale, 0.0, target_x - scale * cx],
    [0.0, scale, target_y - scale * cy],
  ], dtype=np.float64)
  return matrix, {
    "marker_center_canvas": [cx, cy],
    "marker_size_canvas": [bw, bh],
    "marker_target": [target_x, target_y],
    "scale": scale,
    "matrix": matrix.tolist(),
    "registration": "formationui_vanguard_legacy",
  }



def _warp_rgba(image: Image.Image, matrix: np.ndarray, size: tuple[int, int]) -> Image.Image:
  source = np.asarray(image.convert("RGBA"), dtype=np.uint8)
  warped = cv2.warpAffine(
    source, matrix, size, flags=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
  )
  return Image.fromarray(warped, "RGBA")



def _load_image(source: str | Path | Image.Image) -> Image.Image:
  if isinstance(source, Image.Image):
    return source.convert("RGBA")
  with Image.open(source) as opened:
    return opened.convert("RGBA")



def _background_warp(
  source: Image.Image, *, ui_scale: float = UI_SCALE
) -> tuple[Image.Image, np.ndarray]:
  """Draw the rarity background Sprite into the portrait ROI.

  The rarity Image uses a 222x628 UI RectTransform inside FormationUI.
  Source dimensions may be 180x256 or 184x256, so X and Y factors must be
  computed independently.
  """
  bg_x = MASK_X + (232.0 - 222.0) * ui_scale / 2.0
  matrix = np.array([
    [222.0 * ui_scale / source.width, 0.0, bg_x - CROP_X],
    [0.0, 628.0 * ui_scale / source.height, 156.333333333333 - CROP_Y],
  ], dtype=np.float64)
  return _warp_rgba(source, matrix, PORTRAIT_SIZE), matrix



def _load_portrait_bg(
  source: str | Path | Image.Image, *, path_id: int = PORTRAIT_BG_SPRITE_PATH_ID
) -> Image.Image:
  """Load an already extracted Sprite PNG or a raw formationui_atlas Bundle."""
  if isinstance(source, Image.Image):
    return source.convert("RGBA")
  source = Path(source)
  if source.suffix.lower() in (".png", ".webp", ".tiff"):
    return _load_image(source)

  import UnityPy

  env = UnityPy.load(str(source))
  candidates = [
    obj for obj in env.objects
    if obj.type.name == "Sprite" and obj.path_id == path_id
  ]
  if len(candidates) != 1:
    raise ValueError(
      f"Cannot find fleet_bg Sprite PathID={path_id} in {source} "
      f"(found {len(candidates)})"
    )
  sprite = candidates[0].parse_as_object()
  if sprite.m_Name != "fleet_bg":
    raise ValueError(f"Unexpected Sprite at {path_id}: {sprite.m_Name}")
  return sprite.image.convert("RGBA")



def _portrait_bg_center_rgba(sprite: Image.Image) -> tuple[int, int, int, int]:
  """Sample the UI Image's 9-slice center (62x77, L35 R21 T33 B18).

  The portrait ROI lies within the central stretch region of the 900x700
  ``fleet_bg`` Image. Sampling the center is sufficient for this fixed
  geometry; it would not be a general nine-slice renderer.
  """
  if sprite.size == (62, 77):
    x = (35 + (sprite.width - 21)) // 2
    y = (33 + (sprite.height - 18)) // 2
  else:
    raise ValueError(
      f"Unexpected fleet_bg Sprite size {sprite.size}; expected 62x77. "
      "Different UI atlas needs its own nine-slice metadata."
    )
  return tuple(int(c) for c in sprite.convert("RGBA").getpixel((x, y)))



def compose_portrait_layers(
  painting: Image.Image,
  background: str | Path | Image.Image,
  portrait_background: str | Path | Image.Image,
  *,
  ui_scale: float = UI_SCALE,
) -> tuple[Image.Image, dict[str, Any]]:
  """Layer ordering: black -> fleet_bg center -> rarity background -> painting.

  ``painting`` MUST already be an RGBA 154x190 crop, not a complete painting.
  """
  if painting.size != PORTRAIT_SIZE:
    raise ValueError(f"Expected warped painting size {PORTRAIT_SIZE}, got {painting.size}")
  rarity, background_matrix = _background_warp(_load_image(background), ui_scale=ui_scale)
  sprite = _load_portrait_bg(portrait_background)
  portrait_rgba = _portrait_bg_center_rgba(sprite)
  result = Image.new("RGBA", PORTRAIT_SIZE, (0, 0, 0, 255))
  result.alpha_composite(Image.new("RGBA", PORTRAIT_SIZE, portrait_rgba))
  result.alpha_composite(rarity)
  result.alpha_composite(painting.convert("RGBA"))
  return result.convert("RGB"), {
    "fleet_bg_center_rgba": list(portrait_rgba),
    "background_matrix": background_matrix.tolist(),
    "bottom_layer": [0, 0, 0],
    "output_size": list(PORTRAIT_SIZE),
  }



def render_portrait(
  az: "Azurpaint",
  *,
  background: str | Path | Image.Image,
  portrait_background: str | Path | Image.Image | None = None,
  ui_scale: float = UI_SCALE,
) -> tuple[Image.Image, dict[str, Any]]:
  """Generate complete portrait from loaded Prefab + dependent Unity assets.

  ``az.load_dependencies()`` should be called beforehand. No intermediate
  image is saved, and neither trimming nor 2048-pixel downscale is performed.
  """
  root = az.gameobject
  marker = _node_biandui(root)
  mat, geometry = portrait_painting_matrix(marker, ui_scale=ui_scale)
  raw = az.create(trim=False, downscale=False, include_hx=False)
  if raw.mode != "RGBA":
    raw = raw.convert("RGBA")
  mx, my = geometry["marker_center_canvas"]
  if not (-raw.width < mx < 2 * raw.width and -raw.height < my < 2 * raw.height):
    raise ValueError(
      f"biandui is implausibly far outside painting canvas: "
      f"marker=({mx:.2f},{my:.2f}), canvas={raw.size}"
    )
  painting = _warp_rgba(raw, mat, PORTRAIT_SIZE)
  if painting.getchannel("A").getbbox() is None:
    raise RuntimeError(
      "Portrait painting crop is completely transparent. "
      f"raw_size={raw.size}, "
      f"raw_bbox={raw.getbbox()}, "
      f"marker={geometry['marker_center_canvas']}, "
      f"matrix={mat.tolist()}"
    )
  if portrait_background is None:
    portrait_background = Path(az.path) / "ui" / "formationui_atlas"
  result, ui_meta = compose_portrait_layers(
    painting, background, portrait_background, ui_scale=ui_scale
  )
  return result, {
    "prefab": az.prefab.as_posix(),
    "painting_canvas_size": list(raw.size),
    "painting_geometry": geometry,
    "ui": ui_meta,
  }
