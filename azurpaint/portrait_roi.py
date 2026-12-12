"""Stand-alone ROI renderer for a 154x190 Painting portrait.

This module intentionally does not import ``azurpaint.portrait``. Once ROI
parity has been validated, the full-canvas renderer can be deleted without
changing the production rendering path.
"""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PIL import Image

from .native_ui import SimpleImage, Sprite, blend_opaque, pixel_centers

if TYPE_CHECKING:
    from .main import Azurpaint


PORTRAIT_SIZE = (154, 190)
CROP_Y = 181.0
UI_SCALE = 2.0 / 3.0
# Keep the legacy vanguard-aligned registration as the single canonical target.
MASK_X = 687.666666666667
CROP_X = 688.0
# Fixed portrait crops for the main and vanguard cards at 1280x720.
FORMATION_SLOT_X = (63, 249, 435, 688, 874, 1060)
FORMATION_REFERENCE_SIZE = (1920, 1080)
CANVAS_REFERENCE_PIXELS_PER_UNIT = 100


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
  source: str | Path | Image.Image, *, path_id: int | None = None
) -> Image.Image:
  """Load an already extracted Sprite PNG or a raw formationui_atlas Bundle."""
  if isinstance(source, Image.Image):
    return source.convert("RGBA")
  source = Path(source)
  if source.suffix.lower() in (".png", ".webp", ".tiff"):
    return _load_image(source)

  import UnityPy

  env = UnityPy.load(str(source))
  # Sprite PathIDs change when the client rebuilds the atlas.
  candidates = [
    obj for obj in env.objects
    if obj.type.name == "Sprite" and (path_id is None or obj.path_id == path_id)
    and obj.peek_name() == "fleet_bg"
  ]
  if len(candidates) != 1:
    raise ValueError(f"Expected one fleet_bg Sprite in {source}, found {len(candidates)}")
  return candidates[0].parse_as_object().image.convert("RGBA")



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


def _component(node: Any, kind: str, field: str | None = None) -> Any:
    matches = []
    for pair in node.m_Component:
        reader = pair.component.deref()
        if reader.type.name == kind and (field is None or field in reader.parse_as_dict()):
            matches.append(reader)
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} component at FormationUI/{node.m_Name}")
    return matches[0].parse_as_object()


def _formation_child(node: Any, *names: str) -> Any:
    for name in names:
        transform = _component(node, "RectTransform")
        children = [ptr.deref_parse_as_object().m_GameObject.deref_parse_as_object()
                    for ptr in transform.m_Children]
        matches = [child for child in children if child.m_Name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one FormationUI/{node.m_Name}/{name} node")
        node = matches[0]
    return node


def _formation_rect(
    node: Any, parent: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    transform = _component(node, "RectTransform")
    rotation = transform.m_LocalRotation
    if not np.allclose([rotation.x, rotation.y, rotation.z, abs(rotation.w)], [0, 0, 0, 1]):
        raise ValueError(f"Unsupported rotation at FormationUI/{node.m_Name}")
    parent_x, parent_y, parent_width, parent_height = parent
    axes = []
    for axis, parent_size in (("x", parent_width), ("y", parent_height)):
        lo = getattr(transform.m_AnchorMin, axis)
        hi = getattr(transform.m_AnchorMax, axis)
        pivot = getattr(transform.m_Pivot, axis)
        position = getattr(transform.m_AnchoredPosition, axis)
        size = (hi - lo) * parent_size + getattr(transform.m_SizeDelta, axis)
        size *= getattr(transform.m_LocalScale, axis)
        origin = (lo + (hi - lo) * pivot) * parent_size + position - pivot * size
        axes.append((origin, size))
    (left, width), (bottom, height) = axes
    return parent_x + left, parent_y + parent_height - bottom - height, width, height


def _formation_sprite(image: Any, expected: str) -> Any:
    sprite = image.m_Sprite.deref_parse_as_object()
    if sprite.m_Name != expected:
        raise ValueError(f"Expected FormationUI Sprite {expected!r}, found {sprite.m_Name!r}")
    return sprite


def _formation_style(node: Any, image: Any, *, sliced: bool = False) -> SimpleImage:
    if image.m_Type != int(sliced) or image.m_UseSpriteMesh or image.m_Material:
        raise ValueError(f"Unexpected Image settings at FormationUI/{node.m_Name}")
    pivot = _component(node, "RectTransform").m_Pivot
    rgba = image.m_Color
    return SimpleImage(not sliced and bool(image.m_PreserveAspect), (pivot.x, pivot.y),
                       (rgba.r, rgba.g, rgba.b, rgba.a))


def _formation_slice_center(
    node: Any,
    rect: tuple[float, float, float, float],
    name: str,
    textures: dict[int, np.ndarray],
) -> tuple[Sprite, tuple[float, float, float, float], SimpleImage]:
    """Resolve the stretched center of a nine-sliced Image behind the six ROIs."""
    image = _component(node, "MonoBehaviour", "m_Sprite")
    asset = _formation_sprite(image, name)
    sprite = Sprite.from_asset(asset, textures)
    border = asset.m_Border
    texture_x, texture_y, width, height = sprite.texture_rect
    inner_width = width - border.x - border.z
    inner_height = height - border.y - border.w
    center = replace(
        sprite,
        logical_size=(inner_width, inner_height),
        texture_rect=(texture_x + border.x, texture_y + border.y, inner_width, inner_height),
        trim=(0, 0),
    )
    x, y, w, h = rect
    pixels_per_unit = asset.m_PixelsToUnits * image.m_PixelsPerUnitMultiplier
    size_scale = CANVAS_REFERENCE_PIXELS_PER_UNIT / pixels_per_unit
    destination = (
        (x + border.x * size_scale) * UI_SCALE,
        (y + border.w * size_scale) * UI_SCALE,
        (w - (border.x + border.z) * size_scale) * UI_SCALE,
        (h - (border.y + border.w) * size_scale) * UI_SCALE,
    )
    return center, destination, _formation_style(node, image, sliced=True)


def load_formation_backdrop(assets: str | Path) -> Image.Image:
    """Render the static FormationUI backdrop averaged across its six portrait slots."""
    import UnityPy

    root = Path(assets)
    env = UnityPy.load(*(str(root / p) for p in (
        "ui/formationui", "ui/formationui_atlas", "commonbg/formation_bg", "ui/commonui_atlas",
    )))
    scenes = [r for r in env.objects if r.type.name == "GameObject"
              and r.peek_name() == "FormationUI"]
    if len(scenes) != 1:
        raise ValueError(f"Expected one FormationUI Prefab in {root}")
    scene = scenes[0].parse_as_object()

    textures: dict[int, np.ndarray] = {}
    stage_node = _formation_child(scene, "bg")
    stage_image = _component(stage_node, "MonoBehaviour", "m_Sprite")
    stage_sprite = Sprite.from_asset(_formation_sprite(stage_image, "formation_bg"), textures)
    stage_style = _formation_style(stage_node, stage_image)
    fitter = _component(stage_node, "MonoBehaviour", "m_AspectRatio")
    if fitter.m_AspectMode != 4:
        raise ValueError("FormationUI background must use EnvelopeParent")
    reference_width, reference_height = FORMATION_REFERENCE_SIZE
    screen_width, screen_height = reference_width * UI_SCALE, reference_height * UI_SCALE
    stage_height = max(screen_height, screen_width / fitter.m_AspectRatio)
    stage_width = max(screen_width, screen_height * fitter.m_AspectRatio)
    stage_rect = ((screen_width - stage_width) / 2, (screen_height - stage_height) / 2,
                  stage_width, stage_height)

    adapt = _formation_child(scene, "adapt")
    grid = _formation_child(adapt, "bg_fleet")
    grid_image = _component(grid, "MonoBehaviour", "m_Sprite")
    grid_sprite = Sprite.from_asset(_formation_sprite(grid_image, "grid_main"), textures)
    grid_style = _formation_style(grid, grid_image)
    reference = (0, 0, reference_width, reference_height)
    adapt_rect = _formation_rect(adapt, reference)
    gx, gy, gw, gh = _formation_rect(grid, adapt_rect)
    grid_rect = gx * UI_SCALE, gy * UI_SCALE, gw * UI_SCALE, gh * UI_SCALE

    blur = _formation_child(scene, "blur_panel")
    details = _formation_child(blur, "attr_frame")
    details_rect = _formation_rect(details, _formation_rect(blur, reference))
    dimmer, dimmer_rect, dimmer_style = _formation_slice_center(
        details, details_rect, "white_dot", textures,
    )
    panels = []
    for name in ("main", "vanguard"):
        group = _formation_child(details, name)
        panel = _formation_child(group, "bg")
        panel_rect = _formation_rect(panel, _formation_rect(group, details_rect))
        panels.append(_formation_slice_center(panel, panel_rect, "fleet_bg", textures))

    width, height = PORTRAIT_SIZE
    xx, yy = pixel_centers(PORTRAIT_SIZE)
    bottom = np.zeros((height, width, 3), dtype=np.float32)
    # The live blur and fleet models are not part of the cached background.
    for index, x0 in enumerate(FORMATION_SLOT_X):
        slot = xx + x0, yy + CROP_Y
        stage = stage_sprite.sample(stage_rect, slot, stage_style)
        rendered = stage[..., :3] * (stage[..., 3:4] / 255)
        rendered = blend_opaque(rendered, grid_sprite.sample(grid_rect, slot, grid_style))
        rendered = blend_opaque(rendered, dimmer.sample(dimmer_rect, slot, dimmer_style))
        panel_sprite, panel_rect, panel_style = panels[index // 3]
        bottom += blend_opaque(rendered, panel_sprite.sample(panel_rect, slot, panel_style))
    bottom /= len(FORMATION_SLOT_X)
    return Image.fromarray(np.rint(bottom).clip(0, 255).astype(np.uint8), "RGB")



def compose_portrait_layers(
  painting: Image.Image,
  background: str | Path | Image.Image,
  portrait_background: str | Path | Image.Image | None = None,
  *,
  formation_backdrop: Image.Image | None = None,
  ui_scale: float = UI_SCALE,
) -> tuple[Image.Image, dict[str, Any]]:
  """Composite the fixed portrait crop over the selected rarity Sprite.

  ``painting`` MUST already be an RGBA 154x190 crop, not a complete painting.
  """
  if painting.size != PORTRAIT_SIZE:
    raise ValueError(f"Expected warped painting size {PORTRAIT_SIZE}, got {painting.size}")
  rarity, background_matrix = _background_warp(_load_image(background), ui_scale=ui_scale)
  if formation_backdrop is not None:
    if formation_backdrop.size != PORTRAIT_SIZE:
      raise ValueError(f"Expected FormationUI backdrop size {PORTRAIT_SIZE}")
    result = formation_backdrop.convert("RGBA")
    ui_meta = {"bottom_layer": "formationui_six_slot_mean"}
  else:
    if portrait_background is None:
      raise ValueError("Missing portrait background")
    sprite = _load_portrait_bg(portrait_background)
    portrait_rgba = _portrait_bg_center_rgba(sprite)
    result = Image.new("RGBA", PORTRAIT_SIZE, (0, 0, 0, 255))
    result.alpha_composite(Image.new("RGBA", PORTRAIT_SIZE, portrait_rgba))
    ui_meta = {"fleet_bg_center_rgba": list(portrait_rgba), "bottom_layer": [0, 0, 0]}
  result.alpha_composite(rarity)
  result.alpha_composite(painting.convert("RGBA"))
  return result.convert("RGB"), {
    **ui_meta,
    "background_matrix": background_matrix.tolist(),
    "output_size": list(PORTRAIT_SIZE),
  }



DEFAULT_PADDING = 2  # extra source pixels outside bilinear interpolation support


def _canvas_dimensions(root: Any) -> tuple[int, int]:
    """Exactly match the canvas dimensions created by Azurpaint.create()."""
    width, height = root.get_biggset_size().as_size()
    if width < 1 or height < 1:
        raise ValueError(f"Invalid Painting canvas size {(width, height)}")
    return width, height


def inverse_warp_roi(
    matrix: np.ndarray,
    canvas_size: tuple[int, int],
    output_size: tuple[int, int],
    *,
    padding: int = DEFAULT_PADDING,
) -> tuple[int, int, int, int]:
    """Compute the full-canvas pixel bounds needed by an affine output warp.

    ``padding`` is the number of extra source pixels added on every side of the
    inverse-warped ROI. It protects against bilinear sampling reaching slightly
    outside the mathematically exact support due to interpolation neighbors and
    integer rounding.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (2, 3) or not np.all(np.isfinite(m)):
        raise ValueError("Expected a finite 2x3 affine matrix")
    if abs(float(np.linalg.det(m[:, :2]))) < 1e-12:
        raise ValueError("Non-invertible Painting affine matrix")
    width, height = (int(canvas_size[0]), int(canvas_size[1]))
    out_w, out_h = (int(output_size[0]), int(output_size[1]))
    if min(width, height, out_w, out_h) < 1:
        raise ValueError("Canvas and output dimensions must be positive")
    if not isinstance(padding, int) or padding < 1:
        raise ValueError("padding must be a positive integer")

    inv = cv2.invertAffineTransform(m)
    dst_corners = np.array([
        [0., 0., 1.], [float(out_w - 1), 0., 1.],
        [0., float(out_h - 1), 1.],
        [float(out_w - 1), float(out_h - 1), 1.],
    ], dtype=np.float64)
    xy = dst_corners @ inv.T
    x0 = min(width, max(0, math.floor(float(np.min(xy[:, 0]))) - padding))
    y0 = min(height, max(0, math.floor(float(np.min(xy[:, 1]))) - padding))
    x1 = min(width, math.ceil(float(np.max(xy[:, 0]))) + padding + 1)
    y1 = min(height, math.ceil(float(np.max(xy[:, 1]))) + padding + 1)
    return (x0, y0, max(x0, x1), max(y0, y1))


def _compose_layers_in_roi(
    root: Any,
    bounds: tuple[int, int, int, int],
) -> tuple[Image.Image | None, dict[str, int]]:
    """Reproduce Azurpaint.create's Pillow alpha compositing in cropped space."""
    left, top, right, bottom = bounds
    if left >= right or top >= bottom:
        return None, {"total_layers": 0, "intersecting_layers": 0, "composited_source_pixels": 0}

    canvas = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
    total = 0
    used = 0
    pixels = 0
    for layer in root.yield_layers(include_hx=False):
        img = layer.image
        if img is None:
            continue
        total += 1
        dx, dy = layer.global_offset.as_size()
        iw, ih = img.size
        ix0 = max(left, dx)
        iy0 = max(top, dy)
        ix1 = min(right, dx + iw)
        iy1 = min(bottom, dy + ih)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        used += 1
        pixels += (ix1 - ix0) * (iy1 - iy0)
        part = img.crop((ix0 - dx, iy0 - dy, ix1 - dx, iy1 - dy))
        canvas.alpha_composite(part, (ix0 - left, iy0 - top))
    return canvas, {
        "total_layers": total,
        "intersecting_layers": used,
        "composited_source_pixels": pixels,
    }


def render_painting_roi(
    root: Any,
    matrix: np.ndarray,
    output_size: tuple[int, int],
    *,
    padding: int = DEFAULT_PADDING,
) -> tuple[Image.Image, dict[str, Any]]:
    """Composite only the required untrimmed Painting ROI, then warp once."""
    full_size = _canvas_dimensions(root)
    bounds = inverse_warp_roi(matrix, full_size, output_size, padding=padding)
    left, top, right, bottom = bounds
    roi, layer_stats = _compose_layers_in_roi(root, bounds)
    if roi is None:
        image = Image.new("RGBA", output_size, (0, 0, 0, 0))
        roi_matrix = np.asarray(matrix, dtype=np.float64).copy()
    else:
        m = np.asarray(matrix, dtype=np.float64)
        roi_matrix = m.copy()
        roi_matrix[:, 2] = m[:, 2] + m[:, :2] @ np.array([left, top], dtype=np.float64)
        sampled = cv2.warpAffine(
            np.asarray(roi, dtype=np.uint8), roi_matrix, output_size,
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        image = Image.fromarray(sampled, mode="RGBA")

    roi_pixels = max(0, right - left) * max(0, bottom - top)
    full_pixels = full_size[0] * full_size[1]
    info: dict[str, Any] = {
        "strategy": "roi_before_single_warp",
        "canvas_size": list(full_size),
        "roi_box_full_canvas": [left, top, right, bottom],
        "roi_size": [max(0, right - left), max(0, bottom - top)],
        "roi_pixel_fraction": roi_pixels / full_pixels,
        "roi_affine_matrix": roi_matrix.tolist(),
        "source_padding": padding,
        **layer_stats,
    }
    return image, info


def render_portrait_roi(
    az: "Azurpaint",
    *,
    background: str | Path | Image.Image,
    portrait_background: str | Path | Image.Image | None = None,
    formation_backdrop: Image.Image | None = None,
    ui_scale: float = 2.0 / 3.0,
    padding: int = DEFAULT_PADDING,
) -> tuple[Image.Image, dict[str, Any]]:
    """Create a final RGB portrait without allocating the full canvas."""
    root = az.gameobject
    marker = _node_biandui(root)
    matrix, geometry = portrait_painting_matrix(marker, ui_scale=ui_scale)
    painting, roi_meta = render_painting_roi(root, matrix, PORTRAIT_SIZE, padding=padding)
    if painting.getchannel("A").getbbox() is None:
        raise RuntimeError(
            "ROI portrait Painting crop is completely transparent. "
            f"canvas={roi_meta['canvas_size']}, "
            f"roi={roi_meta['roi_box_full_canvas']}, "
            f"matrix={matrix.tolist()}"
        )
    if portrait_background is None and formation_backdrop is None:
        from .asset_plan import UI_BUNDLES

        portrait_background = Path(az.path) / UI_BUNDLES["portrait"]
    final, ui_meta = compose_portrait_layers(
        painting, background, portrait_background, ui_scale=ui_scale,
        formation_backdrop=formation_backdrop,
    )
    return final, {
        "prefab": Path(az.prefab).as_posix(),
        "painting_canvas_size": roi_meta["canvas_size"],
        "painting_geometry": geometry,
        "ui": ui_meta,
        "roi": roi_meta,
    }
