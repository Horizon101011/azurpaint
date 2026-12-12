"""Dockyard ShipyardIcon renderer based on ShipCardTpl RectTransforms.

Input: raw shipyardicon/<skin> Sprite bundle, star_level_card_<rarity> PNG,
and the original shipcardtpl Unity AssetBundle.

Only the scanner's icon-to-80x80-ROI registration remains calibrated. Both
Sprite images derive their relative rectangles from the same Unity Prefab.
No dependency on the old ShipHash.py, or on azurpaint Painting rendering.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .icon_ui import _over, _refid, _rgba_image
from .native_ui import RGB, SimpleImage, SpriteBundle, blend_opaque, load_simple_images, pixel_centers


OUTPUT_SIZE = (80, 80)
UI_SCALE = 2.0 / 3.0
# Upper-left corner of ShipCardTpl/content/ship_icon in HashScanner's
# (30,30)-(110,110) card ROI. From the existing validated scanner alignment.
ICON_ROI_ORIGIN = (-33.0, -25.0)


@dataclass(frozen=True)
class Rect:
    """Rect in Unity UI units, origin at parent card top-left, y downward."""

    x: float
    y: float
    width: float
    height: float

    def as_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


@dataclass(frozen=True)
class ShipCardGeometry:
    card: Rect
    icon: Rect
    background: Rect

    def as_dict(self) -> dict[str, dict[str, float]]:
        return {
            "card": self.card.as_dict(),
            "icon": self.icon.as_dict(),
            "background": self.background.as_dict(),
        }


def _field(obj: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in obj:
            return obj[name]
    raise ValueError(f"Missing Unity field {'/'.join(names)}")


def _xy(value: dict[str, Any]) -> tuple[float, float]:
    return float(value["x"]), float(value["y"])


def _tree_node_rect(data: dict[str, Any], parent: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Unity RectTransform stretch anchors; coordinates bottom-left, y up."""
    px, py, pw, ph = parent
    aminx, aminy = _xy(data["m_AnchorMin"])
    amaxx, amaxy = _xy(data["m_AnchorMax"])
    pivotx, pivoty = _xy(data["m_Pivot"])
    dx, dy = _xy(data["m_SizeDelta"])
    ax, ay = _xy(data["m_AnchoredPosition"])
    w = (amaxx - aminx) * pw + dx
    h = (amaxy - aminy) * ph + dy
    if w <= 0 or h <= 0:
        raise ValueError(f"Non-positive RectTransform size: {(w, h)}")
    # Unity anchor reference point interpolates between min/max by pivot.
    anchor_x = aminx + (amaxx - aminx) * pivotx
    anchor_y = aminy + (amaxy - aminy) * pivoty
    left = px + anchor_x * pw + ax - pivotx * w
    bottom = py + anchor_y * ph + ay - pivoty * h
    return left, bottom, w, h


def _assert_plain_recttransform(data: dict[str, Any], name: str) -> None:
    scale = data.get("m_LocalScale", {"x": 1.0, "y": 1.0})
    rotation = data.get("m_LocalRotation", {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0})
    if not np.allclose([scale["x"], scale["y"]], [1.0, 1.0], atol=1e-6):
        raise ValueError(f"Unsupported RectTransform local scaling in {name}: {scale}")
    if not np.allclose([rotation["x"], rotation["y"], rotation["z"], abs(rotation["w"])],
                       [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"Unsupported RectTransform rotation in {name}: {rotation}")


def geometry_from_typetrees(objects: dict[int | str, dict[str, Any]]) -> ShipCardGeometry:
    """Decode the paths used by ShipCardTpl from UnityPy type trees.

    `objects` maps PathID to {cid: UnityClassID, data: read_typetree()}.
    GameObject and RectTransform are built-in Unity types; a few extracted
    bundles expose hashed field names (#427 = m_Name, #374 = m_GameObject).
    """
    entries = {int(k): v for k, v in objects.items()}
    names = {
        pid: _field(obj["data"], "m_Name", "#427")
        for pid, obj in entries.items() if int(obj["cid"]) == 1
    }
    rects = {}
    for pid, obj in entries.items():
        if int(obj["cid"]) != 224:
            continue
        data = obj["data"]
        go_id = _refid(_field(data, "m_GameObject", "#374"))
        name = names.get(go_id)
        if name is not None:
            rects[pid] = (str(name), data)

    root_candidates = [
        pid for pid, (name, rect) in rects.items()
        if name == "ShipCardTpl" and _refid(rect.get("m_Father", {"m_PathID": 0})) == 0
    ]
    if len(root_candidates) != 1:
        raise ValueError(f"Expected one root ShipCardTpl, found {len(root_candidates)}")
    root_id = root_candidates[0]
    root = rects[root_id][1]
    rw, rh = _xy(root["m_SizeDelta"])
    if rw <= 0 or rh <= 0:
        raise ValueError(f"Invalid ShipCardTpl root dimensions: {(rw, rh)}")
    _assert_plain_recttransform(root, "ShipCardTpl")

    def descend(root_pid: int, path: tuple[str, ...]) -> Rect:
        # Traverse parent-child transform references to avoid similarly named UI nodes.
        parent_bounds = (0.0, 0.0, rw, rh)
        pid = root_pid
        for target in path:
            parent_data = rects[pid][1]
            candidates = [
                child for ref in parent_data.get("m_Children", [])
                if (child := _refid(ref)) in rects and rects[child][0] == target
            ]
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one {target!r} under {rects[pid][0]}, found {len(candidates)}")
            pid = candidates[0]
            data = rects[pid][1]
            _assert_plain_recttransform(data, "/".join(path))
            parent_bounds = _tree_node_rect(data, parent_bounds)
        x, bottom, w, h = parent_bounds
        return Rect(x, rh - bottom - h, w, h)

    icon = descend(root_id, ("content", "ship_icon"))
    bg = descend(root_id, ("content", "bg"))
    return ShipCardGeometry(Rect(0.0, 0.0, rw, rh), icon, bg)


def load_shipcard_geometry(bundle: str | Path) -> ShipCardGeometry:
    """Read the actual ShipCardTpl UI Bundle via UnityPy (no AssetRipper)."""
    import UnityPy

    env = UnityPy.load(str(bundle))
    items: dict[int, dict[str, Any]] = {}
    for obj in env.objects:
        if obj.type.name not in ("GameObject", "RectTransform"):
            continue
        cid = 1 if obj.type.name == "GameObject" else 224
        items[int(obj.path_id)] = {"cid": cid, "data": obj.read_typetree()}
    return geometry_from_typetrees(items)


def load_shipyard_sprite(bundle: str | Path, *, expected_name: str | None = None) -> Image.Image:
    """Extract a complete shipyardicon Sprite from its original Unity bundle."""
    import UnityPy

    env = UnityPy.load(str(bundle))
    sprites = [obj for obj in env.objects if obj.type.name == "Sprite"]
    if expected_name is not None:
        sprites = [
            obj for obj in sprites
            if str(obj.read_typetree().get("m_Name", obj.read_typetree().get("#427", ""))).lower() == expected_name.lower()
        ]
    if len(sprites) > 1:
        # Normal and FanHX sprites can share a name. The bundle's container
        # records which asset path owns each Sprite.
        hx_sprites = {
            id(pointer.deref())
            for path, pointer in env.container.items()
            if path.replace("\\", "/").lower().startswith("assets/rescategories/fanhx/")
            and pointer.type.name == "Sprite"
        }
        sprites = [obj for obj in sprites if id(obj) not in hx_sprites]
    if len(sprites) != 1:
        raise ValueError(
            f"Expected one shipyardicon Sprite"
            f"{f' named {expected_name!r}' if expected_name else ''} in {bundle}, "
            f"found {len(sprites)}"
        )
    return sprites[0].parse_as_object().image.convert("RGBA")


def rect_warp_matrix(
    source_size: tuple[int, int],
    rect: Rect,
    geometry: ShipCardGeometry,
    *, ui_scale: float = UI_SCALE,
    icon_roi_origin: tuple[float, float] = ICON_ROI_ORIGIN,
) -> np.ndarray:
    """Map Sprite source pixels into HashScanner's 80x80 ROI.

    All UI relative dimensions come from the Prefab. The single calibrated
    offset locates the *icon* top-left; every other Rect uses that origin.
    Half-pixel translation matches the historical OpenCV resize convention.
    """
    if ui_scale <= 0 or source_size[0] <= 0 or source_size[1] <= 0:
        raise ValueError("Invalid scale or source image size")
    width = rect.width * ui_scale
    height = rect.height * ui_scale
    x = icon_roi_origin[0] + (rect.x - geometry.icon.x) * ui_scale
    y = icon_roi_origin[1] + (rect.y - geometry.icon.y) * ui_scale
    sx = width / source_size[0]
    sy = height / source_size[1]
    return np.array([
        [sx, 0.0, x + (sx - 1.0) / 2.0],
        [0.0, sy, y + (sy - 1.0) / 2.0],
    ], dtype=np.float32)


def _warp(source: Image.Image, matrix: np.ndarray) -> np.ndarray:
    rgba = np.asarray(source.convert("RGBA"), dtype=np.uint8)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    return cv2.warpAffine(
        bgra, matrix, OUTPUT_SIZE, flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )


def render_shipyard_icon(
    icon: Image.Image | str | Path,
    rarity_background: Image.Image | str | Path,
    geometry: ShipCardGeometry,
    *,
    ui_scale: float = UI_SCALE,
    icon_roi_origin: tuple[float, float] = ICON_ROI_ORIGIN,
) -> tuple[Image.Image, dict[str, Any]]:
    """Render the reference ROI (no levels, frames, buttons or extra UI)."""
    portrait = _rgba_image(icon)
    rarity = _rgba_image(rarity_background)
    m_icon = rect_warp_matrix(portrait.size, geometry.icon, geometry,
                              ui_scale=ui_scale, icon_roi_origin=icon_roi_origin)
    m_bg = rect_warp_matrix(rarity.size, geometry.background, geometry,
                            ui_scale=ui_scale, icon_roi_origin=icon_roi_origin)
    warped_icon = _warp(portrait, m_icon)
    warped_bg = _warp(rarity, m_bg)
    result = _over(warped_bg, warped_icon)
    image = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), "RGB")
    return image, {
        "output_size": list(OUTPUT_SIZE),
        "ui_scale": ui_scale,
        "icon_roi_origin": list(icon_roi_origin),
        "prefab_geometry": geometry.as_dict(),
        "icon_source_size": list(portrait.size),
        "background_source_size": list(rarity.size),
        "icon_matrix": m_icon.tolist(),
        "background_matrix": m_bg.tolist(),
    }


class ShipyardIconRenderer:
    """Reusable renderer for a batch; load the common UI Prefab only once."""

    def __init__(self, card_bundle: str | Path, *,
                 ui_scale: float = UI_SCALE,
                 icon_roi_origin: tuple[float, float] = ICON_ROI_ORIGIN):
        self.card_bundle = Path(card_bundle)
        self.geometry = load_shipcard_geometry(card_bundle)
        self.ui_scale = ui_scale
        self.icon_roi_origin = icon_roi_origin
        self._native_styles: tuple[SimpleImage, ...] | None = None
        self._native_backgrounds: dict[Path, SpriteBundle] = {}
        self._backdrop_colors: dict[Path, RGB] = {}

    def render(self, sprite_bundle: str | Path,
               rarity_background: Image.Image | str | Path,
               *, expected_name: str | None = None
               ) -> tuple[Image.Image, dict[str, Any]]:
        icon = load_shipyard_sprite(sprite_bundle, expected_name=expected_name)
        image, meta = render_shipyard_icon(
            icon, rarity_background, self.geometry,
            ui_scale=self.ui_scale, icon_roi_origin=self.icon_roi_origin,
        )
        meta["sprite_bundle"] = str(sprite_bundle)
        meta["card_bundle"] = str(self.card_bundle)
        return image, meta

    def render_native(
        self,
        sprite_bundle: str | Path,
        background_bundle: str | Path,
        *,
        expected_name: str | None = None,
        background_name: str | None = None,
        backdrop_bundle: str | Path | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Composite the original Sprites over the dockyard backdrop's mean RGB."""
        if backdrop_bundle is None:
            raise ValueError("Native ShipyardIcon rendering requires the dockyard backdrop bundle")
        if self._native_styles is None:
            self._native_styles = load_simple_images(
                self.card_bundle, ("ShipCardTpl", "content", "bg"),
                ("ShipCardTpl", "content", "ship_icon"),
            )
        backdrop_path = Path(backdrop_bundle)
        if backdrop_path not in self._backdrop_colors:
            self._backdrop_colors[backdrop_path] = SpriteBundle(backdrop_path).get("dockyard_bg").opaque_mean()
        background_path = Path(background_bundle)
        if background_path not in self._native_backgrounds:
            self._native_backgrounds[background_path] = SpriteBundle(background_path)

        color = self._backdrop_colors[backdrop_path]
        rarity = self._native_backgrounds[background_path].get(background_name)
        icon = SpriteBundle(sprite_bundle).get(expected_name)
        grid = pixel_centers(OUTPUT_SIZE)
        rgb = np.rint(np.asarray(color, dtype=np.float32))
        for sprite, rect, style in zip(
            (rarity, icon), (self.geometry.background, self.geometry.icon), self._native_styles
        ):
            scale = self.ui_scale
            dest = (
                self.icon_roi_origin[0] + (rect.x - self.geometry.icon.x) * scale,
                self.icon_roi_origin[1] + (rect.y - self.geometry.icon.y) * scale,
                rect.width * scale, rect.height * scale,
            )
            rgb = blend_opaque(rgb, sprite.sample(dest, grid, style))
        return Image.fromarray(rgb.astype(np.uint8), "RGB"), {
            "output_size": list(OUTPUT_SIZE),
            "ui_scale": self.ui_scale,
            "icon_roi_origin": list(self.icon_roi_origin),
            "prefab_geometry": self.geometry.as_dict(),
            "sprite_bundle": str(sprite_bundle),
            "card_bundle": str(self.card_bundle),
            "background_bundle": str(background_path),
            "background_name": rarity.name,
            "backdrop_bundle": str(backdrop_path),
            "backdrop_mean_rgb": list(color),
        }


def render_shipyard_bundle(
    sprite_bundle: str | Path,
    card_bundle: str | Path,
    rarity_background: Image.Image | str | Path,
    *,
    expected_name: str | None = None,
    ui_scale: float = UI_SCALE,
    icon_roi_origin: tuple[float, float] = ICON_ROI_ORIGIN,
) -> tuple[Image.Image, dict[str, Any]]:
    """One-shot raw-bundle-to-reference entrypoint, no intermediate PNG."""
    return ShipyardIconRenderer(
        card_bundle, ui_scale=ui_scale, icon_roi_origin=icon_roi_origin
    ).render(sprite_bundle, rarity_background, expected_name=expected_name)
