"""SquareIcon references from the game's fleet-select UI geometry.

The icon and rarity background are independently placed according to the
LevelFleetSelectView / WorldFleetSelect ``shiptpl/icon_bg`` RectTransforms.
Only the 59x59 output ROI registration is calibrated here.

Status-dependent masking (mood / HP bar) is intentionally *not* applied in
azurpaint anymore. Downstream hash components should decide how to crop or
mask those UI overlays.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .icon_ui import _over, _refid, _rgba_image
from .native_ui import SimpleImage, SpriteBundle, blend_opaque, load_simple_images, pixel_centers


OUTPUT_SIZE = (59, 59)
UI_SCALE = 2.0 / 3.0
ICON_ROI_ORIGIN = (-11.10, -21.40)


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    def as_dict(self) -> dict[str, float]:
        return dict(x=self.x, y=self.y, width=self.width, height=self.height)


@dataclass(frozen=True)
class SquareIconGeometry:
    """All rectangles use top-left coordinates in local ``icon_bg`` UI units."""

    background: Rect
    portrait: Rect
    mood: Rect
    local_scale: float

    def as_dict(self) -> dict[str, Any]:
        return dict(
            background=self.background.as_dict(),
            portrait=self.portrait.as_dict(),
            mood=self.mood.as_dict(),
            local_scale=self.local_scale,
        )


def _vector(data: dict[str, Any], name: str) -> tuple[float, float]:
    value = data[name]
    return float(value["x"]), float(value["y"])


def _plain_rotation(data: dict[str, Any], name: str) -> None:
    q = data.get("m_LocalRotation", {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0})
    if not np.allclose((q["x"], q["y"], q["z"], abs(q["w"])), (0.0, 0.0, 0.0, 1.0), atol=1e-5):
        raise ValueError(f"Unsupported rotation in {name}: {q}")


def _child_rect(parent: Rect, data: dict[str, Any], name: str) -> Rect:
    """Resolve Unity stretch anchors and local scale, relative to parent top-left."""
    _plain_rotation(data, name)
    aminx, aminy = _vector(data, "m_AnchorMin")
    amaxx, amaxy = _vector(data, "m_AnchorMax")
    px, py = _vector(data, "m_Pivot")
    dx, dy = _vector(data, "m_SizeDelta")
    ax, ay = _vector(data, "m_AnchoredPosition")
    scale = data.get("m_LocalScale", {"x": 1.0, "y": 1.0})
    sx, sy = float(scale["x"]), float(scale["y"])
    width = (amaxx - aminx) * parent.width + dx
    height = (amaxy - aminy) * parent.height + dy
    if min(width, height, sx, sy) <= 0:
        raise ValueError(f"Invalid RectTransform in {name}")

    anchor_x = aminx + (amaxx - aminx) * px
    anchor_y = aminy + (amaxy - aminy) * py
    left = anchor_x * parent.width + ax - px * width
    bottom = anchor_y * parent.height + ay - py * height
    left += px * width * (1 - sx)
    bottom += py * height * (1 - sy)
    return Rect(
        parent.x + left,
        parent.y + parent.height - bottom - height * sy,
        width * sx,
        height * sy,
    )


def geometry_from_typetrees(objects: dict[int | str, dict[str, Any]]) -> SquareIconGeometry:
    """Find the unique ``shiptpl/icon_bg`` subtree in a fleet-select Prefab."""
    entries = {int(k): v for k, v in objects.items()}
    names = {
        pid: str(obj["data"].get("m_Name", obj["data"].get("#427")))
        for pid, obj in entries.items() if int(obj["cid"]) == 1
    }
    rects: dict[int, tuple[str, dict[str, Any]]] = {}
    for pid, obj in entries.items():
        if int(obj["cid"]) != 224:
            continue
        data = obj["data"]
        go_id = _refid(data.get("m_GameObject", data.get("#374", {"m_PathID": 0})))
        if go_id in names:
            rects[pid] = (names[go_id], data)

    def parent_name(data: dict[str, Any]) -> str | None:
        parent_id = _refid(data.get("m_Father", {"m_PathID": 0}))
        return rects[parent_id][0] if parent_id in rects else None

    def children_of(pid: int) -> dict[str, tuple[int, dict[str, Any]]]:
        children: dict[str, tuple[int, dict[str, Any]]] = {}
        for ref in rects[pid][1].get("m_Children", []):
            child_id = _refid(ref)
            if child_id in rects:
                label, data = rects[child_id]
                children[label] = (child_id, data)
        return children

    candidates = [
        (pid, data)
        for pid, (name, data) in rects.items()
        if name == "icon_bg" and parent_name(data) == "shiptpl" and {"icon", "energy"}.issubset(children_of(pid))
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one fleet-select shiptpl/icon_bg, found {len(candidates)}")
    pid, background_data = candidates[0]
    _plain_rotation(background_data, "shiptpl/icon_bg")
    amin = _vector(background_data, "m_AnchorMin")
    amax = _vector(background_data, "m_AnchorMax")
    if not np.allclose(amin, amax, atol=1e-6):
        raise ValueError("shiptpl/icon_bg expected fixed-size non-stretch anchors")
    w, h = _vector(background_data, "m_SizeDelta")
    local_x, local_y = _vector(background_data, "m_LocalScale")
    if min(w, h, local_x, local_y) <= 0 or not np.isclose(local_x, local_y, atol=1e-6):
        raise ValueError("Unsupported shiptpl/icon_bg size or nonuniform scale")
    background = Rect(0.0, 0.0, w, h)
    children = children_of(pid)
    portrait = _child_rect(background, children["icon"][1], "icon_bg/icon")
    mood = _child_rect(background, children["energy"][1], "icon_bg/energy")
    return SquareIconGeometry(background, portrait, mood, float(local_x))


def load_square_geometry(bundle: str | Path) -> SquareIconGeometry:
    """Read LevelFleetSelectView or WorldFleetSelect raw Unity AssetBundle."""
    import UnityPy

    env = UnityPy.load(str(bundle))
    objects = {}
    for obj in env.objects:
        if obj.type.name not in ("GameObject", "RectTransform"):
            continue
        cid = 1 if obj.type.name == "GameObject" else 224
        objects[int(obj.path_id)] = {"cid": cid, "data": obj.read_typetree()}
    return geometry_from_typetrees(objects)


def load_square_sprite(bundle: str | Path, *, expected_name: str | None = None) -> Image.Image:
    """Extract the SquareIcon Sprite from its original Unity bundle."""
    import UnityPy

    env = UnityPy.load(str(bundle))
    sprites = [obj for obj in env.objects if obj.type.name == "Sprite"]
    if expected_name is not None:
        sprites = [
            obj for obj in sprites
            if str(obj.read_typetree().get("m_Name", obj.read_typetree().get("#427", ""))).lower() == expected_name.lower()
        ]
    if len(sprites) != 1:
        raise ValueError(
            f"Expected one SquareIcon Sprite"
            f"{f' named {expected_name!r}' if expected_name else ''}"
            f" in {bundle}, found {len(sprites)}"
        )
    return sprites[0].parse_as_object().image.convert("RGBA")


def rect_warp_matrix(
    source_size: tuple[int, int],
    rect: Rect,
    geometry: SquareIconGeometry,
    *,
    ui_scale: float = UI_SCALE,
    icon_roi_origin: tuple[float, float] = ICON_ROI_ORIGIN,
) -> np.ndarray:
    """Place a sprite in the shared 59x59 ROI via the Prefab's UI rectangles."""
    if source_size[0] <= 0 or source_size[1] <= 0 or ui_scale <= 0:
        raise ValueError("Invalid source size or UI scale")
    factor = geometry.local_scale * ui_scale
    sx = rect.width * factor / source_size[0]
    sy = rect.height * factor / source_size[1]
    x = icon_roi_origin[0] + (rect.x - geometry.portrait.x) * factor
    y = icon_roi_origin[1] + (rect.y - geometry.portrait.y) * factor
    return np.array([[sx, 0.0, x + (sx - 1.0) / 2.0], [0.0, sy, y + (sy - 1.0) / 2.0]], dtype=np.float32)


def _warp(image: Image.Image, matrix: np.ndarray) -> np.ndarray:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    return cv2.warpAffine(
        bgra,
        matrix,
        OUTPUT_SIZE,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )



def render_squareicon(
    icon: Image.Image | str | Path,
    background: Image.Image | str | Path,
    geometry: SquareIconGeometry,
    *,
    ui_scale: float = UI_SCALE,
    icon_roi_origin: tuple[float, float] = ICON_ROI_ORIGIN,
) -> tuple[Image.Image, dict[str, Any]]:
    """Composite SquareIcon and rarity background on the 59x59 output grid."""
    portrait = _rgba_image(icon)
    rarity = _rgba_image(background)
    m_icon = rect_warp_matrix(portrait.size, geometry.portrait, geometry, ui_scale=ui_scale, icon_roi_origin=icon_roi_origin)
    m_bg = rect_warp_matrix(rarity.size, geometry.background, geometry, ui_scale=ui_scale, icon_roi_origin=icon_roi_origin)
    raw = _over(_warp(rarity, m_bg), _warp(portrait, m_icon))
    output = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), mode="RGB")
    return output, {
        "output_size": list(OUTPUT_SIZE),
        "ui_scale": float(ui_scale),
        "icon_roi_origin": list(icon_roi_origin),
        "prefab_geometry": geometry.as_dict(),
        "icon_source_size": list(portrait.size),
        "background_source_size": list(rarity.size),
        "icon_matrix": m_icon.tolist(),
        "background_matrix": m_bg.tolist(),
    }


class SquareIconRenderer:
    """Reusable UI geometry + background cache for automated batch rendering."""

    def __init__(
        self,
        ui_bundle: str | Path,
        *,
        verify_ui_bundle: str | Path | None = None,
        ui_scale: float = UI_SCALE,
        icon_roi_origin: tuple[float, float] = ICON_ROI_ORIGIN,
    ):
        self.ui_bundle = Path(ui_bundle)
        self.geometry = load_square_geometry(ui_bundle)
        if verify_ui_bundle is not None:
            other = load_square_geometry(verify_ui_bundle)
            if not _same_geometry(self.geometry, other):
                raise ValueError("Fleet-select UI geometries differ; use separate renderers")
        self.ui_scale = ui_scale
        self.icon_roi_origin = icon_roi_origin
        self._background_cache: dict[Path, Image.Image] = {}
        self._native_styles: tuple[SimpleImage, ...] | None = None
        self._native_backgrounds: dict[Path, SpriteBundle] = {}

    def render(
        self,
        sprite_bundle: str | Path,
        background: Image.Image | str | Path,
        *,
        expected_name: str | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        icon = load_square_sprite(sprite_bundle, expected_name=expected_name)
        if isinstance(background, Image.Image):
            background_image = background
        else:
            path = Path(background)
            if path not in self._background_cache:
                self._background_cache[path] = _rgba_image(path)
            background_image = self._background_cache[path]
        output, metadata = render_squareicon(
            icon,
            background_image,
            self.geometry,
            ui_scale=self.ui_scale,
            icon_roi_origin=self.icon_roi_origin,
        )
        metadata.update(sprite_bundle=str(sprite_bundle), ui_bundle=str(self.ui_bundle))
        return output, metadata

    def render_native(
        self,
        sprite_bundle: str | Path,
        background_bundle: str | Path,
        *,
        expected_name: str | None = None,
        background_name: str | None = None,
        backdrop_bundle: str | Path | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Render WeaponFrames, the icon's UI Shadow, and the aspect-correct icon."""
        if backdrop_bundle is not None:
            raise ValueError("Native SquareIcon rendering does not take a dockyard backdrop bundle")
        if self._native_styles is None:
            self._native_styles = load_simple_images(
                self.ui_bundle, ("shiptpl", "icon_bg"), ("shiptpl", "icon_bg", "icon")
            )
        background_style, icon_style = self._native_styles
        background_path = Path(background_bundle)
        if background_path not in self._native_backgrounds:
            self._native_backgrounds[background_path] = SpriteBundle(background_path)
        rarity = self._native_backgrounds[background_path].get(background_name)
        icon = SpriteBundle(sprite_bundle).get(expected_name)

        grid = pixel_centers(OUTPUT_SIZE)
        scale = self.ui_scale * self.geometry.local_scale
        x, y = self.icon_roi_origin
        background = self.geometry.background
        portrait = self.geometry.portrait
        bg_rect = (
            x + (background.x - portrait.x) * scale, y + (background.y - portrait.y) * scale,
            background.width * scale, background.height * scale,
        )
        width, height = portrait.width * scale, portrait.height * scale
        rgb = blend_opaque(np.zeros(3, dtype=np.float32), rarity.sample(bg_rect, grid, background_style))
        shadow = icon_style.shadow
        if shadow is not None:
            dx, dy = shadow.offset
            shadow_alpha = shadow.color[3] * (icon_style.color[3] if shadow.use_graphic_alpha else 1)
            shadow_color = (*shadow.color[:3], shadow_alpha)
            shadow_style = replace(icon_style, color=shadow_color)
            shadow_rect = (x + dx * scale, y + dy * scale, width, height)
            rgb = blend_opaque(rgb, icon.sample(shadow_rect, grid, shadow_style))
        rgb = blend_opaque(rgb, icon.sample((x, y, width, height), grid, icon_style))
        return Image.fromarray(rgb.astype(np.uint8), "RGB"), {
            "output_size": list(OUTPUT_SIZE),
            "ui_scale": self.ui_scale,
            "icon_roi_origin": list(self.icon_roi_origin),
            "prefab_geometry": self.geometry.as_dict(),
            "sprite_bundle": str(sprite_bundle),
            "ui_bundle": str(self.ui_bundle),
            "background_bundle": str(background_path),
            "background_name": rarity.name,
        }


def _same_geometry(a: SquareIconGeometry, b: SquareIconGeometry) -> bool:
    av = [a.local_scale]
    bv = [b.local_scale]
    for rect_a, rect_b in ((a.background, b.background), (a.portrait, b.portrait), (a.mood, b.mood)):
        av.extend((rect_a.x, rect_a.y, rect_a.width, rect_a.height))
        bv.extend((rect_b.x, rect_b.y, rect_b.width, rect_b.height))
    return bool(np.allclose(av, bv, atol=1e-5))
