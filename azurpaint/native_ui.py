"""Sample Unity Simple Images with their original Sprite geometry and UVs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


Rect = tuple[float, float, float, float]
RGBA = tuple[float, float, float, float]
RGB = tuple[float, float, float]


@dataclass(frozen=True)
class Shadow:
    offset: tuple[float, float]
    color: RGBA
    use_graphic_alpha: bool


@dataclass(frozen=True)
class SimpleImage:
    preserve_aspect: bool
    pivot: tuple[float, float]
    color: RGBA
    shadow: Shadow | None = None


def _components(game_object: Any) -> list[Any]:
    return [entry.component.deref() for entry in game_object.m_Component]


def _rect_transform(game_object: Any) -> Any:
    return next(
        reader.parse_as_object()
        for reader in _components(game_object) if reader.type.name == "RectTransform"
    )


def _color(fields: dict[str, float]) -> RGBA:
    return fields["r"], fields["g"], fields["b"], fields["a"]


def _simple_image(game_object: Any) -> SimpleImage:
    components = [
        reader.read_typetree()
        for reader in _components(game_object) if reader.type.name == "MonoBehaviour"
    ]
    images = [data for data in components if "m_Sprite" in data and "m_PreserveAspect" in data]
    if len(images) != 1:
        raise ValueError(f"Expected one Image at {game_object.m_Name}")
    image = images[0]
    if (not image["m_Enabled"] or image["m_Type"] != 0 or image.get("m_UseSpriteMesh")
            or image["m_Material"]["m_PathID"]):
        raise ValueError(f"Expected an enabled Simple UI/Default Image at {game_object.m_Name}")
    shadow = None
    for data in components:
        if data["m_Enabled"] and "m_EffectDistance" in data and "m_EffectColor" in data:
            offset = data["m_EffectDistance"]
            shadow = Shadow((offset["x"], -offset["y"]), _color(data["m_EffectColor"]),
                            bool(data["m_UseGraphicAlpha"]))
            break
    pivot = _rect_transform(game_object).m_Pivot
    return SimpleImage(bool(image["m_PreserveAspect"]), (pivot.x, pivot.y),
                       _color(image["m_Color"]), shadow)


def load_simple_images(
    bundle: str | Path, *paths: tuple[str, ...],
) -> tuple[SimpleImage, ...]:
    """Read Image components at explicit RectTransform paths in a prefab."""
    import UnityPy

    env = UnityPy.load(str(bundle))
    objects = [obj for obj in env.objects if obj.type.name == "GameObject"]
    styles = []
    for path in paths:
        matches = []
        for obj in objects:
            if obj.peek_name() != path[-1]:
                continue
            leaf = node = obj.parse_as_object()
            for parent_name in reversed(path[:-1]):
                parent = _rect_transform(node).m_Father
                if not parent:
                    break
                node = parent.deref_parse_as_object().m_GameObject.deref_parse_as_object()
                if node.m_Name != parent_name:
                    break
            else:
                matches.append(leaf)
        if len(matches) != 1:
            raise ValueError(f"Expected one {'/'.join(path)} in {bundle}, found {len(matches)}")
        styles.append(_simple_image(matches[0]))
    return tuple(styles)


class SpriteBundle:
    """Resolve named Sprites and share their decoded texture within one bundle."""

    def __init__(self, path: str | Path):
        import UnityPy

        self.path = path
        self._environment = UnityPy.load(str(path))
        self._sprites: dict[str | None, Sprite] = {}
        self._textures: dict[int, np.ndarray] = {}

    def get(self, name: str | None = None) -> Sprite:
        key = name.lower() if name is not None else None
        if key not in self._sprites:
            matches = [
                obj for obj in self._environment.objects if obj.type.name == "Sprite"
                and (key is None or (obj.peek_name() or "").lower() == key)
            ]
            if len(matches) > 1:
                # The default portrait can share a name with its censored Sprite.
                hx = {
                    id(pointer.deref()) for path, pointer in self._environment.container.items()
                    if pointer.type.name == "Sprite"
                    and path.replace("\\", "/").lower().startswith("assets/rescategories/fanhx/")
                }
                matches = [obj for obj in matches if id(obj) not in hx]
            if len(matches) != 1:
                raise ValueError(f"Expected one Sprite {name!r} in {self.path}, found {len(matches)}")
            self._sprites[key] = Sprite.from_asset(matches[0].parse_as_object(), self._textures)
        return self._sprites[key]


@dataclass(frozen=True)
class Sprite:
    name: str
    texture: np.ndarray
    logical_size: tuple[float, float]
    texture_rect: Rect  # Unity texture coordinates, bottom-left origin.
    trim: tuple[float, float]

    @classmethod
    def from_asset(cls, sprite: Any, textures: dict[int, np.ndarray]) -> Sprite:
        data = sprite.m_RD
        if sprite.m_SpriteAtlas:
            atlas = sprite.m_SpriteAtlas.deref_parse_as_object()
            data = next((d for key, d in atlas.m_RenderDataMap if key == sprite.m_RenderDataKey), None)
            if data is None:
                raise ValueError(f"Missing SpriteAtlas rectangle for {sprite.m_Name}")
        if (not data.texture or data.alphaTexture or data.downscaleMultiplier not in (None, 1)
                or (data.settingsRaw & 1 and not data.settingsRaw & 2)
                or (data.settingsRaw >> 2) & 15):
            raise ValueError(f"Unsupported Sprite texture layout for {sprite.m_Name}")
        reader = data.texture.deref()
        key = id(reader)
        if key not in textures:
            texture = reader.parse_as_object()
            if texture.m_TextureSettings.m_FilterMode != 1 or texture.m_MipCount != 1:
                raise ValueError(f"Expected a bilinear single-mip texture for {sprite.m_Name}")
            textures[key] = np.asarray(texture.image.convert("RGBA"))
        rect = data.textureRect
        return cls(sprite.m_Name, textures[key], (sprite.m_Rect.width, sprite.m_Rect.height),
                   (rect.x, rect.y, rect.width, rect.height),
                   (data.textureRectOffset.x, data.textureRectOffset.y))

    def sample(
        self, rect: Rect, grid: tuple[np.ndarray, np.ndarray], style: SimpleImage,
    ) -> np.ndarray:
        x, y, width, height = rect
        logical_width, logical_height = self.logical_size
        if style.preserve_aspect:
            scale = min(width / logical_width, height / logical_height)
            fit_width, fit_height = logical_width * scale, logical_height * scale
            x += (width - fit_width) * style.pivot[0]
            y += (height - fit_height) * (1 - style.pivot[1])
            width, height = fit_width, fit_height
        tx, ty, tw, th = self.texture_rect
        trim_left, trim_bottom = self.trim
        logical_width, logical_height = round(logical_width), round(logical_height)
        sx, sy = width / logical_width, height / logical_height
        left = x + round(trim_left) * sx
        top = y + (logical_height - round(trim_bottom) - round(th)) * sy
        xx, yy = grid
        u = (xx - left) / (round(tw) * sx)
        v = (yy - top) / (round(th) * sy)
        # UVs stay fractional even though Unity's sprite draw padding is in pixels.
        sample_x = tx + u * tw - 0.5
        sample_y = self.texture.shape[0] - ty - th + v * th - 0.5
        rgba = _bilinear(self.texture, sample_x, sample_y)
        rgba *= np.asarray(style.color, dtype=np.float32)
        rgba[..., 3] *= (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        return rgba

    def opaque_mean(self) -> RGB:
        x, y, width, height = map(round, self.texture_rect)
        top = self.texture.shape[0] - y - height
        pixels = self.texture[top:top + height, x:x + width]
        if not np.all(pixels[..., 3] == 255):
            raise ValueError(f"Expected an opaque backdrop Sprite: {self.name}")
        r, g, b = np.mean(pixels[..., :3], axis=(0, 1)).tolist()
        return r, g, b


def pixel_centers(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = size[1], size[0]
    yy, xx = np.mgrid[:height, :width].astype(np.float32) + 0.5
    return xx, yy


def _bilinear(texture: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, texture.shape[1] - 1)
    y = np.clip(y, 0, texture.shape[0] - 1)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, texture.shape[1] - 1), np.minimum(y0 + 1, texture.shape[0] - 1)
    dx = (x - x0).astype(np.float32)[..., None]
    dy = (y - y0).astype(np.float32)[..., None]
    upper = texture[y0, x0] * (1 - dx) + texture[y0, x1] * dx
    lower = texture[y1, x0] * (1 - dx) + texture[y1, x1] * dx
    return upper * (1 - dy) + lower * dy


def blend_opaque(surface: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Blend one UI Image onto an opaque 8-bit framebuffer."""
    alpha = layer[..., 3:4] / 255
    return np.rint(layer[..., :3] * alpha + surface * (1 - alpha)).clip(0, 255)
