"""ROI renderer regressions for the portrait pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from azurpaint import portrait
from azurpaint import portrait_roi
from azurpaint.classes.MeshImage import sprite_ui_image
from azurpaint.main import Azurpaint


@dataclass
class Point:
    x: float
    y: float

    def as_size(self):
        return (int(self.x), int(self.y))


@dataclass
class Layer:
    image: Image.Image | None
    global_offset: Point


class Root:
    def __init__(self, width, height, layers):
        self.size = (width, height)
        self.layers = layers

    def get_biggset_size(self):
        return SimpleNamespace(as_size=lambda: self.size)

    def yield_layers(self, *, include_hx=True):
        yield from self.layers


def full_warp(root, matrix, size):
    canvas = Image.new("RGBA", root.size, (0, 0, 0, 0))
    for layer in root.yield_layers():
        if layer.image:
            canvas.alpha_composite(layer.image, layer.global_offset.as_size())
    return portrait._warp_rgba(canvas, matrix, size)


def random_layer(rng, w, h, offset):
    rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    rgba[::7, :, 3] = 0
    rgba[2::7, :, 3] = 255
    return Layer(Image.fromarray(rgba, "RGBA"), Point(*offset))


def assert_warp_equivalent(actual, expected):
    """Accept rare 1-LSB differences caused by affine interpolation rounding."""
    a = np.asarray(actual)
    b = np.asarray(expected)
    assert a.shape == b.shape
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    changed = int(np.count_nonzero(diff))
    assert int(diff.max()) <= 1
    assert changed / diff.size <= 0.005


def test_warp_equivalence_rejects_large_or_systematic_errors():
    original = np.full((20, 20, 4), 100, dtype=np.uint8)
    one = original.copy()
    one[0, 0, 0] += 1
    assert_warp_equivalent(one, original)
    two = original.copy()
    two[0, 0, 0] += 2
    with pytest.raises(AssertionError):
        assert_warp_equivalent(two, original)
    widespread = original.copy()
    widespread[:, :, 0] += 1
    with pytest.raises(AssertionError):
        assert_warp_equivalent(widespread, original)


@pytest.mark.parametrize("case", [
    (0.3, 0.0, 0.0, 0.3, -58.3, -28.9),
    (0.61, 0.0, 0.0, 0.61, -224.234, -183.122),
    (0.97, 0.0, 0.0, 0.97, 3.51, 8.19),
    (0.31, 0.02, -0.015, 0.29, -92.3, -62.4),
])
def test_roi_matches_full_warp_with_partial_alpha(case):
    rng = np.random.default_rng(234)
    root = Root(520, 470, [
        random_layer(rng, 240, 220, (70.25, 65.71)),
        random_layer(rng, 250, 170, (185.4, 131.8)),
        random_layer(rng, 300, 310, (36.75, 107.2)),
        random_layer(rng, 40, 50, (470.0, 340.0)),
    ])
    a, b, c, d, tx, ty = case
    matrix = np.array([[a, b, tx], [c, d, ty]], dtype=np.float64)
    expected = full_warp(root, matrix, portrait.PORTRAIT_SIZE)
    result, meta = portrait_roi.render_painting_roi(root, matrix, portrait.PORTRAIT_SIZE)
    assert_warp_equivalent(result, expected)
    assert meta["canvas_size"] == [520, 470]
    assert 0 <= meta["roi_pixel_fraction"] <= 1


def test_roi_composite_matches_exact_full_crop_when_layers_are_clipped():
    rng = np.random.default_rng(999)
    layers = [
        random_layer(rng, 230, 200, (-17.4, 24.2)),
        random_layer(rng, 143, 176, (80.9, 17.6)),
        random_layer(rng, 200, 270, (90.1, 91.9)),
    ]
    root = Root(300, 400, layers)
    bbox = (65, 48, 150, 210)
    roi, stats = portrait_roi._compose_layers_in_roi(root, bbox)
    full = Image.new("RGBA", (300, 400), (0, 0, 0, 0))
    for layer in layers:
        full.alpha_composite(layer.image, layer.global_offset.as_size())
    assert roi is not None
    assert np.array_equal(np.asarray(roi), np.asarray(full.crop(bbox)))
    assert stats["total_layers"] == 3
    assert stats["intersecting_layers"] == 3


def test_reject_singular_affine():
    with pytest.raises(ValueError, match="Non-invertible"):
        portrait_roi.inverse_warp_roi(np.zeros((2, 3)), (100, 200), portrait.PORTRAIT_SIZE)


def test_empty_roi_is_transparent():
    root = Root(100, 100, [Layer(Image.new("RGBA", (20, 30), "red"), Point(10, 10))])
    matrix = np.array([[1.0, 0.0, -2000.0], [0.0, 1.0, -3000.0]], dtype=np.float64)
    image, meta = portrait_roi.render_painting_roi(root, matrix, portrait.PORTRAIT_SIZE)
    assert image.getbbox() is None
    assert meta["roi_size"] == [0, 0]


def test_roi_much_smaller_than_large_painting():
    root = Root(2900, 3028, [Layer(Image.new("RGBA", (800, 1100), (200, 100, 80, 255)), Point(900, 750))])
    matrix = np.array([[1 / 3, 0.0, -349], [0.0, 1 / 3, -301.73333333333]])
    image, meta = portrait_roi.render_painting_roi(root, matrix, portrait.PORTRAIT_SIZE)
    expected = full_warp(root, matrix, portrait.PORTRAIT_SIZE)
    assert_warp_equivalent(image, expected)
    assert meta["roi_pixel_fraction"] < 0.04
    assert image.getbbox() is not None


def test_ui_render_roi_matches_full_pipeline():
    class Scene(Root):
        def __init__(self):
            rng = np.random.default_rng(7)
            super().__init__(1000, 1200, [
                random_layer(rng, 480, 690, (290, 240)),
                random_layer(rng, 500, 510, (210, 510)),
            ])
            self.global_offset = Point(0, 0)
            self.RectTransform = SimpleNamespace(size_delta=Point(1000, 1200))
            marker = SimpleNamespace(
                RectTransform=SimpleNamespace(size_delta=Point(236, 464), anchor_pos=Point(0, 0)),
                scale=Point(1, 1),
                root=self,
            )
            frame = SimpleNamespace(name="frameContain", scale=Point(1, 1), find_child=lambda name: marker if name == "biandui" else None)
            marker.parent = frame
            self.find_child = lambda name: frame if name == "frameContain" else None

    root = Scene()
    canvas_calls = []

    class Az:
        gameobject = root
        path = Path("/not/needed")
        prefab = Path("painting/test")

        def create(self, *, trim, downscale, include_hx):
            canvas_calls.append((trim, downscale, include_hx))
            canvas = Image.new("RGBA", root.size, (0, 0, 0, 0))
            for layer in root.yield_layers():
                canvas.alpha_composite(layer.image, layer.global_offset.as_size())
            return canvas

    portrait_bg = Image.new("RGBA", (62, 77), (255, 255, 255, 26))
    rarity_bg = Image.new("RGBA", (180, 256), (78, 90, 122, 200))
    roi_icon, meta = portrait_roi.render_portrait_roi(Az(), background=rarity_bg, portrait_background=portrait_bg)
    assert canvas_calls == [], "ROI path must never call az.create()"
    full_icon, _ = portrait.render_portrait(Az(), background=rarity_bg, portrait_background=portrait_bg)
    assert canvas_calls == [(False, False, False)]
    assert_warp_equivalent(roi_icon, full_icon)
    assert meta["painting_canvas_size"] == [1000, 1200]
    assert meta["roi"]["roi_pixel_fraction"] < 0.5
    assert meta["roi"]["intersecting_layers"] > 0


def test_formation_backdrop_visible_through_uncovered_pixels():
    size = portrait_roi.PORTRAIT_SIZE
    painting = Image.new("RGBA", size)
    painting.putpixel((0, 0), (255, 0, 0, 255))
    rarity = Image.new("RGBA", (180, 256))
    formation = Image.new("RGB", size, (38, 43, 45))
    result, meta = portrait_roi.compose_portrait_layers(
        painting, rarity, None, formation_backdrop=formation,
    )
    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert result.getpixel((0, 1)) == (38, 43, 45)
    assert formation.getpixel((0, 0)) == (38, 43, 45)
    assert meta["bottom_layer"] == "formationui_six_slot_mean"


def test_portrait_configured_face_uses_exact_sprite():
    assets = Path(__file__).parent / "AssetBundles"
    for expression in (None, "1"):
        az = Azurpaint(assets, "painting/tashigan", default_expression=expression)
        az.load_dependencies()
        face = az.gameobject.find_child("face")
        assert face is not None
        if expression is None:
            assert not face.active and face.image is None
        else:
            assert face.active and face.image is not None
            assert face._sprite is not None and face._sprite.m_Name == expression

    az = Azurpaint(assets, "painting/tashigan", default_expression="not a Sprite")
    az.load_dependencies()
    with pytest.raises(ValueError, match="Missing configured face Sprite.*painting/tashigan"):
        az.create()


def test_face_sprite_retains_logical_rect_and_bottom_left_offset():
    sprite = SimpleNamespace(
        image=Image.new("RGBA", (2, 3), "red"),
        m_Rect=SimpleNamespace(width=6, height=7),
        m_SpriteAtlas=None,
        m_RD=SimpleNamespace(textureRectOffset=Point(1, 2)),
    )
    result = sprite_ui_image(sprite)
    assert result.size == (6, 7)
    assert result.getchannel("A").getbbox() == (1, 2, 3, 5)


def test_transparent_painting_fails_loudly(monkeypatch):
    class RootNoPaint(Root):
        def __init__(self):
            super().__init__(800, 900, [])
            self.find_child = lambda _: None

    class Az:
        prefab = Path("painting/empty")
        path = Path("/unused")
        gameobject = RootNoPaint()

    monkeypatch.setattr(portrait_roi, "_node_biandui", lambda _: object())
    monkeypatch.setattr(portrait_roi, "portrait_painting_matrix", lambda marker, **kw: (
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), {"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}
    ))

    with pytest.raises(RuntimeError, match="completely transparent"):
        portrait_roi.render_portrait_roi(
            Az(),
            background=Image.new("RGBA", (180, 256)),
            portrait_background=Image.new("RGBA", (62, 77)),
        )


@pytest.mark.parametrize("module", [portrait, portrait_roi])
def test_fleet_background_tracks_sprite_name_across_atlas_rebuilds(monkeypatch, module):
    image = Image.new("RGBA", (62, 77), (255, 255, 255, 26))

    def sprite(path_id, name):
        return SimpleNamespace(
            type=SimpleNamespace(name="Sprite"), path_id=path_id,
            peek_name=lambda: name, parse_as_object=lambda: SimpleNamespace(image=image),
        )

    objects = [sprite(6399283687414366503, "other"), sprite(4718087190694281236, "fleet_bg")]
    monkeypatch.setattr("UnityPy.load", lambda _: SimpleNamespace(objects=objects))
    assert module._load_portrait_bg("formationui_atlas") == image
    with pytest.raises(ValueError, match="found 0"):
        module._load_portrait_bg("formationui_atlas", path_id=6399283687414366503)
    objects.append(sprite(7, "fleet_bg"))
    with pytest.raises(ValueError, match="found 2"):
        module._load_portrait_bg("formationui_atlas")
