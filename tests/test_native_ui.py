"""Synthetic Sprite tests for the original Unity UI rendering path."""
from pathlib import Path

import numpy as np

from azurpaint import shipyard, squareicon
from azurpaint.native_ui import Shadow, SimpleImage, Sprite, pixel_centers


WHITE = (1, 1, 1, 1)
PLAIN = SimpleImage(False, (0.5, 0.5), WHITE)


def _sprite(name, texture):
    height, width = texture.shape[:2]
    return Sprite(name, texture, (width, height), (0, 0, width, height), (0, 0))


def test_trim_keeps_logical_sprite_position_and_fractional_uvs():
    yy, xx = np.mgrid[:8, :8]
    texture = np.stack((20 * xx, 10 * yy, 0 * xx, 0 * xx + 255), axis=-1).astype(np.uint8)
    sprite = Sprite("trimmed", texture, (6, 6), (1.25, 1, 2.5, 2), (2, 1))
    rgba = sprite.sample((0, 0, 6, 6), pixel_centers((6, 6)), PLAIN)

    expected_alpha = np.zeros((6, 6))
    expected_alpha[3:5, 2:4] = 255
    np.testing.assert_array_equal(rgba[..., 3], expected_alpha)
    np.testing.assert_array_equal(rgba[3, 2], [27.5, 50, 0, 255])


def test_preserve_aspect_uses_logical_size_and_rect_pivot():
    texture = np.full((2, 2, 4), 255, dtype=np.uint8)
    sprite = Sprite("trimmed", texture, (4, 2), (0, 0, 2, 2), (1, 0))
    style = SimpleImage(True, (0.25, 0.75), WHITE)
    rgba = sprite.sample((0, 0, 6, 6), pixel_centers((6, 6)), style)

    expected = np.zeros((6, 6))
    expected[1:4, 1:4] = 255
    np.testing.assert_array_equal(rgba[..., 3], expected)


def _mock_native_resources(monkeypatch, module, styles, sprites):
    class SpriteBundle:
        def __init__(self, path):
            self.path = Path(path).name

        def get(self, name):
            sprite = sprites[self.path]
            assert sprite.name == name
            return sprite

    monkeypatch.setattr(module, "SpriteBundle", SpriteBundle)
    monkeypatch.setattr(module, "load_simple_images", lambda *_: styles)


def test_native_shipyard_renders_rarity_and_portrait_on_opaque_backdrop(monkeypatch):
    rect = shipyard.Rect(0, 0, 80, 80)
    geometry = shipyard.ShipCardGeometry(rect, rect, rect)
    monkeypatch.setattr(shipyard, "load_shipcard_geometry", lambda _: geometry)
    portrait = np.zeros((80, 80, 4), dtype=np.uint8)
    portrait[9, 6] = (200, 160, 40, 153)
    _mock_native_resources(monkeypatch, shipyard, (PLAIN, PLAIN), {
        "portrait": _sprite("skin", portrait),
        "rarity": _sprite("star_level_card_2", np.array([[[100, 120, 140, 128]]])),
        "backdrop": _sprite("dockyard_bg", np.array([[[0, 20, 40, 255], [40, 60, 80, 255]]])),
    })
    renderer = shipyard.ShipyardIconRenderer("shipcardtpl", ui_scale=1, icon_roi_origin=(0, 0))
    output, metadata = renderer.render_native(
        "portrait", "rarity", expected_name="skin", background_name="star_level_card_2",
        backdrop_bundle="backdrop",
    )

    assert (output.mode, output.size) == ("RGB", (80, 80))
    assert output.getpixel((5, 9)) == (60, 80, 100)
    assert output.getpixel((6, 9)) == (144, 128, 64)
    assert metadata["backdrop_mean_rgb"] == [20, 40, 60]


def test_native_square_uses_portrait_texture_alpha_on_offset_shadow(monkeypatch):
    rect = squareicon.Rect(0, 0, 59, 59)
    geometry = squareicon.SquareIconGeometry(rect, rect, rect, local_scale=1)
    monkeypatch.setattr(squareicon, "load_square_geometry", lambda _: geometry)
    portrait = np.zeros((59, 59, 4), dtype=np.uint8)
    portrait[5, 5] = (200, 180, 100, 255)
    shadow = Shadow((2, 2), (0, 0, 0, 0.5), use_graphic_alpha=True)
    icon_style = SimpleImage(True, (0.5, 0.5), WHITE, shadow)
    _mock_native_resources(monkeypatch, squareicon, (PLAIN, icon_style), {
        "portrait": _sprite("skin", portrait),
        "weaponframes": _sprite("bg4", np.array([[[100, 120, 140, 255]]])),
    })
    renderer = squareicon.SquareIconRenderer("levelfleetselectview", ui_scale=1, icon_roi_origin=(0, 0))
    output, _ = renderer.render_native("portrait", "weaponframes", expected_name="skin", background_name="bg4")

    assert (output.mode, output.size) == ("RGB", (59, 59))
    assert output.getpixel((5, 5)) == (200, 180, 100)
    assert output.getpixel((7, 7)) == (50, 60, 70)
    assert output.getpixel((7, 8)) == (100, 120, 140)
