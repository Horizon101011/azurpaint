"""Pure renderer/geometry checks; no game assets or UnityPy required."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

PORTRAIT_MODULE = Path(__file__).resolve().parents[1] / "azurpaint" / "portrait.py"
spec = importlib.util.spec_from_file_location("_portrait_under_test", PORTRAIT_MODULE)
assert spec and spec.loader
portrait = importlib.util.module_from_spec(spec)
spec.loader.exec_module(portrait)


def fake_marker(x, y, w, h, scale=1.0):
    root = SimpleNamespace(
        global_offset=SimpleNamespace(x=0, y=0),
        RectTransform=SimpleNamespace(size_delta=SimpleNamespace(x=545, y=1024)),
    )
    frame = SimpleNamespace(name="frameContain", scale=SimpleNamespace(x=1, y=1))
    return SimpleNamespace(
        root=root, parent=frame,
        RectTransform=SimpleNamespace(
            size_delta=SimpleNamespace(x=w, y=h),
            anchor_pos=SimpleNamespace(x=x - 545 / 2, y=1024 / 2 - y),
        ),
        scale=SimpleNamespace(x=scale, y=scale),
    )


def test_bensen_marker_to_canvas_and_affine():
    marker = fake_marker(545 / 2 + 1, 1024 / 2 - 127, 236, 464)
    mat, info = portrait.portrait_painting_matrix(marker)
    np.testing.assert_allclose(info["marker_center_canvas"], [273.5, 385.0])
    np.testing.assert_allclose(info["scale"], (232 * 2 / 3) / 236)
    np.testing.assert_allclose(np.dot(mat, [273.5, 385.0, 1.0]), [77.0, 183.6666666667], atol=1e-7)


def test_background_sprite_warp_geometry():
    src = Image.new("RGBA", (180, 256), (100, 150, 200, 255))
    warped, mat = portrait._background_warp(src)
    assert warped.size == portrait.PORTRAIT_SIZE
    np.testing.assert_allclose(mat[0, 0], 148 / 180)
    np.testing.assert_allclose(mat[1, 1], (628 * 2 / 3) / 256)
    np.testing.assert_allclose(mat[0, 2], 3.0, atol=1e-6)
    np.testing.assert_allclose(mat[1, 2], 156.333333333333 - 181, atol=1e-6)


def test_bg_alpha_order():
    bg = Image.new("RGBA", (62, 77), (255, 255, 255, 26))
    rarity = Image.new("RGBA", (180, 256), (0, 0, 0, 0))
    paint = Image.new("RGBA", portrait.PORTRAIT_SIZE, (0, 0, 0, 0))
    out, meta = portrait.compose_portrait_layers(paint, rarity, bg)
    assert out.size == portrait.PORTRAIT_SIZE
    assert out.mode == "RGB"
    assert out.getpixel((40, 50)) == (26, 26, 26)
    assert meta["fleet_bg_center_rgba"] == [255, 255, 255, 26]
    paint.putpixel((40, 50), (255, 0, 0, 255))
    out, _ = portrait.compose_portrait_layers(paint, rarity, bg)
    assert out.getpixel((40, 50)) == (255, 0, 0)


def test_reject_unexpected_atlas_without_misrender():
    try:
        portrait._portrait_bg_center_rgba(Image.new("RGBA", (12, 13)))
    except ValueError as error:
        assert "nine-slice metadata" in str(error)
    else:
        assert False, "Should fail explicitly for unknown fleet_bg geometry"


def test_node_selection_no_loose_marker():
    good = SimpleNamespace(RectTransform=SimpleNamespace())
    frame = SimpleNamespace(find_child=lambda name: good if name == "biandui" else None)
    root = SimpleNamespace(find_child=lambda name: frame if name == "frameContain" else None)
    assert portrait._node_biandui(root) is good


def test_render_portrait_keeps_upstream_create_untrimmed():
    marker = fake_marker(300.0, 400.0, 236.0, 464.0)
    frame = SimpleNamespace(find_child=lambda name: marker if name == "biandui" else None)
    root = SimpleNamespace(find_child=lambda name: frame if name == "frameContain" else None)
    raw = Image.new("RGBA", (800, 900), (0, 0, 0, 0))
    for y in range(392, 409):
        for x in range(292, 309):
            raw.putpixel((x, y), (255, 0, 0, 255))
    options = []

    class FakeAzurpaint:
        path = Path("/does/not/matter")
        prefab = Path("painting/demo")
        gameobject = root

        def create(self, *, trim, downscale, include_hx):
            options.append((trim, downscale, include_hx))
            return raw

    rarity = Image.new("RGBA", (180, 256), (0, 0, 0, 0))
    bg = Image.new("RGBA", (62, 77), (255, 255, 255, 26))
    result, metadata = portrait.render_portrait(FakeAzurpaint(), background=rarity, portrait_background=bg)
    assert options == [(False, False, False)]
    assert result.size == portrait.PORTRAIT_SIZE
    assert result.getpixel((77, 184))[0] > 200
    assert metadata["painting_canvas_size"] == [800, 900]
