"""Offline tests for the Prefab-based SquareIcon renderer."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from azurpaint import squareicon as sq


HERE = Path(__file__).resolve().parent


def fixture(which: str) -> dict:
    return json.loads((HERE / f"square_{which}_fixture.json").read_text())


def geom(which: str = "level") -> sq.SquareIconGeometry:
    return sq.geometry_from_typetrees(fixture(which))


def synthetic() -> Image.Image:
    rng = np.random.default_rng(26)
    return Image.fromarray(rng.integers(0, 256, (116, 116, 4), dtype=np.uint8), "RGBA")


def test_both_fleet_select_prefabs_have_identical_geometry():
    a, b = geom("level"), geom("world")
    assert sq._same_geometry(a, b)
    assert (a.background.width, a.background.height) == (192, 192)
    assert (a.portrait.x, a.portrait.y) == (2, 2)
    assert (a.portrait.width, a.portrait.height) == (188, 188)
    assert a.local_scale == pytest.approx(0.65)


def test_prefab_has_independent_icon_and_background_sizes():
    g = geom()
    icon = sq.rect_warp_matrix((116, 116), g.portrait, g)
    bg = sq.rect_warp_matrix((116, 116), g.background, g)
    assert icon[0, 0] == pytest.approx((188 * 0.65 * 2 / 3) / 116)
    assert bg[0, 0] == pytest.approx((192 * 0.65 * 2 / 3) / 116)
    assert icon[0, 0] != pytest.approx(bg[0, 0])
    i_left = float(icon[0, 2] - (icon[0, 0] - 1) / 2)
    b_left = float(bg[0, 2] - (bg[0, 0] - 1) / 2)
    assert i_left == pytest.approx(-11.1, abs=1e-5)
    assert b_left - i_left == pytest.approx(-2 * 0.65 * 2 / 3, abs=1e-5)


def test_render_returns_reference_image_and_geometry_boxes():
    reference, meta = sq.render_squareicon(synthetic(), Image.new("RGB", (116, 116), (90, 80, 70)), geom())
    assert reference.size == (59, 59)
    assert reference.mode == "RGB"
    assert "status_preprocessed" not in meta
    assert "mood_selfmask_roi" not in meta


def test_missing_icon_bg_child_fails():
    source = fixture("level")
    icon_pid = next(pid for pid, entry in source.items() if entry["cid"] == 224 and entry["data"]["m_SizeDelta"]["x"] == -4)
    del source[icon_pid]
    with pytest.raises(ValueError, match="one fleet-select"):
        sq.geometry_from_typetrees(source)


def test_reject_rotation_on_portrait():
    source = fixture("world")
    for entry in source.values():
        if entry["cid"] == 224 and entry["data"]["m_SizeDelta"]["x"] == -4:
            entry["data"]["m_LocalRotation"]["z"] = 0.1
            break
    with pytest.raises(ValueError, match="rotation"):
        sq.geometry_from_typetrees(source)


def test_bundle_loader_unitypy_like_stub(monkeypatch):
    sample = fixture("world")

    class FakeObject:
        def __init__(self, pid, record):
            self.path_id = int(pid)
            self.type = SimpleNamespace(name="GameObject" if record["cid"] == 1 else "RectTransform")
            self.record = record

        def read_typetree(self):
            return self.record["data"]

    monkeypatch.setitem(sys.modules, "UnityPy", SimpleNamespace(load=lambda _path: SimpleNamespace(objects=[FakeObject(pid, rec) for pid, rec in sample.items()])))
    assert sq.load_square_geometry("ui/worldfleetselect") == geom("world")


def test_renderer_background_cache_and_verify_ui(monkeypatch):
    seen = []

    def fake_geometry(name):
        seen.append(name)
        return geom("level" if "level" in str(name) else "world")

    monkeypatch.setattr(sq, "load_square_geometry", fake_geometry)
    monkeypatch.setattr(sq, "load_square_sprite", lambda *_a, **_k: synthetic())
    renderer = sq.SquareIconRenderer("level", verify_ui_bundle="world")
    assert seen == ["level", "world"]
    for _ in range(3):
        result, meta = renderer.render("fake_sprite", Image.new("RGB", (116, 116), (10, 20, 30)))
        assert result.size == (59, 59)
        assert meta["sprite_bundle"] == "fake_sprite"
    assert seen == ["level", "world"]


def test_squareicon_sprite_loader_handles_hashed_name(monkeypatch):
    class SpriteObj:
        type = SimpleNamespace(name="Sprite")

        def read_typetree(self):
            return {"#427": "wuzang_h"}

        def parse_as_object(self):
            return SimpleNamespace(image=Image.new("RGBA", (116, 116), (8, 7, 6, 255)))

    monkeypatch.setitem(sys.modules, "UnityPy", SimpleNamespace(load=lambda _: SimpleNamespace(objects=[SpriteObj()])))
    image = sq.load_square_sprite("squareicon/wuzang_h", expected_name="wuzang_h")
    assert image.size == (116, 116)
    with pytest.raises(ValueError, match="one SquareIcon Sprite"):
        sq.load_square_sprite("squareicon/wuzang_h", expected_name="ruifeng")
