"""Unified rendering API: valid dispatch, optional skin asset, and strict errors."""
from pathlib import Path
from types import SimpleNamespace
import sys

from PIL import Image
import pytest

from azurpaint import icons


def touch_asset(tmp_path: Path, kind: str, name: str) -> Path:
    source = tmp_path / kind / name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"Bundle stub")
    return source


def test_invalid_kind():
    with pytest.raises(ValueError, match="Unknown icon kind"):
        icons.IconRenderer("/assets", "missing")


def test_missing_skin_skips_before_ui_bundle_loading(tmp_path, monkeypatch):
    from azurpaint import shipyard
    monkeypatch.setattr(shipyard, "ShipyardIconRenderer", lambda *_: pytest.fail("Common prefab should not load"))
    renderer = icons.IconRenderer(tmp_path, "shipyardicon")
    with pytest.raises(icons.MissingIconAsset, match="wuzang_h"):
        renderer.render("wuzang_h", "bg.png")


def test_portrait_dispatch_uses_manifest_and_roi(tmp_path, monkeypatch):
    from azurpaint import portrait_roi

    touch_asset(tmp_path, "painting", "wuzang_h")
    seen = []

    class FakeAzurpaint:
        def __init__(self, assets, prefab):
            seen.append((assets, prefab))
        def load(self, deps):
            seen.append(("load", deps))
        def check_dependency(self):
            return True

    class FakeManifest:
        def __init__(self, root):
            seen.append(("manifest", root))
        def get(self, painting):
            seen.append(("get", painting))
            return ("painting/wuzang_h_tex",)

    def fake_render(az, *, background):
        seen.append(("render", background))
        return Image.new("RGB", (154, 190)), {}

    monkeypatch.setattr(icons, "configure_unity_version", lambda *a, **kw: "2022.3.51f1")
    monkeypatch.setattr(icons, "PaintingDependencies", FakeManifest)
    monkeypatch.setitem(sys.modules, "azurpaint.main", SimpleNamespace(Azurpaint=FakeAzurpaint))
    monkeypatch.setattr(portrait_roi, "render_portrait_roi", fake_render)

    bg = Image.new("RGBA", (180, 256))
    img, _ = icons.render_icon(tmp_path, "wuzang_h", "portrait", bg)
    assert img.size == (154, 190)
    assert seen == [
        ("manifest", tmp_path),
        (tmp_path, Path("painting/wuzang_h")),
        ("get", "wuzang_h"),
        ("load", ("painting/wuzang_h_tex",)),
        ("render", bg),
    ]


def test_missing_cab_is_error(tmp_path, monkeypatch):
    touch_asset(tmp_path, "painting", "bad")

    class FakeAzurpaint:
        def __init__(self, *_):
            pass
        def load(self, _):
            pass
        def check_dependency(self):
            return False
        dependencies = ("CAB-required",)
        cabs = ()

    class FakeManifest:
        def __init__(self, *_):
            pass
        def get(self, _):
            return ("painting/bad_tex",)

    monkeypatch.setattr(icons, "configure_unity_version", lambda *a, **kw: "2022.3.51f1")
    monkeypatch.setattr(icons, "PaintingDependencies", FakeManifest)
    monkeypatch.setitem(sys.modules, "azurpaint.main", SimpleNamespace(Azurpaint=FakeAzurpaint))
    with pytest.raises(RuntimeError, match="CAB-required"):
        icons.render_icon(tmp_path, "bad", "portrait", "bg.png")


def test_shipyard_dispatch_uses_template_dir_and_cached_prefab(tmp_path, monkeypatch):
    from azurpaint import shipyard
    seen = []

    class FakeRenderer:
        def __init__(self, prefab):
            seen.append(prefab)
        def render(self, sprite, bg, *, expected_name):
            seen.append((sprite, bg, expected_name))
            return Image.new("RGB", (80, 80)), {}

    monkeypatch.setattr(icons, "configure_unity_version", lambda *a, **kw: "2022.3.51f1")
    monkeypatch.setattr(shipyard, "ShipyardIconRenderer", FakeRenderer)
    renderer = icons.IconRenderer(tmp_path, "shipyardicon")
    for name in ("one", "two"):
        touch_asset(tmp_path, "shipyardicon", name)
        image, _ = renderer.render(name, "bg.png")
        assert image.size == (80, 80)
    assert seen == [
        tmp_path / "template" / "shipcardtpl",
        (tmp_path / "shipyardicon" / "one", "bg.png", "one"),
        (tmp_path / "shipyardicon" / "two", "bg.png", "two"),
    ]


def test_square_dispatch(tmp_path, monkeypatch):
    from azurpaint import squareicon
    seen = []

    class FakeRenderer:
        def __init__(self, prefab):
            seen.append(prefab)
        def render(self, sprite, bg, *, expected_name):
            seen.append((sprite, bg, expected_name))
            return Image.new("RGB", (59, 59)), {}

    monkeypatch.setattr(icons, "configure_unity_version", lambda *a, **kw: "2022.3.62f3")
    monkeypatch.setattr(squareicon, "SquareIconRenderer", FakeRenderer)
    touch_asset(tmp_path, "squareicon", "wuzang")
    image, _ = icons.render_icon(tmp_path, "wuzang", "squareicon", "bg.png")
    assert image.size == (59, 59)
    assert seen == [
        tmp_path / "ui" / "levelfleetselectview",
        (tmp_path / "squareicon" / "wuzang", "bg.png", "wuzang"),
    ]


def test_cli_missing_optional_skin_does_not_create_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "azurpaint.icons", "--assets", str(tmp_path), "--painting", "wuzang_n",
        "--kind", "squareicon", "--bg", "bg.png", "--output-dir", str(tmp_path / "output")
    ])
    icons.main()
    assert "SKIP" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


def test_preplanned_portrait_loads_exact_paths_without_dependency_manifest(tmp_path, monkeypatch):
    from azurpaint import portrait_roi
    paths = ("painting/wuzang", "custom_builtin", "painting/specific_tex", "ui/formationui_atlas")
    for path in (*paths, "painting/unused_tex"):
        bundle = tmp_path / path
        bundle.parent.mkdir(parents=True, exist_ok=True)
        bundle.write_bytes(b"fixture")
    loaded = []

    class FakeAzurpaint:
        def __init__(self, assets, prefab):
            assert (assets, prefab) == (tmp_path, Path(paths[0]))
        def load(self, inputs):
            loaded.extend(inputs)
        def check_dependency(self):
            return True

    monkeypatch.setattr(icons, "configure_unity_version", lambda *_args, **_kwargs: "2022.3.51f1")
    monkeypatch.setattr(icons, "PaintingDependencies", lambda *_: pytest.fail("renderer reopened the index"))
    monkeypatch.setitem(sys.modules, "azurpaint.main", SimpleNamespace(Azurpaint=FakeAzurpaint))
    monkeypatch.setattr(portrait_roi, "render_portrait_roi", lambda *args, **kwargs: (Image.new("RGB", (154,190)), {}))
    renderer = icons.IconRenderer(tmp_path, "portrait", unity_version="2022.3.51f1")
    image, _ = renderer.render("wuzang", "bg.png", required_paths=paths)
    assert image.size == (154, 190)
    assert loaded == list(paths[1:-1])
    (tmp_path / "custom_builtin").unlink()
    with pytest.raises(FileNotFoundError, match="custom_builtin"):
        renderer.render("wuzang", "bg.png", required_paths=paths)


def test_supplied_plan_cannot_borrow_unlisted_bundles(tmp_path):
    touch_asset(tmp_path, "squareicon", "skin")
    touch_asset(tmp_path, "ui", "levelfleetselectview")
    touch_asset(tmp_path, "other", "unused")
    renderer = icons.IconRenderer(tmp_path, "squareicon")
    main = "squareicon/skin"
    ui = "ui/levelfleetselectview"
    with pytest.raises(ValueError, match="must include"):
        renderer.render("skin", "bg.png", required_paths=(main,))
    with pytest.raises(ValueError, match="Unexpected bundles"):
        renderer.render("skin", "bg.png", required_paths=(main, ui, "other/unused"))
    with pytest.raises(ValueError, match="No Unity engine version in plan"):
        renderer.render("skin", "bg.png", required_paths=(main, ui))
