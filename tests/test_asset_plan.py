import json
import sys
from types import SimpleNamespace

import pytest

from azurpaint.asset_plan import ClientAssetIndex, icon_candidates


def make_index(tmp_path, monkeypatch, filter_map, *, omit_child=False, invalid=False):
    edges = {
        "painting/a": ["custom_builtin", "painting/a_tex"],
        "painting/a_n": ["painting/a_n_tex"],
        "painting/a_tex": [],
        "painting/a_n_tex": [],
        "painting/a_rw_tex": [],
        "painting/b": ["custom_builtin", "painting/touming_tex"],
        "custom_builtin": ["shader"],
        "shader": ["custom_builtin"],
        "painting/touming_tex": [],
        "painting/unused_tex": [],
    }
    if omit_child:
        del edges["painting/a_n"]
    if invalid:
        edges["painting/a"].append("missing-key")
    data = {
        "m_Keys": list(edges),
        "m_Values": [
            {"m_FileName": "../AssetBundles/android/" + name, "m_Dependencies": deps}
            for name, deps in edges.items()
        ],
    }
    bundle = tmp_path / "dependencies"
    bundle.write_bytes(b"UnityFS\0\0\0\0\x085.x.x\0fixture\0")
    obj = SimpleNamespace(type=SimpleNamespace(name="MonoBehaviour"), parse_as_dict=lambda: data)
    unity = SimpleNamespace(config=SimpleNamespace(), load=lambda _: SimpleNamespace(objects=[obj]))
    monkeypatch.setitem(sys.modules, "UnityPy", unity)
    return ClientAssetIndex.from_files(bundle, filter_map, unity_version="2022.3.51f1")


GROUP = ["painting/a", "painting/a_n", "painting/a_tex", "painting/a_rw_tex", "painting/a_n_tex"]


def test_candidates_and_exact_static_inputs(tmp_path, monkeypatch):
    index = make_index(tmp_path, monkeypatch, None)
    assert icon_candidates("A", "portrait") == ("painting/a", "painting/a_n")
    assert icon_candidates("a_n", "portrait") == ("painting/a_n",)
    for kind, ui in [("squareicon", "ui/levelfleetselectview"), ("shipyardicon", "template/shipcardtpl")]:
        (main,) = icon_candidates("a", kind)
        assert index.plan(kind, main) == (f"{kind}/a", ui)
        with pytest.raises(ValueError, match="main bundle"):
            index.plan(kind, "painting/a")


@pytest.mark.parametrize("json_file", [False, True])
def test_variant_specific_textures_and_transitive_shared_inputs(tmp_path, monkeypatch, json_file):
    if json_file:
        filter_map = tmp_path / "map.json"
        filter_map.write_text(json.dumps({"a": {"res_list": GROUP}}))
    else:
        filter_map = {"a": tuple(GROUP)}
    index = make_index(tmp_path, monkeypatch, filter_map)
    assert index.plan("portrait", "painting/a") == (
        "painting/a", "custom_builtin", "painting/a_rw_tex", "painting/a_tex", "shader", "ui/formationui_atlas"
    )
    assert set(index.plan("portrait", "painting/a_n")) == {
        "painting/a_n", "painting/a_n_tex", "painting/a_rw_tex", "ui/formationui_atlas"
    }
    assert set(index.plan("portrait", "painting/b")) == {
        "painting/b", "custom_builtin", "shader", "painting/touming_tex", "ui/formationui_atlas"
    }
    assert "painting/unused_tex" in index.unmapped_textures


def test_filter_map_fallback_keeps_declared_dependencies(tmp_path, monkeypatch):
    index = make_index(tmp_path, monkeypatch, {"a": GROUP}, omit_child=True)
    assert "painting/a_n" in index.fallback_paths
    assert set(index.plan("portrait", "painting/a_n")) == set(GROUP) | {
        "custom_builtin", "shader", "ui/formationui_atlas",
    }
    with pytest.raises(KeyError):
        index.plan("portrait", "painting/missing")


def test_invalid_source_data_is_rejected(tmp_path, monkeypatch):
    with pytest.raises(TypeError, match="res_list"):
        make_index(tmp_path, monkeypatch, {"a": {"res_list": [10]}})
    with pytest.raises(ValueError, match="missing-key"):
        make_index(tmp_path, monkeypatch, None, invalid=True)
