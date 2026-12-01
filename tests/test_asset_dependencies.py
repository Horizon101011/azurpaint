"""Checks UnityFS version detection and game-provided Painting dependencies."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from azurpaint import asset_dependencies as dep


def make_bundle(path: Path, version: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"UnityFS\0\x00\x00\x00\x08" + b"5.x.x\0" + version.encode("ascii") + b"\0" + bytes(80))
    return path


def test_unity_header_version_and_missing_version(tmp_path):
    a = make_bundle(tmp_path / "painting" / "cn", "2022.3.51f1")
    b = make_bundle(tmp_path / "painting" / "invalid", "0.0.0")
    assert dep.read_unity_version(a) == "2022.3.51f1"
    assert dep.read_unity_version(b) is None


def test_version_from_correct_server_and_explicit_override(tmp_path, monkeypatch):
    make_bundle(tmp_path / "painting" / "cn", "2022.3.51f1")
    unity_stub = SimpleNamespace(config=SimpleNamespace(FALLBACK_UNITY_VERSION=None))
    monkeypatch.setitem(sys.modules, "UnityPy", unity_stub)
    assert dep.configure_unity_version(tmp_path) == "2022.3.51f1"
    assert unity_stub.config.FALLBACK_UNITY_VERSION == "2022.3.51f1"
    assert dep.configure_unity_version(tmp_path, version="2022.3.62f3") == "2022.3.62f3"
    assert unity_stub.config.FALLBACK_UNITY_VERSION == "2022.3.62f3"


def test_manifest_mapping_exact_not_prefix(tmp_path, monkeypatch):
    (tmp_path / "dependencies").write_bytes(b"fixture")
    data = {
        "m_Keys": ["painting/wuzang_h_tex", "painting/wuzang_4_tex"],
        "m_Values": [
            {"m_FileName": "Assets/AssetBundles/painting/wuzang_h", "m_Dependencies": ["painting/wuzang_h_tex"]},
            {"m_FileName": "Assets/AssetBundles/painting/wuzang_4", "m_Dependencies": ["painting/wuzang_4_tex"]},
        ],
    }
    obj = SimpleNamespace(type=SimpleNamespace(name="MonoBehaviour"), parse_as_dict=lambda: data)
    monkeypatch.setitem(sys.modules, "UnityPy", SimpleNamespace(load=lambda *_: SimpleNamespace(objects=[obj])))
    resolver = dep.PaintingDependencies(tmp_path)
    assert resolver.get("wuzang_h") == ("painting/wuzang_h_tex",)
    assert resolver.get("wuzang_4") == ("painting/wuzang_4_tex",)
    assert resolver.get("missing") == ()


def test_manifest_missing_is_not_ignored(tmp_path):
    with pytest.raises(FileNotFoundError, match="dependency manifest"):
        dep.PaintingDependencies(tmp_path)
