"""Keep production renderer independent from disposable parity code."""
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "azurpaint"


def local_imports(filename):
    tree = ast.parse((ROOT / filename).read_text())
    return {
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level > 0
    }


def test_portrait_roi_has_no_dependency_on_full_portrait():
    assert "portrait" not in local_imports("portrait_roi.py")
    assert "fleet" not in local_imports("portrait_roi.py")
    assert not (ROOT / "fleet.py").exists()
    assert not (ROOT / "fleet_roi.py").exists()


def test_icon_kinds_do_not_import_each_other():
    assert "shipyard" not in local_imports("squareicon.py")
    assert "squareicon" not in local_imports("shipyard.py")
    assert "icon_ui" in local_imports("squareicon.py")
    assert "icon_ui" in local_imports("shipyard.py")
