"""ShipyardIcon tests; require no UnityPy and no local game bundles.

The geometry fixture contains real ShipCardTpl RectTransforms and GameObject
names taken from the uploaded original Bundle. All other image data is synthetic.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from azurpaint import shipyard


def geometry():
    fixture = Path(__file__).with_name('shipcardtpl_fixture.json')
    return shipyard.geometry_from_typetrees(json.loads(fixture.read_text()))


def test_original_shipcardtpl_prefab_tree():
    g = geometry()
    assert (g.card.width, g.card.height) == (232, 325)
    assert g.icon == shipyard.Rect(8, 18, 216, 289)
    assert g.background == shipyard.Rect(13, 18, 206, 289)


def test_prefab_geometry_has_no_independent_background_offset():
    g = geometry()
    icon_matrix = shipyard.rect_warp_matrix((216, 288), g.icon, g)
    bg_matrix = shipyard.rect_warp_matrix((184, 256), g.background, g)
    assert icon_matrix[0, 0] == pytest.approx((216 * (2 / 3)) / 216)
    assert icon_matrix[1, 1] == pytest.approx((289 * (2 / 3)) / 288)
    assert bg_matrix[0, 0] == pytest.approx((206 * (2 / 3)) / 184)
    assert bg_matrix[1, 1] == pytest.approx((289 * (2 / 3)) / 256)
    icon_left = icon_matrix[0, 2] - (icon_matrix[0, 0] - 1) / 2
    bg_left = bg_matrix[0, 2] - (bg_matrix[0, 0] - 1) / 2
    icon_top = icon_matrix[1, 2] - (icon_matrix[1, 1] - 1) / 2
    bg_top = bg_matrix[1, 2] - (bg_matrix[1, 1] - 1) / 2
    assert icon_left == pytest.approx(-33)
    assert icon_top == pytest.approx(-25)
    assert bg_left - icon_left == pytest.approx(10 / 3)
    assert bg_top == pytest.approx(icon_top)
    assert g.background.height * (2 / 3) == pytest.approx(192.6666666667)
    assert g.background.height * (2 / 3) != pytest.approx(208)


def test_offset_changes_both_layers_together():
    g = geometry()
    offset = (-20.0, -17.0)
    mi = shipyard.rect_warp_matrix((216, 288), g.icon, g, icon_roi_origin=offset)
    mb = shipyard.rect_warp_matrix((184, 256), g.background, g, icon_roi_origin=offset)
    di = mi - shipyard.rect_warp_matrix((216, 288), g.icon, g)
    db = mb - shipyard.rect_warp_matrix((184, 256), g.background, g)
    assert (di[0,2], di[1,2]) == pytest.approx((13, 8))
    assert (db[0,2], db[1,2]) == pytest.approx((13, 8))
    assert np.count_nonzero(di) == 2
    assert np.count_nonzero(db) == 2


def test_anchored_pivot_transform_under_stretch():
    parent = (0.0, 0.0, 232.0, 325.0)
    dat = dict(m_AnchorMin=dict(x=0, y=0), m_AnchorMax=dict(x=1, y=1),
               m_AnchoredPosition=dict(x=0, y=0), m_SizeDelta=dict(x=-16, y=-36),
               m_Pivot=dict(x=0.5, y=0.5))
    assert shipyard._tree_node_rect(dat, parent) == pytest.approx((8,18,216,289))


def test_render_composite_geometry_and_output():
    g = geometry()
    src = Image.new('RGBA',(216,288),(110,50,180,230))
    bg = Image.new('RGBA',(184,256),(40,90,160,255))
    out, meta = shipyard.render_shipyard_icon(src,bg,g)
    assert out.mode == 'RGB'
    assert out.size == (80,80)
    assert meta['prefab_geometry']['icon']['width'] == 216
    assert meta['background_matrix'][1][0] == 0


def test_composite_matches_reference_float_alpha_over():
    bg = np.array([[[100,60,30,170]]],dtype=np.uint8)
    top = np.array([[[200,80,10,110]]],dtype=np.uint8)
    out = shipyard._over(bg,top)
    sa=110/255; ba=170/255; aa=sa+ba*(1-sa)
    expected=(np.array([200.,80.,10.])*sa + np.array([100.,60.,30.])*ba*(1-sa))/aa
    assert np.allclose(out[0,0],np.floor(expected+0.5),atol=1)


def test_reject_missing_prefab_node():
    fixture = json.loads(Path(__file__).with_name('shipcardtpl_fixture.json').read_text())
    # Remove bg RectTransform, but leave parent's child pointer intact.
    del fixture['5299326606800293256']
    with pytest.raises(ValueError,match="bg"):
        shipyard.geometry_from_typetrees(fixture)


def test_bundle_loaders_via_unitypy_like_stub(monkeypatch):
    fixture = json.loads(Path(__file__).with_name('shipcardtpl_fixture.json').read_text())

    class Obj:
        def __init__(self,pid,rec):
            self.path_id=int(pid)
            self.type=SimpleNamespace(name='GameObject' if rec['cid']==1 else 'RectTransform')
            self.rec=rec
        def read_typetree(self): return self.rec['data']

    env=SimpleNamespace(objects=[Obj(k,v) for k,v in fixture.items()])
    monkeypatch.setitem(sys.modules,'UnityPy',SimpleNamespace(load=lambda _: env))
    out=shipyard.load_shipcard_geometry('shipcardtpl')
    assert out==geometry()


def test_nontrivial_rotation_fails_loudly():
    fixture = json.loads(Path(__file__).with_name('shipcardtpl_fixture.json').read_text())
    fixture['-521419407618306680']['data']['m_LocalRotation']['z'] = 0.1
    with pytest.raises(ValueError,match='rotation'):
        shipyard.geometry_from_typetrees(fixture)


def test_shipyard_sprite_bundle_loader_and_expected_name(monkeypatch):
    class SpriteObj:
        path_id = 123
        type = SimpleNamespace(name='Sprite')
        def read_typetree(self): return {'m_Name': 'ruifeng'}
        def parse_as_object(self):
            return SimpleNamespace(image=Image.new('RGBA', (216,288),(7,8,9,255)))

    monkeypatch.setitem(sys.modules,'UnityPy',SimpleNamespace(
        load=lambda _: SimpleNamespace(objects=[SpriteObj()])))
    out=shipyard.load_shipyard_sprite('bundle', expected_name='ruifeng')
    assert out.size==(216,288)
    with pytest.raises(ValueError,match='ruifeng_2'):
        shipyard.load_shipyard_sprite('bundle', expected_name='ruifeng_2')


def test_renderer_reuses_card_geometry(monkeypatch):
    g=geometry()
    hits=[]
    def load_card(path):
        hits.append(path)
        return g
    monkeypatch.setattr(shipyard,'load_shipcard_geometry',load_card)
    monkeypatch.setattr(shipyard,'load_shipyard_sprite',lambda *a, **kw: Image.new('RGBA',(216,288),(80,40,30,255)))
    obj=shipyard.ShipyardIconRenderer('shipcardtpl')
    for name in ('a','b'):
        icon,info=obj.render(name,Image.new('RGBA',(184,256),(50,80,60,255)))
        assert icon.size==(80,80)
        assert info['sprite_bundle']==name
    assert hits==['shipcardtpl']
