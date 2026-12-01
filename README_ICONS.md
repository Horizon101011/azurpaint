# Raw AssetBundle icon rendering

Render image references from the original game resources. This package performs
**RGB compositing only**; the consuming Hash pipeline owns self-masks, pHash,
classification, and database updates.

## Unified command

```bash
python -m azurpaint.icons \
  --assets /AssetBundles \
  --painting wuzang_h \
  --kind portrait \
  --bg bg/shipyardicon/6.png \
  --output-dir /root/output/portrait
```

Only `/root/output/portrait/wuzang_h.png` is produced; no sidecar JSON or hash.
If no valid Unity engine version can be read from the current client's Bundle
headers, provide `--unity-version 2022.3.51f1` (or the actual server's Unity
version). The fallback is used only for Bundles with missing/`0.0.0` versions.
It does not override a valid version embedded in a file.

| Kind | Source Bundle | Common geometry Bundle | Background PNG | PNG size |
| --- | --- | --- | --- | --- |
| `portrait` | `painting/<skin>` | `ui/formationui_atlas` | `bg/shipyardicon/<rarity>.png` | 154×190 |
| `shipyardicon` | `shipyardicon/<skin>` | `template/shipcardtpl` | `bg/shipyardicon/<rarity>.png` | 80×80 |
| `squareicon` | `squareicon/<skin>` | `ui/levelfleetselectview` | `bg/squareicon/<rarity>.png` | 59×59 |

`portrait` accepts suffixes such as `_n` if the corresponding Painting exists.
Other kinds are never synthesized from a Painting: when a skin-specific Bundle
is absent, the CLI prints `SKIP` to stderr and exits successfully **without
creating a PNG**. The Python API raises `MissingIconAsset(FileNotFoundError)`
so a batch pipeline can skip that kind explicitly. Malformed resources,
missing shared Prefabs, and incomplete Painting dependencies remain fatal.

## Painting dependencies and client versions

The portrait entrypoint requires the original `AssetBundles/dependencies`
resource. Its MonoBehaviour metadata provides the exact `m_FileName` to
`m_Dependencies` relationship, following the explicit dependency-loading
approach used in Azurex. `Azurpaint.load()` receives those paths instead of
scanning every other Painting with the same name prefix. The image renderer
checks unresolved CAB dependencies rather than proceeding with incomplete
source textures. All required resources must be present locally.

`UnityPy.config.FALLBACK_UNITY_VERSION` is set from a valid UnityFS header
within the current AssetBundles tree, preferring the requested asset. A valid
`--unity-version` takes precedence. Since this is process-global configuration,
run different clients (CN/EN/JP/etc.) in separate processes if generating
concurrently.

## Python API

```python
from azurpaint.icons import IconRenderer, MissingIconAsset

renderer = IconRenderer('/AssetBundles', 'shipyardicon')
try:
    image, metadata = renderer.render('wuzang_h', 'bg/shipyardicon/6.png')
except MissingIconAsset:
    pass  # no corresponding shipyardicon: continue with other kinds
```

Reuse `IconRenderer` for batches to cache UI geometry and the dependency map.

## Portrait parity validation

Production uses `azurpaint.portrait_roi`, which owns its own geometry, source
ROI extraction, background composition, and warp logic. It does not import
`azurpaint.portrait`. The latter is a separate full-canvas implementation kept
only until real-image parity validation is complete. To compare them:

```bash
python -m scripts.portrait_compare \
  --assets /AssetBundles --painting wuzang_h \
  --bg bg/shipyardicon/6.png \
  --output-dir /root/output/portrait-compare
```

The full renderer, its corresponding test, and the comparison script can later
be deleted without changes to the ROI renderer or unified CLI. The 154×190
frame preserves the original top edge (`CROP_Y=181`) of the 154×220 crop;
the last 30 rows are removed, not rescaled.

`shipyardicon` and `squareicon` use independent Prefab parsers and depend only
on a small common `icon_ui` helper module; neither imports the other kind.

## Tests

```bash
python -m pip install -e . pytest
python -m pytest -q tests/test_portrait.py tests/test_portrait_roi.py \
  tests/test_shipyard.py tests/test_squareicon.py tests/test_icons.py \
  tests/test_asset_dependencies.py tests/test_renderer_independence.py
```

The tests use extracted Prefab geometry fixtures and synthetic image layers;
real AssetBundles must still be checked in the target client's environment.

## Planning bundles for batch rendering

`icon_candidates(skin, kind)` lists the candidate main AssetBundle paths. Check
availability in your client manifests before requesting a plan. Portrait may
also have a `_n` variant. Each plan includes the main bundle, its required
inputs and the UI bundle used for the selected kind. The caller provides the
rarity background image separately.

```python
from azurpaint.asset_plan import ClientAssetIndex, icon_candidates
from azurpaint.icons import IconRenderer

index = ClientAssetIndex.from_files("AssetBundles/dependencies", "ShareCfg/painting_filte_map.json")
main, _ = icon_candidates("ruifeng", "portrait")
paths = index.plan("portrait", main)

# Stage these exact files under one local root, preserving their relative paths.
renderer = IconRenderer("staged/AssetBundles", "portrait", unity_version="2022.3.51f1")
image, metadata = renderer.render("ruifeng", "rarity.png", required_paths=paths)
```

A batch may pass `filter_map` as a converted JSON path or a dictionary. For a
local standalone render, the optional `--filter-map` CLI argument adds Lua
texture associations to the client's bundle declarations. When a plan is
supplied, the staged folder needs only its listed bundles. If every header in
that plan omits its engine version, pass the version obtained from the source
client to `IconRenderer`.
