"""Generate standardized RGB icon ROIs from original Unity AssetBundles.

The caller supplies the rarity background and owns subsequent masking or
perceptual hashing. Missing skin-specific Bundles are skippable; missing shared
resources and invalid Bundles are errors.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image

from .asset_dependencies import PaintingDependencies, configure_unity_version, read_unity_version
from .asset_plan import KINDS, UI_BUNDLES, icon_candidates


class MissingIconAsset(FileNotFoundError):
    """The requested skin has no Bundle for this kind."""


class IconRenderer:
    def __init__(
        self, assets: str | Path, kind: str, *, unity_version: str | None = None, filter_map=None
    ):
        if kind not in KINDS:
            raise ValueError(f"Unknown icon kind {kind!r}; expected one of {KINDS}")
        self.assets = Path(assets)
        self.kind = kind
        self.unity_version = unity_version
        self.filter_map = filter_map
        self._renderer = None
        self._dependencies: PaintingDependencies | None = None
        self._resolved_version: str | None = None

    def render(
        self, painting: str, bg: str | Path | Image.Image, *, required_paths: Iterable[str] | None = None
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Render a skin variant, optionally using a complete preselected bundle plan."""
        main = icon_candidates(painting, self.kind)[0]
        source = self.assets / main
        if not source.is_file():
            raise MissingIconAsset(f"Missing {self.kind} skin asset: {source}")

        ui = UI_BUNDLES[self.kind]
        version = self._resolved_version or self.unity_version
        dependencies = ()
        if required_paths is not None:
            paths = tuple(dict.fromkeys(required_paths))
            if main not in paths or ui not in paths:
                raise ValueError(f"Plan for {main} must include {main} and {ui}")
            dependencies = tuple(path for path in paths if path not in (main, ui))
            if self.kind != "portrait" and dependencies:
                raise ValueError(f"Unexpected bundles in {self.kind} plan: {dependencies}")
            for path in paths:
                if (any(part in ("", ".", "..") for part in path.split("/"))
                        or "\\" in path or ":" in path):
                    raise ValueError(f"Invalid relative bundle path: {path!r}")
                if not (self.assets / path).is_file():
                    raise FileNotFoundError(f"Missing planned bundle: {self.assets / path}")
            if version is None:
                for path in (main, *dependencies, ui):
                    version = read_unity_version(self.assets / path)
                    if version:
                        break
                if version is None:
                    raise ValueError(f"No Unity engine version in plan for {main}; specify --unity-version")

        # UnityPy's fallback is process-global. Restore this renderer's version
        # on every call so sequential batches may alternate between clients.
        self._resolved_version = configure_unity_version(
            self.assets, version=version, preferred_bundle=source
        )
        if self.kind == "portrait":
            from .main import Azurpaint
            from .portrait_roi import render_portrait_roi

            if required_paths is None and self._dependencies is None:
                self._dependencies = (
                    PaintingDependencies(self.assets, self.filter_map)
                    if self.filter_map is not None else PaintingDependencies(self.assets)
                )
            az = Azurpaint(self.assets, Path(main))
            if required_paths is None:
                dependencies = self._dependencies.get(painting)
            if dependencies:
                az.load(dependencies)
            if not az.check_dependency():
                unresolved = sorted(set(az.dependencies) - set(az.cabs))
                raise RuntimeError(
                    f"Unresolved Painting CAB dependencies for {painting}: {unresolved}"
                )
            return render_portrait_roi(az, background=bg)

        if self._renderer is None:
            if self.kind == "shipyardicon":
                from .shipyard import ShipyardIconRenderer

                self._renderer = ShipyardIconRenderer(self.assets / ui)
            else:
                from .squareicon import SquareIconRenderer

                self._renderer = SquareIconRenderer(self.assets / ui)
        return self._renderer.render(source, bg, expected_name=painting)


def render_icon(
    assets: str | Path,
    painting: str,
    kind: str,
    bg: str | Path | Image.Image,
    *,
    unity_version: str | None = None,
    filter_map=None,
    required_paths: Iterable[str] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """One-shot image renderer; reuse ``IconRenderer`` in batch pipelines."""
    return IconRenderer(assets, kind, unity_version=unity_version, filter_map=filter_map).render(
        painting, bg, required_paths=required_paths
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a prefab-aligned icon ROI PNG")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--painting", required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--bg", type=Path, required=True,
                        help="Exact rarity background PNG selected by the caller")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unity-version", help="Fallback Unity version, e.g. 2022.3.51f1 (auto-detected if omitted)")
    parser.add_argument("--filter-map", type=Path, help="Converted painting_filte_map.json for portrait textures")
    args = parser.parse_args()

    try:
        image, _ = render_icon(
            args.assets, args.painting, args.kind, args.bg,
            unity_version=args.unity_version, filter_map=args.filter_map,
        )
    except MissingIconAsset as error:
        print(f"SKIP: {error}", file=sys.stderr)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.painting}.png"
    image.save(output)
    print(output)


if __name__ == "__main__":
    main()
