"""Generate standardized RGB icon ROIs from original Unity AssetBundles.

The caller supplies the rarity background and owns subsequent masking or
perceptual hashing. Missing skin-specific Bundles are skippable; missing shared
resources and invalid Bundles are errors.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from .asset_dependencies import PaintingDependencies, configure_unity_version

KINDS = ("portrait", "shipyardicon", "squareicon")


class MissingIconAsset(FileNotFoundError):
    """The requested skin has no Bundle for this kind."""


class IconRenderer:
    def __init__(
        self, assets: str | Path, kind: str, *, unity_version: str | None = None
    ):
        if kind not in KINDS:
            raise ValueError(f"Unknown icon kind {kind!r}; expected one of {KINDS}")
        self.assets = Path(assets)
        self.kind = kind
        self.unity_version = unity_version
        self._renderer = None
        self._dependencies: PaintingDependencies | None = None
        self._resolved_version: str | None = None

    def render(
        self, painting: str, bg: str | Path | Image.Image
    ) -> tuple[Image.Image, dict[str, Any]]:
        folder = "painting" if self.kind == "portrait" else self.kind
        source = self.assets / folder / painting
        if not source.is_file():
            raise MissingIconAsset(f"Missing {self.kind} skin asset: {source}")

        if self._resolved_version is None:
            self._resolved_version = configure_unity_version(
                self.assets, version=self.unity_version, preferred_bundle=source
            )
        if self.kind == "portrait":
            from .main import Azurpaint
            from .portrait_roi import render_portrait_roi

            if self._dependencies is None:
                self._dependencies = PaintingDependencies(self.assets)
            az = Azurpaint(self.assets, Path("painting") / painting)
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

                self._renderer = ShipyardIconRenderer(
                    self.assets / "template" / "shipcardtpl"
                )
            else:
                from .squareicon import SquareIconRenderer

                self._renderer = SquareIconRenderer(
                    self.assets / "ui" / "levelfleetselectview"
                )
        return self._renderer.render(source, bg, expected_name=painting)


def render_icon(
    assets: str | Path,
    painting: str,
    kind: str,
    bg: str | Path | Image.Image,
    *,
    unity_version: str | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """One-shot image renderer; reuse ``IconRenderer`` in batch pipelines."""
    return IconRenderer(assets, kind, unity_version=unity_version).render(painting, bg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a prefab-aligned icon ROI PNG")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--painting", required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--bg", type=Path, required=True,
                        help="Exact rarity background PNG selected by the caller")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unity-version", help="Fallback Unity version, e.g. 2022.3.51f1 (auto-detected if omitted)")
    args = parser.parse_args()

    try:
        image, _ = render_icon(
            args.assets, args.painting, args.kind, args.bg,
            unity_version=args.unity_version,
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
