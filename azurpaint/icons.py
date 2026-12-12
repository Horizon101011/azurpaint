"""Generate standardized RGB icon ROIs from original Unity AssetBundles.

The caller selects the rarity and owns subsequent masking or perceptual hashing.
Native rendering reads the background Bundles used by the client. Standalone
callers can also supply their own background image.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image

from .asset_dependencies import PaintingDependencies, configure_unity_version, read_unity_version
from .asset_plan import KINDS, UI_BUNDLES, icon_candidates, native_icon_paths, native_rarity_bundle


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
        self._formation_backdrop: Image.Image | None = None
        self._rarity_sprites: dict[str, Image.Image] = {}
        self._scene_cabs: dict[str, set[str]] = {}

    def _portrait_rarity_sprite(self, bundle: str, name: str) -> Image.Image:
        if bundle not in self._rarity_sprites:
            import UnityPy

            from .classes.MeshImage import sprite_ui_image

            env = UnityPy.load(str(self.assets / bundle))
            sprites = [obj for obj in env.objects if obj.type.name == "Sprite" and obj.peek_name() == name]
            if len(sprites) != 1:
                raise ValueError(f"Expected one Sprite {name!r} in {bundle}, found {len(sprites)}")
            self._rarity_sprites[bundle] = sprite_ui_image(sprites[0].parse_as_object())
        return self._rarity_sprites[bundle]

    def render(
        self, painting: str, bg: str | Path | Image.Image | None = None, *,
        required_paths: Iterable[str] | None = None, rarity_key: str | None = None,
        expression: str | None = None, face_bundle: str | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        """Render a skin variant, optionally using a complete preselected bundle plan."""
        main = icon_candidates(painting, self.kind)[0]
        source = self.assets / main
        if not source.is_file():
            raise MissingIconAsset(f"Missing {self.kind} skin asset: {source}")

        ui = UI_BUNDLES[self.kind]
        native = rarity_key is not None
        if (bg is None) != native:
            raise ValueError("Supply exactly one of a background image or a native rarity key")
        if (expression or face_bundle) and (self.kind != "portrait" or not native):
            raise ValueError("A selected expression requires native Portrait rendering")
        shared = native_icon_paths(self.kind, rarity_key) if native else (ui,)
        if expression:
            expected_face = "paintingface/" + painting.lower().removesuffix("_n")
            if face_bundle is not None and face_bundle != expected_face:
                raise ValueError(f"Expected expression bundle {expected_face!r}, got {face_bundle!r}")
            face_bundle = expected_face
        elif face_bundle is not None:
            raise ValueError("An expression bundle requires a default expression")
        version = self._resolved_version or self.unity_version
        dependencies = ()
        if required_paths is not None:
            paths = tuple(dict.fromkeys(required_paths))
            mandatory = {main, *shared}
            if face_bundle:
                mandatory.add(face_bundle)
            omitted = mandatory - set(paths)
            if omitted:
                raise ValueError(f"Plan for {main} must include {sorted(omitted)}")
            dependencies = tuple(path for path in paths if path not in (main, *shared))
            if self.kind != "portrait" and dependencies:
                raise ValueError(f"Unexpected bundles in {self.kind} plan: {dependencies}")
            for path in paths:
                if (any(part in ("", ".", "..") for part in path.split("/"))
                        or "\\" in path or ":" in path):
                    raise ValueError(f"Invalid relative bundle path: {path!r}")
                if not (self.assets / path).is_file():
                    raise FileNotFoundError(f"Missing planned bundle: {self.assets / path}")
            if version is None:
                for path in (main, *dependencies, *shared):
                    version = read_unity_version(self.assets / path)
                    if version:
                        break
                if version is None:
                    raise ValueError(f"No Unity engine version in plan for {main}; specify --unity-version")
        elif native:
            for path in (*shared, *((face_bundle,) if face_bundle else ())):
                if not (self.assets / path).is_file():
                    raise FileNotFoundError(f"Missing native render bundle: {self.assets / path}")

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
            if native:
                az = Azurpaint(self.assets, Path(main), default_expression=expression)
            else:
                az = Azurpaint(self.assets, Path(main))
            if required_paths is None:
                dependencies = (
                    self._dependencies.get(painting, face_bundle=face_bundle, infer_face=False)
                    if native else self._dependencies.get(painting)
                )
            if face_bundle:
                dependencies = (*[path for path in dependencies if path != face_bundle], face_bundle)
            if dependencies:
                az.load(dependencies)
            if not az.check_dependency():
                unresolved = set(az.dependencies) - set(az.cabs)
                if native:
                    # A scene bundle can also provide a serialized reference of the Painting.
                    for path in shared:
                        if path not in self._scene_cabs:
                            self._scene_cabs[path] = set(az.reader.get_cabs(self.assets / path))
                        if not unresolved.isdisjoint(self._scene_cabs[path]):
                            az.load(path)
                            unresolved.difference_update(az.cabs)
                            if not unresolved:
                                break
                if unresolved:
                    raise RuntimeError(
                        f"Unresolved Painting CAB dependencies for {painting}: {sorted(unresolved)}"
                    )
            if not native:
                return render_portrait_roi(az, background=bg)
            from .portrait_roi import load_formation_backdrop

            if self._formation_backdrop is None:
                self._formation_backdrop = load_formation_backdrop(self.assets)
            bundle, sprite = native_rarity_bundle(self.kind, rarity_key)
            return render_portrait_roi(
                az, background=self._portrait_rarity_sprite(bundle, sprite),
                formation_backdrop=self._formation_backdrop,
            )

        if self._renderer is None:
            if self.kind == "shipyardicon":
                from .shipyard import ShipyardIconRenderer

                self._renderer = ShipyardIconRenderer(self.assets / ui)
            else:
                from .squareicon import SquareIconRenderer

                self._renderer = SquareIconRenderer(self.assets / ui)
        if not native:
            return self._renderer.render(source, bg, expected_name=painting)
        bundle, sprite = native_rarity_bundle(self.kind, rarity_key)
        backdrop = self.assets / "commonbg/dockyard_bg" if self.kind == "shipyardicon" else None
        return self._renderer.render_native(
            source, self.assets / bundle, expected_name=painting, background_name=sprite,
            backdrop_bundle=backdrop,
        )


def render_icon(
    assets: str | Path,
    painting: str,
    kind: str,
    bg: str | Path | Image.Image | None = None,
    *,
    unity_version: str | None = None,
    filter_map=None,
    required_paths: Iterable[str] | None = None,
    rarity_key: str | None = None,
    expression: str | None = None,
    face_bundle: str | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """One-shot image renderer; reuse ``IconRenderer`` in batch pipelines."""
    return IconRenderer(assets, kind, unity_version=unity_version, filter_map=filter_map).render(
        painting, bg, required_paths=required_paths, rarity_key=rarity_key,
        expression=expression, face_bundle=face_bundle,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a prefab-aligned icon ROI PNG")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--painting", required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    background = parser.add_mutually_exclusive_group(required=True)
    background.add_argument("--bg", type=Path, help="Rarity background image selected by the caller")
    background.add_argument("--rarity-key", help="Native rarity key such as 4_0 or 4_1")
    parser.add_argument("--expression", help="The client's default Portrait expression Sprite, when present")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unity-version", help="Fallback Unity version, e.g. 2022.3.51f1 (auto-detected if omitted)")
    parser.add_argument("--filter-map", type=Path, help="Converted painting_filte_map.json for portrait textures")
    args = parser.parse_args()

    try:
        image, _ = render_icon(
            args.assets, args.painting, args.kind, args.bg,
            unity_version=args.unity_version, filter_map=args.filter_map,
            rarity_key=args.rarity_key, expression=args.expression,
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
