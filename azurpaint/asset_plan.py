"""Plan the AssetBundles consumed by Azurpaint icon renderers."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .asset_dependencies import configure_unity_version

UI_BUNDLES = {
    "portrait": "ui/formationui_atlas",
    "shipyardicon": "template/shipcardtpl",
    "squareicon": "ui/levelfleetselectview",
}
KINDS = tuple(UI_BUNDLES)

SCENE_BUNDLES = {
    "portrait": ("ui/formationui", "ui/commonui_atlas", "commonbg/formation_bg"),
    "shipyardicon": ("commonbg/dockyard_bg",),
    "squareicon": (),
}


def native_rarity_bundle(kind: str, rarity_key: str) -> tuple[str, str]:
    """Return the logical Bundle and Sprite names used by the chosen UI."""
    if kind not in KINDS:
        raise ValueError(f"Unknown icon kind: {kind!r}")
    if not isinstance(rarity_key, str) or re.fullmatch(r"[1-9][0-9]*(?:_[01])?", rarity_key) is None:
        raise ValueError(f"Invalid native rarity key: {rarity_key!r}")
    if kind == "squareicon":
        return "weaponframes", "bg" + rarity_key
    name = "star_level_card_" + rarity_key
    return "bg/" + name, name


def native_icon_paths(kind: str, rarity_key: str) -> tuple[str, ...]:
    """Return the shared, source-local inputs to native scene rendering."""
    rarity_bundle, _ = native_rarity_bundle(kind, rarity_key)
    return (UI_BUNDLES[kind], *SCENE_BUNDLES[kind], rarity_bundle)


def painting_face_candidates(skin: str, *, force: bool = True) -> tuple[str, ...]:
    """Match the prefab name first, then try each shorter variant name."""
    paths = [f"paintingface/{skin}"]
    while force and "_" in skin:
        skin = skin.rsplit("_", 1)[0]
        paths.append(f"paintingface/{skin}")
    return tuple(paths)


def icon_candidates(skin: str, kind: str) -> tuple[str, ...]:
    """Return candidate main paths. The caller chooses those the client supplies."""
    if kind not in UI_BUNDLES:
        raise ValueError(f"Unknown icon kind {kind!r}; expected one of {KINDS}")
    skin = skin.lower()
    if not skin or skin in (".", "..") or ":" in skin or "/" in skin or '\\' in skin:
        raise ValueError(f"Invalid skin name {skin!r}")
    if kind != "portrait":
        return (f"{kind}/{skin}",)
    main = f"painting/{skin}"
    return (main,) if skin.endswith("_n") else (main, main + "_n")


def _validate_main(kind: str, main: str) -> None:
    if main != icon_candidates(main.rsplit("/", 1)[-1], kind)[0]:
        raise ValueError(f"Invalid main bundle {main!r} for {kind}")


def normalize_painting_path(value: str) -> str:
    path = value.replace('\\', "/").lower()
    return "painting/" + path.split("/painting/", 1)[1] if "/painting/" in path else path


def _filter_groups(source: str | Path | dict | None) -> dict[str, tuple[str, ...]]:
    if source is None:
        return {}
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8") as stream:
            source = json.load(stream)
    if not isinstance(source, dict):
        raise TypeError("painting_filte_map must be an object")
    result = {}
    for key, entry in source.items():
        rows = entry.get("res_list") if isinstance(entry, dict) else entry
        if not isinstance(rows, (list, tuple)) or not all(isinstance(row, str) for row in rows):
            raise TypeError(f"painting_filte_map[{key!r}] needs a string res_list")
        result[str(key).lower()] = tuple(dict.fromkeys(normalize_painting_path(row) for row in rows))
    return result


# Shared bundles may be required for rendering, but cannot identify a skin
# when connecting unmapped textures through the Lua filter map.
SHARED_FILTER_EXCLUSIONS = {
    "painting/mat_v1f1",
    "painting/mat",
    "custom_builtin",
    "ui/commonui_atlas",
    "shader",
    "painting/touming_tex",
}


@dataclass
class ClientAssetIndex:
    """Bundle dependencies and Lua texture associations for one game client."""

    dependent: dict[str, set[str]]
    manifest_dependencies: dict[str, set[str]]
    linker: dict[str, set[str]]
    filter_groups: tuple[tuple[str, ...], ...]
    unmapped_textures: tuple[str, ...]
    fallback_paths: frozenset[str]

    @classmethod
    def from_files(
        cls, dependencies_path: str | Path, filter_map: str | Path | dict | None = None,
        *, unity_version: str | None = None,
    ) -> ClientAssetIndex:
        """Load a client bundle and an optional converted painting_filte_map."""
        bundle = Path(dependencies_path)
        if not bundle.is_file():
            raise FileNotFoundError(f"Missing Painting dependency manifest: {bundle}")
        configure_unity_version(bundle.parent, version=unity_version, preferred_bundle=bundle)
        return cls._from_configured_bundle(bundle, filter_map)

    @staticmethod
    def _from_configured_bundle(bundle: Path, filter_map=None) -> ClientAssetIndex:
        import UnityPy

        if not bundle.is_file():
            raise FileNotFoundError(f"Missing Painting dependency manifest: {bundle}")
        environment = UnityPy.load(str(bundle))
        obj = next((o for o in environment.objects if o.type.name == "MonoBehaviour"), None)
        if obj is None:
            raise ValueError(f"MonoBehaviour not found in {bundle}")
        return _build_index(obj.parse_as_dict(), _filter_groups(filter_map))

    def plan(
        self, kind: str, main_path: str, *, has_asset: Callable[[str], bool] | None = None,
        face_bundle: str | None = None, infer_face: bool = True,
    ) -> tuple[str, ...]:
        """Return the main bundle, its required inputs, and the UI prefab."""
        _validate_main(kind, main_path)
        shared = UI_BUNDLES[kind]
        if kind != "portrait":
            return (main_path, shared)
        deps = self.painting_resources(
            main_path, has_asset=has_asset, face_bundle=face_bundle, infer_face=infer_face,
        ) - {main_path, shared}
        return (main_path, *sorted(deps), shared)

    def painting_resources(
        self, painting_path: str, *, has_asset: Callable[[str], bool] | None = None,
        face_bundle: str | None = None, infer_face: bool = True,
    ) -> set[str]:
        """Resolve a Painting variant, including textures linked through the Lua table."""
        painting_path = normalize_painting_path(painting_path)
        if painting_path not in self.linker:
            # Conservative last resort for a main prefab present in the CDN but
            # missing from the Unity dependencies table. This is observable via
            # fallback_paths and must not be used for the usual case.
            groups = [group for group in self.filter_groups if painting_path in group]
            if not groups and painting_path not in self.manifest_dependencies:
                raise KeyError(f"{painting_path} is not present in the Painting dependency map")
            resources = {painting_path}.union(*groups)
        else:
            resources = {painting_path}
            for prefab in self.linker[painting_path]:
                resources.update(self.dependent.get(prefab, {prefab}))

        if face_bundle is not None:
            resources.add(face_bundle)
        resources = self._dependency_closure(resources)
        if infer_face and not any(path.startswith("paintingface/") for path in resources):
            available = self.manifest_dependencies.__contains__ if has_asset is None else has_asset
            skin = painting_path.removeprefix("painting/")
            for face in painting_face_candidates(skin):
                if available(face):
                    resources.update(self._dependency_closure({face}))
                    break
        return resources

    def _dependency_closure(self, resources: set[str]) -> set[str]:
        # The renderer checks each declared CAB. Walk dependency edges in their
        # original direction, including edges on shared materials and textures.
        pending = list(resources)
        while pending:
            added = self.manifest_dependencies.get(pending.pop(), set()) - resources
            resources.update(added)
            pending.extend(added)
        return resources


def _build_index(
    data: dict[str, Any],
    painting_filter_map: dict[str, tuple[str, ...]],
) -> ClientAssetIndex:
    keys = data.get("m_Keys")
    values = data.get("m_Values")
    if not isinstance(keys, list) or not isinstance(values, list):
        raise TypeError("dependencies MonoBehaviour must contain m_Keys and m_Values lists")

    key_set = {str(key) for key in keys}
    res_to_groups: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for res_list in painting_filter_map.values():
        for resource in res_list:
            res_to_groups[resource].append(res_list)

    painting_values: dict[str, list[str]] = defaultdict(list)
    manifest_dependencies: dict[str, set[str]] = defaultdict(set)
    for value in values:
        if not isinstance(value, dict):
            raise TypeError("dependencies m_Values entries must be objects")
        raw_name = value.get("m_FileName")
        dependencies = value.get("m_Dependencies")
        if not isinstance(raw_name, str) or not isinstance(dependencies, list):
            raise TypeError("dependencies entries require m_FileName and m_Dependencies")
        source = "/" + raw_name.replace("\\", "/").lower().lstrip("/")
        relative = source.rsplit("/assetbundles/", 1)[-1].lstrip("/").removeprefix("android/")
        name = normalize_painting_path(relative)
        if not all(isinstance(dep, str) for dep in dependencies):
            raise TypeError(f"dependencies entry {name} contains non-string dependency")
        manifest_dependencies[name].update(
            normalize_painting_path(dep) for dep in dependencies
            if not dep.lower().startswith("artresource")
        )
        if name.startswith("painting/"):
            painting_values[name].extend(dependencies)

    dependent: dict[str, set[str]] = defaultdict(set)
    linker: dict[str, set[str]] = defaultdict(set)

    for name, dependencies in painting_values.items():
        if not dependencies or name.endswith("_tex") or name in SHARED_FILTER_EXCLUSIONS:
            continue

        dependent[name].add(name)
        linker[name].add(name)
        for dependency in dependencies:
            if dependency not in key_set:
                raise ValueError(f"dependencies m_Keys doesn't contain {dependency!r} (referenced by {name})")

            dependency_path = normalize_painting_path(dependency)
            if dependency_path in SHARED_FILTER_EXCLUSIONS or dependency_path.startswith("artresource"):
                continue

            linker[dependency_path].add(name)
            dependent[name].add(dependency_path)

    unmapped_textures = []
    unlinked_names = set(painting_values) - set(linker) - set(dependent)
    for name in sorted(unlinked_names):
        if not name.endswith("_tex"):
            continue

        prefab_list: set[str] = set()
        groups = res_to_groups.get(name)
        if groups:
            for res_list in groups:
                for dependency in res_list:
                    if dependency in SHARED_FILTER_EXCLUSIONS or dependency not in linker:
                        continue
                    prefab_list.update(linker[dependency])
        else:
            unmapped_textures.append(name)

        for prefab in prefab_list:
            dependent[prefab].add(name)
        linker[name] = prefab_list

    group_paths = {path for group in painting_filter_map.values() for path in group}
    return ClientAssetIndex(
        dependent=dict(dependent),
        manifest_dependencies=dict(manifest_dependencies),
        linker=dict(linker),
        filter_groups=tuple(painting_filter_map.values()),
        unmapped_textures=tuple(unmapped_textures),
        fallback_paths=frozenset(group_paths - linker.keys()),
    )
