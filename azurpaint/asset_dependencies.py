"""Bundle loading context and official Painting dependency metadata.

The game supplies a ``dependencies`` Bundle whose MonoBehaviour records a
``m_FileName -> m_Dependencies`` map. It is preferable to guessing dependency
names by enumerating sibling Painting files.
"""
from __future__ import annotations

import re
from pathlib import Path

_UNITY_VERSION = re.compile(rb"^20\d\d\.\d+\.\d+[abfp]\d+$")


def read_unity_version(bundle: str | Path) -> str | None:
    """Read the UnityFS engine version without parsing the asset objects."""
    with Path(bundle).open("rb") as file:
        header = file.read(128)
    if not header.startswith(b"UnityFS\0"):
        return None
    # UnityFS signature, 32-bit format version, player version and engine version.
    fields = header[12:].split(b"\0", 2)
    if len(fields) < 2:
        return None
    version = fields[1]
    if not _UNITY_VERSION.fullmatch(version):
        return None
    return version.decode("ascii")


def configure_unity_version(
    assets: str | Path,
    *,
    version: str | None = None,
    preferred_bundle: str | Path | None = None,
) -> str:
    """Configure UnityPy's fallback once before opening any Bundle.

    The fallback is only used for files whose Unity version is missing/0.0.0.
    UnityPy's setting is process-global: use separate processes for concurrent
    client/server roots requiring different versions.
    """
    if version is None:
        root = Path(assets)
        preferred = Path(preferred_bundle) if preferred_bundle is not None else None
        for candidate in (preferred, root / "dependencies"):
            if candidate is not None and candidate.is_file():
                version = read_unity_version(candidate)
                if version:
                    break
        if version is None:
            for folder in ("painting", "template", "ui", "shipyardicon", "squareicon"):
                directory = root / folder
                if not directory.is_dir():
                    continue
                for candidate in directory.iterdir():
                    if not candidate.is_file():
                        continue
                    version = read_unity_version(candidate)
                    if version:
                        break
                if version:
                    break
    if version is None:
        raise ValueError(
            f"Cannot infer the Unity version from {assets}; "
            "specify --unity-version for this client"
        )
    if not re.fullmatch(r"20\d\d\.\d+\.\d+[abfp]\d+", version):
        raise ValueError(f"Invalid Unity engine version: {version!r}")

    from UnityPy import config

    config.FALLBACK_UNITY_VERSION = version
    return version


class PaintingDependencies:
    """Exact dependency lookup from AssetBundles/dependencies."""

    def __init__(self, assets: str | Path):
        self.assets = Path(assets)
        bundle = self.assets / "dependencies"
        if not bundle.is_file():
            raise FileNotFoundError(
                f"Missing Painting dependency manifest: {bundle}"
            )
        import UnityPy

        env = UnityPy.load(str(bundle))
        obj = next((obj for obj in env.objects if obj.type.name == "MonoBehaviour"), None)
        if obj is None:
            raise ValueError(f"MonoBehaviour not found in {bundle}")
        data = obj.parse_as_dict()
        keys = set(data["m_Keys"])
        self.mapping: dict[str, tuple[str, ...]] = {}
        for entry in data["m_Values"]:
            source = str(entry["m_FileName"]).replace("\\", "/")
            if "/painting/" in source:
                source = "painting/" + source.split("/painting/", 1)[1]
            if not source.startswith("painting/"):
                continue
            deps = tuple(entry["m_Dependencies"])
            for dependency in deps:
                if dependency not in keys:
                    raise ValueError(f"Dependency {dependency!r} absent from manifest keys")
            self.mapping[source] = tuple(
                dep for dep in deps if not dep.startswith("artresource")
            )

    def get(self, painting: str) -> tuple[str, ...]:
        """Return paths for an exact Painting resource key (possibly empty)."""
        return self.mapping.get(f"painting/{painting}", ())
