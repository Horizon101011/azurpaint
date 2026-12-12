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
    """Compatibility interface for standalone Painting callers."""

    def __init__(self, assets: str | Path, filter_map=None):
        from .asset_plan import ClientAssetIndex

        self.assets = Path(assets)
        self._index = ClientAssetIndex._from_configured_bundle(self.assets / "dependencies", filter_map)

    @property
    def mapping(self) -> dict[str, tuple[str, ...]]:
        return {
            path: self.get(path.removeprefix("painting/"))
            for path in self._index.manifest_dependencies if path.startswith("painting/")
        }

    def get(self, painting: str, *, face_bundle: str | None = None, infer_face: bool = True) -> tuple[str, ...]:
        path = f"painting/{painting}".lower()
        try:
            resources = self._index.painting_resources(
                path, has_asset=lambda candidate: (self.assets / candidate).is_file(),
                face_bundle=face_bundle, infer_face=infer_face,
            )
        except KeyError:
            return ()
        return tuple(sorted(resources - {path}))
