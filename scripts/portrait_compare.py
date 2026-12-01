"""Compare the ROI portrait renderer to the full-canvas reference renderer.

Usage:
  python -m scripts.portrait_compare --assets /AssetBundles \
    --painting wuzang_h --bg bg/shipyardicon/6.png \
    --output-dir /root/output/portrait-compare

This diagnostic script can be deleted together with ``azurpaint.portrait``
after full-canvas parity validation. Production rendering does not import it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from azurpaint import Azurpaint
from azurpaint.asset_dependencies import PaintingDependencies, configure_unity_version
from azurpaint.portrait import render_portrait
from azurpaint.portrait_roi import render_portrait_roi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--painting", required=True)
    parser.add_argument("--bg", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unity-version")
    args = parser.parse_args()

    source = args.assets / "painting" / args.painting
    if not source.is_file():
        raise FileNotFoundError(source)
    configure_unity_version(args.assets, version=args.unity_version, preferred_bundle=source)
    az = Azurpaint(args.assets, Path("painting") / args.painting)
    dependencies = PaintingDependencies(args.assets).get(args.painting)
    if dependencies:
        az.load(dependencies)
    if not az.check_dependency():
        raise RuntimeError(f"Incomplete Painting dependencies: {args.painting}")

    roi, _ = render_portrait_roi(az, background=args.bg)
    full, _ = render_portrait(az, background=args.bg)
    a = np.asarray(roi, dtype=np.int16)
    b = np.asarray(full, dtype=np.int16)
    diff = np.abs(a - b)
    summary = {
        "size": list(roi.size),
        "pixel_identical": bool(np.array_equal(a, b)),
        "changed_channels": int(np.count_nonzero(diff)),
        "total_channels": int(diff.size),
        "max_channel_difference": int(diff.max()),
        "mean_channel_difference": float(diff.mean()),
    }
    summary["within_interpolation_tolerance"] = (
        summary["max_channel_difference"] <= 1
        and summary["changed_channels"] / summary["total_channels"] <= 0.005
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    roi.save(args.output_dir / f"{args.painting}_roi.png")
    full.save(args.output_dir / f"{args.painting}_full.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
