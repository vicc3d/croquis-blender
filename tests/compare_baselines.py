"""Compare current CPU fixture images with the frozen e4169f5 PNG references."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--current-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=("colour_marker", "watercolour", "hatched"), action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = args.case or ("colour_marker", "watercolour", "hatched")
    results = {"scope": "frozen_cpu_baseline_only", "source_commit": "e4169f502bbdff1536ca54c0c9cb2f589bee5968",
               "cases": {}, "status": "passed"}
    for case in cases:
        name = f"blender-{case}.png"
        expected_path = args.baseline_dir / name
        actual_path = args.current_dir / name
        if not expected_path.is_file() or not actual_path.is_file():
            results["cases"][case] = {"status": "failed", "error": "reference or current image missing"}
            results["status"] = "failed"
            continue
        expected = np.asarray(Image.open(expected_path).convert("RGBA"), dtype=np.uint8)
        actual = np.asarray(Image.open(actual_path).convert("RGBA"), dtype=np.uint8)
        if expected.shape != actual.shape:
            results["cases"][case] = {"status": "failed", "expected_shape": list(expected.shape),
                                      "actual_shape": list(actual.shape)}
            results["status"] = "failed"
            continue
        delta = np.abs(expected.astype(np.int16) - actual.astype(np.int16)).astype(np.uint8)
        pixels_changed = int(np.any(delta != 0, axis=2).sum())
        mae = float(delta[:, :, :3].mean() / 255.0)
        ssim = float(structural_similarity(expected[:, :, :3], actual[:, :, :3],
                                           channel_axis=2, data_range=255))
        results["cases"][case] = {"status": "passed" if pixels_changed == 0 else "failed",
                                  "resolution": [int(expected.shape[1]), int(expected.shape[0])],
                                  "changed_pixels": pixels_changed,
                                  "mean_absolute_error_rgb": mae,
                                  "max_absolute_error": int(delta.max()), "ssim_rgb": ssim,
                                  "comparison": "pixel-exact"}
        if pixels_changed:
            Image.fromarray(np.minimum(delta.astype(np.uint16) * 4, 255).astype(np.uint8), "RGBA").save(
                args.out / f"diff-amplified-{case}.png")
            results["status"] = "failed"
    (args.out / "baseline-comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0 if results["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
