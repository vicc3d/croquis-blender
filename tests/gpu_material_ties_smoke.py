"""Classify when overlapping materials need exact CPU triangle IDs.

Compare the native GPU depth/ID raster with Croquis' exact CPU reference on
small, synthetic fixtures. A parity difference on a tie is reported rather
than treated as a GPU failure when the material-plane classifier requests the
intentional CPU reference ID pass.
"""
import gc
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
report = {"status": "failed", "suite": "gpu_material_ties",
          "scope": "gpu_depth_ids_against_exact_cpu_reference_for_material_ties",
          "cases": {}}
depth_pass = None


def fixture(kind):
    tri = np.asarray(((-0.78, -0.68, -0.25), (0.78, -0.68, -0.25),
                      (0.0, 0.78, -0.25)), dtype=np.float64)
    second = tri.copy()
    matrix = np.eye(4, dtype=np.float64)
    if kind == "separated_material_planes":
        second[:, 2] += 0.10
    elif kind == "near_coincident":
        second[:, 2] -= 1.0e-8
    elif kind == "distant_origin_near_coincident":
        origin = 1.0e7
        tri += origin
        second = tri.copy()
        second[:, 2] -= 1.0e-8
        matrix[:3, 3] = -origin
    elif kind == "small_scale_near_coincident":
        scale = 1.0e-5
        tri *= scale
        second = tri.copy()
        second[:, 2] -= 1.0e-13
        matrix[:3, :3] *= 1.0 / scale
    elif kind != "coincident":
        raise ValueError(f"unknown fixture: {kind}")
    return np.ascontiguousarray(np.stack((tri, second))), matrix


try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    requested = os.getenv("CROQUIS_GPU_BACKEND")
    if requested and backend != requested:
        raise RuntimeError(f"GPU backend mismatch: requested {requested}, got {backend}")

    from croquis_blender.core import visibility
    from croquis_blender.rendering.gpu.depth import GpuDepthPass
    from croquis_blender.rendering.preparation import GeometryPreparation

    width, height = 96, 72
    # Distinct material IDs with the same tone class make the ambiguity
    # decision depend on material identity, not incidental tone thresholds.
    colours = np.asarray((0, 1), dtype=np.int64)
    tones = np.asarray((0.5, 0.5), dtype=np.float64)
    depth_pass = GpuDepthPass()
    for kind in ("coincident", "near_coincident",
                 "distant_origin_near_coincident", "small_scale_near_coincident",
                 "separated_material_planes"):
        triangles, matrix = fixture(kind)
        cpu_z, cpu_ids = visibility.depth_buffer(
            triangles, matrix, width, height, persp=False)
        gpu_z, gpu_ids, metrics = depth_pass.render(
            triangles, matrix, width, height, False,
            geometry_key=("gpu-material-ties", kind, width, height))
        if metrics.get("cpu_fallback") or not str(metrics.get("projection", "")).startswith("gpu_fp64"):
            raise AssertionError(f"{kind}: expected native GPU depth/ID path, got {metrics}")

        prep = GeometryPreparation(max_bytes=2 * 1024 * 1024)
        prep.prepare(triangles, key=("material-tie", kind))
        requires_reference = prep.needs_material_resolution(
            colours, tones, material_key=("two-materials", kind))
        visible = (cpu_ids >= 0) | (gpu_ids >= 0)
        mismatch = visible & (cpu_ids != gpu_ids)
        mismatch_count = int(mismatch.sum())
        if not requires_reference and mismatch_count:
            raise AssertionError(
                f"{kind}: GPU IDs differ at {mismatch_count} pixels but the material gate did not request CPU IDs")
        if kind == "separated_material_planes" and requires_reference:
            raise AssertionError("separated material planes unexpectedly require CPU reference IDs")
        if kind != "separated_material_planes" and not requires_reference:
            raise AssertionError(f"{kind}: overlapping material tie was not classified for CPU reference IDs")

        pixel_pairs = Counter((int(cpu_ids[y, x]), int(gpu_ids[y, x]))
                              for y, x in zip(*np.nonzero(mismatch)))
        report["cases"][kind] = {
            "requires_cpu_reference_material_ids": bool(requires_reference),
            "cpu_gpu_id_mismatch_pixels": mismatch_count,
            "mismatch_pairs_cpu_then_gpu": [
                {"cpu_id": pair[0], "gpu_id": pair[1], "pixels": count}
                for pair, count in sorted(pixel_pairs.items())],
            "visible_pixels_cpu": int((cpu_ids >= 0).sum()),
            "visible_pixels_gpu": int((gpu_ids >= 0).sum()),
            "max_abs_depth_error_on_common_ids": float(
                np.max(np.abs(cpu_z[(cpu_ids == gpu_ids) & (cpu_ids >= 0)]
                              - gpu_z[(cpu_ids == gpu_ids) & (cpu_ids >= 0)]),
                       initial=0.0)),
            "projection": metrics.get("projection"),
        }
    report.update({"status": "passed", "backend": backend,
                   "resolution": [width, height],
                   "material_ids": colours.tolist(),
                   "reference": "croquis_blender.core.visibility.depth_buffer"})
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    if depth_pass:
        depth_pass.close()
    gc.collect()
    (out / "gpu-material-ties-smoke.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_MATERIAL_TIES_RESULT=" + json.dumps(report, sort_keys=True))

sys.exit(0 if report["status"] == "passed" else 1)
