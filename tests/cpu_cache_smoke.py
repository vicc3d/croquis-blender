"""CPU-only differential smoke for bounded render caches and depth-only maps."""
import gc
import json
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender.core import marker, visibility
from croquis_blender.rendering.cpu import CpuRenderer

out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
report = {"status": "failed", "suite": "cpu_cache"}
renderer = CpuRenderer()
try:
    tris = np.array([
        [[-0.7, -0.6, 0.0], [0.8, -0.5, 0.2], [-0.1, 0.9, -0.1]],
        [[-0.2, -0.3, 0.5], [0.5, -0.2, 0.5], [0.1, 0.6, 0.5]],
    ], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    full_depth, full_index = visibility.depth_buffer(tris, matrix, 48, 37, False)
    depth_only, no_index = visibility.depth_buffer(
        tris, matrix, 48, 37, False, include_index=False)
    if no_index is not None or not np.array_equal(depth_only, full_depth):
        raise AssertionError("depth-only raster differs from the indexed reference")
    if full_index is None:
        raise AssertionError("indexed reference did not return triangle IDs")

    geometry_key = (object(), (b"stable-geometry-signature",))
    first, first_ids, first_metrics = renderer._get_shadow_depth(
        geometry_key, tris, matrix, 48, 37, False)
    second, second_ids, second_metrics = renderer._get_shadow_depth(
        geometry_key, tris, matrix, 48, 37, False)
    if first_ids is not None or second_ids is not None:
        raise AssertionError("shadow depth cache should not allocate triangle IDs")
    if first_metrics["cache_hit"] or not second_metrics["cache_hit"]:
        raise AssertionError("stable shadow depth key did not produce one cache hit")
    if first is not second or not np.array_equal(first, depth_only):
        raise AssertionError("cached shadow depth differs from the reference")

    paper_first = renderer._paper("white", 19, 17, "")
    paper_second = renderer._paper("white", 19, 17, "")
    if not renderer._paper_cache_hit or paper_first is paper_second:
        raise AssertionError("paper cache must hit while returning caller-owned arrays")
    if not np.array_equal(paper_first, paper_second):
        raise AssertionError("cached built-in paper changed its deterministic pixels")
    paper_first[0, 0, 0] = -1.0
    paper_third = renderer._paper("white", 19, 17, "")
    if paper_third[0, 0, 0] < 0:
        raise AssertionError("a caller mutation leaked into the cached paper")

    noise_a = marker._noise((17, 19), 3.125, 881)
    noise_b = marker._noise((17, 19), 3.125, 881)
    if noise_a is not noise_b or noise_a.flags.writeable:
        raise AssertionError("seeded noise was not reused as an immutable array")
    report.update(status="passed", blender=bpy.app.version_string,
                  depth_only_matches=True, shadow_depth_cache_hit=True,
                  paper_cache_hit=True, seeded_noise_cache_hit=True)
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    renderer.close()
    gc.collect()
    (out / "cpu-cache-smoke.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_CPU_CACHE_RESULT=" + json.dumps(report), flush=True)
sys.exit(0 if report["status"] == "passed" else 1)
