"""GPU visible-run compaction against the exact sampled-edge CPU contract."""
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
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
result = {"status": "failed", "suite": "gpu_visibility_runs",
          "scope": "visibility_gap_repair_and_stable_run_endpoint_compaction",
          "backend_requested": os.getenv("CROQUIS_GPU_BACKEND"), "cases": {}}
visibility_pass = None
try:
    import gpu
    gpu.init()
    result["backend_effective"] = str(gpu.platform.backend_type_get()).lower()
    result["gpu"] = str(gpu.platform.vendor_get()) + " / " + str(gpu.platform.renderer_get())
    requested = result["backend_requested"]
    if requested and requested.lower() != result["backend_effective"]:
        raise RuntimeError(f"requested {requested}, got {result['backend_effective']}")

    from croquis_blender.core import visibility
    from croquis_blender.rendering.gpu.visibility import GpuVisibilityPass

    visibility_pass = GpuVisibilityPass()
    width, height = 61, 47
    zbuf = np.full((height, width), -np.inf, dtype=np.float64)
    zbuf[5:35, 8:25] = 2.7
    zbuf[12:42, 29:51] = 1.6
    zbuf[20:27, 15:45] = 3.8
    counts = np.array([103, 129, 97, 144, 111], dtype=np.int64)
    ax = np.array([2.0, 3.0, 5.0, 48.0, -4.0])
    ay = np.array([8.0, 15.0, 40.0, 44.0, 4.0])
    bx = np.array([54.0, 57.0, 54.0, 8.0, 58.0])
    by = np.array([39.0, 42.0, 3.0, 7.0, 40.0])
    aq = np.array([1.0, 3.2, 2.0, 1.0, 2.1])
    bq = np.array([3.0, 1.0, 3.4, 3.1, 1.0])
    pad = np.pad(zbuf, 1, mode="constant", constant_values=-np.inf)
    far3 = np.full_like(zbuf, np.inf)
    for dy in range(3):
        for dx in range(3):
            np.minimum(far3, pad[dy:dy + height, dx:dx + width], out=far3)

    for perspective in (False, True):
        gpu_piece = visibility._visible_pieces(
            ax, ay, aq, bx, by, bq, counts, far3, width, height, perspective,
            sample_visibility=visibility_pass, zbuf=zbuf)
        cpu_piece = visibility._visible_pieces(
            ax, ay, aq, bx, by, bq, counts, far3, width, height, perspective,
            sample_visibility=None, zbuf=zbuf)
        if not all(np.array_equal(a, b) for a, b in zip(gpu_piece, cpu_piece)):
            for name, actual, expected in zip(("segments", "midpoints"), gpu_piece, cpu_piece):
                if not np.array_equal(actual, expected):
                    raise AssertionError(
                        f"{name} mismatch perspective={perspective}: "
                        f"actual={actual[:8].tolist()}, expected={expected[:8].tolist()}")
        result["cases"]["perspective" if perspective else "orthographic"] = {
            "status": "passed", "samples": int(counts.sum()),
            "segments": int(len(gpu_piece[0])), "segments_and_midpoints_exact": True,
        }

    class FailedRunPass:
        def visible_runs(self, *args):
            return None

        def __call__(self, *args):
            raise AssertionError("CPU run fallback must not call the GPU flag pass")

    fallback = visibility._visible_pieces(
        ax[:2], ay[:2], aq[:2], bx[:2], by[:2], bq[:2], counts[:2],
        far3, width, height, False, sample_visibility=FailedRunPass(), zbuf=zbuf)
    expected_fallback = visibility._visible_pieces(
        ax[:2], ay[:2], aq[:2], bx[:2], by[:2], bq[:2], counts[:2],
        far3, width, height, False, sample_visibility=None, zbuf=zbuf)
    if not all(np.array_equal(a, b) for a, b in zip(fallback, expected_fallback)):
        raise AssertionError("failed GPU run pass did not use exact CPU fallback")
    result["cases"]["cpu_fallback"] = {"status": "passed", "exact": True}
    if visibility_pass.run_dispatches != 2:
        raise AssertionError(
            f"expected two exercised GPU run dispatches, got {visibility_pass.run_dispatches}")
    if visibility_pass.run_fallbacks:
        raise AssertionError(
            f"GPU run compaction fell back {visibility_pass.run_fallbacks} times")
    result.update({"status": "passed", "diagnostics": {
        "visibility_dispatches": visibility_pass.dispatches,
        "run_dispatches": visibility_pass.run_dispatches,
        "upload_bytes": visibility_pass.upload_bytes,
        "readback_bytes": visibility_pass.readback_bytes,
        "run_fallbacks": visibility_pass.run_fallbacks,
        "run_last_ms": visibility_pass.run_last_ms,
        "gpu_path_exercised": visibility_pass.run_dispatches > 0,
    }})
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    if visibility_pass:
        visibility_pass.close()
    gc.collect()
    (out / "gpu-visibility-runs-smoke.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_VISIBILITY_RUNS_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
