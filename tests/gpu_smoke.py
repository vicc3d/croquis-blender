"""Fail-closed physical GPU compute/SSBO smoke for Blender 5.3.

This suite proves actual dispatch and readback only. It is not a Croquis engine,
visual parity, viewport, or performance test.
"""
import json
import os
import sys
import time
import traceback
import gc
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
result = {"status": "failed", "suite": "gpu", "scope": "physical_compute_and_depth_id_differential_not_engine",
          "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None,
          "cpu_fallback": False, "passes": {}}

try:
    import gpu
    gpu.init()
    build_hash = bpy.app.build_hash
    if isinstance(build_hash, bytes):
        build_hash = build_hash.decode(errors="replace")
    backend = str(gpu.platform.backend_type_get()).lower()
    result.update({"blender": bpy.app.version_string, "build_hash": str(build_hash),
                   "python": __import__("sys").version, "numpy": np.__version__,
                   "backend_effective": backend,
                   "gpu_name": str(gpu.platform.vendor_get()) + " / " + str(gpu.platform.renderer_get()),
                   "compute_available": hasattr(gpu, "compute"),
                   "storage_buffer_available": hasattr(gpu.types, "GPUStorageBuf")})
    requested = result["backend_requested"]
    if requested and backend != requested:
        raise RuntimeError(f"GPU backend mismatch: requested {requested}, got {backend}")
    if not (result["compute_available"] and result["storage_buffer_available"]):
        raise RuntimeError("This Blender build lacks compute or GPUStorageBuf")

    values = np.arange(64, dtype=np.float32)
    initial = gpu.types.Buffer("FLOAT", [len(values)], values)
    storage = gpu.types.GPUStorageBuf(initial)

    def make_compute(body):
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(64)
        info.storage_buf(0, "float", "values[]", qualifiers={"READ", "WRITE"})
        info.compute_source("""
            void main() {
                uint i = gl_GlobalInvocationID.x;
                values[i] %s
            }
        """ % body)
        shader = gpu.shader.create_from_info(info)
        # storage_buf's argument is the unsized-array declaration; the binding
        # name exposed by GPUShader.storage_block is the block identifier.
        shader.storage_block("values", storage)
        return shader

    shaders = [make_compute("= values[i] * 2.0 + 1.0;"),
               make_compute("+= 3.0;")]
    start = time.perf_counter()
    for shader in shaders:
        gpu.compute.dispatch(shader, 1, 1, 1)
    # GPUStorageBuf.read() is synchronous, so this includes completion wait.
    raw = storage.read()
    # In Blender 5.3 this API returns the raw buffer bytes. np.asarray(bytes,
    # dtype=float32) would convert byte values numerically instead of decoding
    # IEEE-754 words and can produce a deceptive mismatch.
    actual = np.frombuffer(raw, dtype=np.float32).reshape(-1).copy()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    expected = values * 2.0 + 4.0
    if not np.array_equal(actual, expected):
        raise AssertionError(f"chained SSBO compute mismatch: {actual[:8]} != {expected[:8]}")
    result["passes"]["upload_dispatch_dispatch_readback"] = "passed"
    result.update({"elements": int(len(actual)),
                   "dispatches": 2, "dispatch_and_readback_ms": elapsed_ms,
                   "expected_sample": expected[:8].tolist(), "actual_sample": actual[:8].tolist()})
    # Destroy Python wrappers while Blender's GPU context is still alive. Some
    # 5.3 Vulkan builds otherwise crash during process teardown after a valid
    # dispatch, which must remain a failing process until this is resolved.
    shaders.clear()
    del shader, storage, initial
    gc.collect()

    # Exercise the product's actual indexed depth/ID raster pass, not a CPU
    # substitute. Compare two projections and clipping/overlap edge cases to
    # the frozen legacy CPU depth routine, recording full metrics.
    from croquis_blender.core.visibility import depth_buffer as cpu_depth_buffer
    from croquis_blender.rendering.gpu.depth import GpuDepthPass

    def fixture_triangles():
        # Larger pair overlaps exactly; distinct z values prove depth wins.
        near = np.array([[-0.75, -0.65, -0.45], [0.75, -0.65, -0.45], [0.0, 0.75, -0.45]])
        far = np.array([[-0.75, -0.65, 0.35], [0.75, -0.65, 0.35], [0.0, 0.75, 0.35]])
        # Crosses the OpenGL near plane, tests actual clipping.
        crossing = np.array([[-0.5, -0.5, -1.4], [0.65, -0.45, -0.2], [-0.05, 0.72, -0.2]])
        # Completely outside the near plane and should leave no fragments.
        behind = np.array([[-0.2, -0.2, -1.5], [0.2, -0.2, -1.5], [0.0, 0.2, -1.5]])
        # Simultaneously crosses near and far; clamping the GPU's far depth
        # must not alter the near-plane intersection or original q values.
        near_and_far = np.array([[-0.82, -0.35, -1.4], [0.72, -0.35, 1.5], [0.0, 0.78, -0.2]])
        return np.asarray([near, far, crossing, behind, near_and_far], dtype=np.float64)

    tris = fixture_triangles()
    size = (128, 96)
    # Identity maps a hand-authored NDC scene to clip space (orthographic).
    cases = [("orthographic_near_clip", np.eye(4), False)]
    # Positive clip w varies with z, so reciprocal-w interpolation is tested.
    perspective_mvp = np.eye(4)
    perspective_mvp[2, 2] = 0.2
    perspective_mvp[3, 2] = 1.0
    perspective_mvp[3, 3] = 3.0
    cases.append(("perspective_reciprocal_w", perspective_mvp, True))
    # A nonsymmetric affine mapping catches accidental transpose and origin
    # mistakes in the row-major CPU to column-major GLSL upload.
    translated = np.eye(4)
    translated[0, 0] = 0.82
    translated[1, 1] = 0.70
    translated[0, 3] = 0.14
    translated[1, 3] = -0.11
    cases.append(("orthographic_scaled_translated", translated, False))
    far_origin = np.array((1e7, -2e7, 3e6), np.float64)
    far_origin_mvp = translated.copy()
    far_origin_mvp[:, 3] -= translated[:, :3] @ far_origin
    cases.append(('georeferenced_small_details', far_origin_mvp, False))

    depth_pass = GpuDepthPass()
    depth_results = {}
    native_texture = None
    native_id_texture = None
    cached_projector = None
    try:
        for case_name, mvp, is_perspective in cases:
            case_tris = tris + far_origin if case_name == 'georeferenced_small_details' else tris
            cpu_z, cpu_id = cpu_depth_buffer(case_tris, mvp, size[0], size[1], is_perspective)
            depth_key = ("gpu-smoke-depth", case_name)
            gpu_z, gpu_id, metrics = depth_pass.render(
                case_tris, mvp, size[0], size[1], is_perspective, geometry_key=depth_key)
            native_texture = depth_pass.texture
            native_id_texture = depth_pass.id_texture
            if (native_id_texture is None
                    or metrics.get("triangle_id_format") != "R32UI"):
                raise AssertionError(f"{case_name}: native projector did not expose R32UI face IDs")
            cached_z, cached_id, cached_metrics = depth_pass.render(
                case_tris, mvp, size[0], size[1], is_perspective, geometry_key=depth_key)
            if (not cached_metrics.get("result_cache_hit")
                    or cached_metrics.get("readback_bytes") != 0
                    or depth_pass.texture is not native_texture
                    or depth_pass.id_texture is not native_id_texture
                    or not np.array_equal(cached_z, gpu_z)
                    or not np.array_equal(cached_id, gpu_id)):
                raise AssertionError(f"{case_name}: repeated native depth state was not reused exactly")
            if case_name == cases[0][0]:
                changed_mvp = mvp.copy()
                changed_mvp[0, 3] += 0.05
                _changed_z, _changed_id, changed_metrics = depth_pass.render(
                    case_tris, changed_mvp, size[0], size[1], is_perspective,
                    geometry_key=depth_key)
                if changed_metrics.get("result_cache_hit") or not changed_metrics.get("readback_bytes"):
                    raise AssertionError("matrix change incorrectly reused cached native depth output")
            cm, gm = cpu_id >= 0, gpu_id >= 0
            union = cm | gm
            # Mask differences are permitted only in the one-pixel boundary
            # ring, where rasterizer top-left fill rules differ legitimately.
            interior = np.zeros_like(union)
            interior[1:-1, 1:-1] = (
                union[1:-1, 1:-1] & union[:-2, 1:-1] & union[2:, 1:-1]
                & union[1:-1, :-2] & union[1:-1, 2:])
            ring = union & ~interior
            mask_delta = cm ^ gm
            if np.any(mask_delta & ~ring):
                depth_results[case_name] = {
                    "status": "failed", "coverage_iou": float((cm & gm).sum() / max(1, union.sum())),
                    "boundary_mask_delta_pixels": int(mask_delta.sum()),
                    "coverage_delta_outside_boundary": int((mask_delta & ~ring).sum()),
                    "gpu_metrics": metrics,
                }
                result["depth_cases"] = depth_results
                raise AssertionError(
                    f"{case_name}: coverage mismatch exceeds 1-pixel boundary "
                    f"({(mask_delta & ~ring).sum()} pixels outside boundary)"
                )
            common_interior = cm & gm & interior
            if np.any(common_interior):
                qerr = np.abs(cpu_z[common_interior] - gpu_z[common_interior])
                q_ok = np.isclose(cpu_z[common_interior], gpu_z[common_interior], rtol=1e-4, atol=1e-6)
                id_agreement = cpu_id[common_interior] == gpu_id[common_interior]
                id_mismatch = int((~id_agreement).sum())
            else:
                qerr = np.array([], dtype=np.float64)
                q_ok = np.array([], dtype=bool)
                id_mismatch = 0
            depth_results[case_name] = {
                "status": "passed", "coverage_iou": float((cm & gm).sum() / max(1, union.sum())),
                "boundary_mask_delta_pixels": int(mask_delta.sum()),
                "interior_pixels_compared": int(common_interior.sum()),
                "q_max_abs_error": float(qerr.max()) if qerr.size else 0.0,
                "q_threshold_failures": int((~q_ok).sum()),
                "id_mismatch_pixels": id_mismatch,
                "result_cache": {"hit": bool(cached_metrics.get("result_cache_hit")),
                                 "readback_bytes_on_hit": int(cached_metrics.get("readback_bytes", -1))},
                "gpu_metrics": metrics,
            }
            if not np.all(q_ok):
                np.savez_compressed(out / f'{case_name}-depth-failure.npz', cpu_q=cpu_z,
                                    gpu_q=gpu_z, cpu_id=cpu_id, gpu_id=gpu_id)
                if depth_pass._projector is not None:
                    depth_results[case_name]['q_coefficients_debug'] = np.frombuffer(
                        depth_pass._projector._q_planes.read(), dtype=np.float32).reshape(-1, 4).tolist()
                depth_results[case_name]['q_samples_debug'] = {
                    'cpu': cpu_z[common_interior][:10].tolist(),
                    'gpu': gpu_z[common_interior][:10].tolist()}
                depth_results[case_name]["status"] = "failed"
                result["depth_cases"] = depth_results
                raise AssertionError(
                    f"{case_name}: q error exceeds rtol=1e-4 / atol=1e-6; "
                    f"max={qerr.max():.9g}, failures={(~q_ok).sum()}"
                )
            if id_mismatch:
                depth_results[case_name]["status"] = "failed"
                result["depth_cases"] = depth_results
                raise AssertionError(f"{case_name}: triangle IDs disagree away from coplanar ties ({id_mismatch})")
        coplanar = np.repeat(tris[:1], 2, axis=0)
        cpu_coplanar_z, cpu_coplanar_id = cpu_depth_buffer(coplanar, np.eye(4), size[0], size[1], False)
        gpu_coplanar_z, gpu_coplanar_id, coplanar_metrics = depth_pass.render(
            coplanar, np.eye(4), size[0], size[1], False)
        tie_mask = (cpu_coplanar_id >= 0) & (gpu_coplanar_id >= 0)
        if not np.any(tie_mask):
            raise AssertionError("coplanar tie probe did not rasterize any interior pixels")
        if not np.allclose(cpu_coplanar_z[tie_mask], gpu_coplanar_z[tie_mask], rtol=1e-4, atol=1e-6):
            raise AssertionError("coplanar surfaces disagree in q")
        if not np.array_equal(gpu_coplanar_id[tie_mask], cpu_coplanar_id[tie_mask]):
            raise AssertionError("coplanar GPU ties must retain the first surface, matching CPU material selection")
        depth_results["coplanar_tie"] = {
            "status": "passed", "pixels": int(tie_mask.sum()),
            "cpu_ids": sorted(map(int, np.unique(cpu_coplanar_id[tie_mask]))),
            "gpu_ids": sorted(map(int, np.unique(gpu_coplanar_id[tie_mask]))),
            "gpu_metrics": coplanar_metrics,
        }
        # Separate far-plane-only probe guards the CPU/GPU clip contract.
        far_only = np.asarray([[[-0.4, -0.4, 1.5], [0.4, -0.4, 1.5], [0.0, 0.4, 1.5]]], dtype=np.float64)
        cpu_far_z, cpu_far_id = cpu_depth_buffer(far_only, np.eye(4), size[0], size[1], False)
        gpu_far_z, gpu_far_id, far_metrics = depth_pass.render(far_only, np.eye(4), size[0], size[1], False)
        cpu_far_pixels = int((cpu_far_id >= 0).sum())
        gpu_far_pixels = int((gpu_far_id >= 0).sum())
        if cpu_far_pixels == 0:
            raise AssertionError("far-plane probe fixture did not reach the CPU rasterizer")
        depth_results["far_plane_legacy_difference"] = {
            "status": "passed" if cpu_far_pixels == gpu_far_pixels else "failed",
            "cpu_pixels": cpu_far_pixels,
            "gpu_pixels": gpu_far_pixels, "gpu_metrics": far_metrics,
        }
        result["depth_cases"] = depth_results
        if cpu_far_pixels != gpu_far_pixels:
            result["parity_status"] = "failed"
            raise AssertionError(
                "far-plane CPU/GPU parity failed: legacy CPU rasterizes beyond the far clip "
                f"({cpu_far_pixels} pixels), GPU clips it ({gpu_far_pixels} pixels)"
            )
        cache_key = ("resident-camera", *size)
        lazy_args = (far_only, np.eye(4), size[0], size[1], False)
        for expect_hit in (False, True):
            z, ids, metrics = depth_pass.render(*lazy_args, geometry_key=cache_key,
                                                readback=False, readback_depth=False)
            if (z is not None or ids is not None or metrics["readback_bytes"]
                    or metrics["result_cache_hit"] != expect_hit):
                raise AssertionError("resident camera cache unexpectedly rasterized or read back again")
        lazy_metrics = {}
        resolved_ids = depth_pass.read_ids(lazy_metrics)
        if (not np.array_equal(resolved_ids, gpu_far_id)
                or lazy_metrics["native_id_readback_bytes"] != size[0] * size[1] * 4):
            raise AssertionError("resident camera cache returned the wrong IDs on demand")
        _, eager_ids, _ = depth_pass.render(*lazy_args, geometry_key=cache_key)
        if not np.array_equal(eager_ids, gpu_far_id):
            raise AssertionError("eager read was served from a cache entry without CPU IDs")
        result["resident_camera_id_cache"] = {"status": "passed", "ondemand_readback": lazy_metrics}
        # The same pass and context-owned shader can be closed idempotently.
        cached_projector = depth_pass._projector
        depth_pass.close()
        if (cached_projector is not None and cached_projector._result_cache):
            raise AssertionError("closing depth pass must release all cached framebuffer resources")
    finally:
        # Drop the test's alias before closing the projector; otherwise it can
        # keep a cached native attachment alive past Blender GPU teardown.
        native_texture = None
        native_id_texture = None
        cached_projector = None
        depth_pass.close()
    del depth_pass
    gc.collect()
    result["passes"]["depth_id_cpu_differential"] = "passed"
    result["depth_cases"] = depth_results
    result["parity_status"] = "passed"
    result["status"] = "passed"
    gc.collect()
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    (out / "gpu-smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
