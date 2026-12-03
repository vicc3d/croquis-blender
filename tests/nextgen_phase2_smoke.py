"""Blender 5.3 Vulkan/OpenGL smoke & performance test for Next-Gen Phase 2 pipeline."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
from time import perf_counter
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

out_env = os.environ.get("CROQUIS_TEST_OUT")
out_dir = Path(out_env) if out_env else (ROOT / "build" / "checks" / "manual-nextgen-phase2")
out_dir.mkdir(parents=True, exist_ok=True)

report = {
    "status": "failed",
    "suite": "nextgen_phase2_smoke",
    "scope": "gbuffer_hiz_shadows_regional_6_presets_and_1080p_budget",
    "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None,
    "cases": {},
}


def _look_at_gl(eye: tuple[float, float, float], target: tuple[float, float, float], up: tuple[float, float, float]):
    e = np.array(eye, dtype=np.float64)
    t = np.array(target, dtype=np.float64)
    u_ref = np.array(up, dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, u_ref)
    right /= np.linalg.norm(right)
    u = np.cross(right, fwd)
    view = np.eye(4, dtype=np.float64)
    view[0, :3] = right
    view[0, 3] = -np.dot(right, e)
    view[1, :3] = u
    view[1, 3] = -np.dot(u, e)
    view[2, :3] = -fwd
    view[2, 3] = np.dot(fwd, e)
    return view, fwd, u


def _persp_gl(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    return verts, tris


def _cylinder_mesh(segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    verts = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]
    for a in ang:
        verts.append([math.cos(a), math.sin(a), -1.0])
    for a in ang:
        verts.append([math.cos(a), math.sin(a), 1.0])
    tris = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0, b1 = 2 + i, 2 + nxt
        t0, t1 = 2 + segments + i, 2 + segments + nxt
        tris.append([0, b1, b0])
        tris.append([1, t0, t1])
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])
    return np.array(verts, dtype=np.float32), np.array(tris, dtype=np.uint32)


pipeline = None
blas_pool = None
tlas_scene = None
mat_buf = None
batches = []

try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    report["blender"] = bpy.app.version_string
    report["backend_effective"] = backend
    report["gpu"] = f"{gpu.platform.vendor_get()} / {gpu.platform.renderer_get()}"
    if report["backend_requested"] and backend != report["backend_requested"].lower():
        raise RuntimeError(f"Requested {report['backend_requested']}, got {backend}")

    from croquis_blender.core import presets
    from croquis_blender.renderer import (
        BlasPool,
        BufferDesc,
        ResourcePool,
        TlasInstance,
        TlasScene,
        probe_device,
    )
    from croquis_blender.renderer.passes import (
        GBufferDrawGroup,
        Phase2FrameInput,
        Phase2Pipeline,
        RegionalStyleParams,
        build_flat_mesh_batch,
        pack_material_table,
    )
    from croquis_blender.renderer.scene import extract_frustum_planes

    caps = probe_device()
    pool = ResourcePool()
    pipeline = Phase2Pipeline(caps=caps, pool=pool)
    blas_pool = BlasPool(pool)
    tlas_scene = TlasScene(blas_pool, pool)

    cube_v, cube_t = _cube_mesh()
    cyl_v, cyl_t = _cylinder_mesh(24)
    blas_cube = blas_pool.get_or_build("cube", 1, cube_v, cube_t)
    blas_cyl = blas_pool.get_or_build("cyl", 1, cyl_v, cyl_t)
    batch_cube = build_flat_mesh_batch(blas_cube)
    batch_cyl = build_flat_mesh_batch(blas_cyl)
    batches.extend([batch_cube, batch_cyl])

    # Materials:
    # 0 -> Brick red (196, 72, 52)
    # 1 -> Deep Sky blue (80, 120, 180)
    # 2 -> Charcoal dark (0.14, 0.14, 0.14) -> tone < 0.42
    # 3 -> Neutral mid grey (0.55, 0.55, 0.55) -> tone in [0.42, 0.68)
    mat_arr = pack_material_table([
        ((196 / 255.0, 72 / 255.0, 52 / 255.0), None),
        ((80 / 255.0, 120 / 255.0, 180 / 255.0), None),
        ((0.14, 0.14, 0.14), None),
        ((0.55, 0.55, 0.55), None),
    ])
    mat_buf = pool.acquire_buffer(
        BufferDesc(mat_arr.nbytes, usage="storage", exact_size=True, label="p2_materials"),
        initial_data=mat_arr.view(np.uint32),
        persistent=True,
    )

    # Group contiguous instances by BLAS so GBufferDrawGroup matches base_instance cleanly.
    # Cubes first (base=0, count=2):
    m_red_box = np.eye(4, dtype=np.float32)
    m_red_box[0, 3], m_red_box[1, 3], m_red_box[2, 3] = -0.8, 0.2, 1.0
    m_dark_pedestal = np.diag([1.6, 1.2, 0.35, 1.0]).astype(np.float32)
    m_dark_pedestal[0, 3], m_dark_pedestal[1, 3], m_dark_pedestal[2, 3] = 0.0, 0.0, 0.35

    # Cylinder (base=2, count=1): tall column casting shadow onto red cube + ground
    m_blue_cyl = np.diag([0.65, 0.65, 2.2, 1.0]).astype(np.float32)
    m_blue_cyl[0, 3], m_blue_cyl[1, 3], m_blue_cyl[2, 3] = 1.6, -0.4, 2.2

    tlas_scene.add_instance(TlasInstance("cube", m_red_box, object_id=101, material_id=0))
    tlas_scene.add_instance(TlasInstance("cube", m_dark_pedestal, object_id=103, material_id=2))
    tlas_scene.add_instance(TlasInstance("cyl", m_blue_cyl, object_id=102, material_id=1))

    def _build_frame(w: int, h: int, style: RegionalStyleParams, view_proj: np.ndarray, fwd, up, eye) -> Phase2FrameInput:
        planes = extract_frustum_planes(view_proj)
        tlas_res = tlas_scene.cull_and_pack(planes, camera_pos=eye, upload_to_gpu=True)
        # Re-build draw groups dynamically matching surviving instances
        groups = []
        packed = tlas_res.packed_gpu
        idx = 0
        while idx < len(packed):
            bidx = int(packed[idx]["blas_index"])
            start = idx
            while idx < len(packed) and int(packed[idx]["blas_index"]) == bidx:
                idx += 1
            batch_obj = batch_cube if bidx == 0 else batch_cyl
            groups.append(GBufferDrawGroup(batch_obj, start, idx - start))

        bmin = tlas_res.packed_gpu["world_min"].min(axis=0)
        bmax = tlas_res.packed_gpu["world_max"].max(axis=0)
        return Phase2FrameInput(
            width=w,
            height=h,
            view_proj_gl=view_proj.astype(np.float32),
            cam_pos=eye,
            cam_target=(0.3, 0.0, 1.2),
            cam_forward=(float(fwd[0]), float(fwd[1]), float(fwd[2])),
            cam_up=(float(up[0]), float(up[1]), float(up[2])),
            perspective=True,
            model_aabb_min=tuple(float(v) for v in bmin),
            model_aabb_max=tuple(float(v) for v in bmax),
            tlas_buffer=tlas_res.gpu_buffer,
            material_buffer=mat_buf,
            draw_groups=groups,
            style=style,
            ground_z=0.0,
            ground_reach=4.0,
        )

    eye = (5.8, -7.8, 4.6)
    target = (0.3, 0.0, 1.2)
    view, fwd, up = _look_at_gl(eye, target, (0.0, 0.0, 1.0))

    # -------------------------------------------------------------------------
    # Case 1: NPOT 137x91 G-Buffer, Hi-Z min/max, and Shadow On/Off validation
    # -------------------------------------------------------------------------
    w_odd, h_odd = 137, 91
    vp_odd = _persp_gl(42.0, w_odd / float(h_odd), 0.5, 60.0) @ view
    st_cm = RegionalStyleParams.from_preset_dict(presets.apply_preset(dict(presets.DEFAULTS), "colour_marker"))
    out_odd = pipeline.render(_build_frame(w_odd, h_odd, st_cm, vp_odd, fwd, up, eye))

    depth_odd = pipeline.readback_scalar_f32(out_odd.gbuffer.depth_r32f, 1)
    fids_odd = pipeline.readback_u32(out_odd.gbuffer.face_id)
    hiz_top = pipeline.readback_scalar_f32(out_odd.hiz.top_mip, 2).reshape(2)
    shade_pk = pipeline.readback_u32(out_odd.shade.shade_packed)

    expected_dmin, expected_dmax = float(depth_odd.min()), float(depth_odd.max())
    assert expected_dmax > 0.05 and expected_dmin == 0.0, f"Unexpected depth range: {(expected_dmin, expected_dmax)}"
    assert np.count_nonzero(fids_odd > 0) > 100 and np.count_nonzero(fids_odd == 0) > 100
    assert abs(float(hiz_top[0]) - expected_dmin) < 1e-5 and abs(float(hiz_top[1]) - expected_dmax) < 1e-5, (
        f"Hi-Z top mismatch: {hiz_top.tolist()} vs {[expected_dmin, expected_dmax]}"
    )

    valid_px = (shade_pk & 1) != 0
    vals_px = (shade_pk >> 1) & 3
    ground_px = ((shade_pk >> 18) & 1) != 0
    model_valid_pixels = int(np.count_nonzero(valid_px & ~ground_px))
    model_cast_shadow_pixels = int(np.count_nonzero(valid_px & ~ground_px & (vals_px == 3)))
    cast_shadow_count = int(np.count_nonzero(valid_px & (vals_px == 3)))
    ground_shadow_count = int(np.count_nonzero(valid_px & ground_px & (vals_px == 3)))
    val_hist = [int(np.count_nonzero(valid_px & (vals_px == v))) for v in range(4)]
    shadow_depth_max = float(pipeline.readback_scalar_f32(out_odd.shadow_map.depth_r32f, 1).max())

    report["cases"]["npot_gbuffer_hiz_shadows"] = {
        "status": "checking",
        "resolution": [w_odd, h_odd],
        "depth_min_max": [expected_dmin, expected_dmax],
        "hiz_top_min_max": [float(hiz_top[0]), float(hiz_top[1])],
        "hiz_levels": out_odd.hiz.level_count,
        "model_valid_pixels": model_valid_pixels,
        "model_cast_shadow_pixels": model_cast_shadow_pixels,
        "cast_shadow_pixels": cast_shadow_count,
        "ground_shadow_pixels": ground_shadow_count,
        "val_hist": val_hist,
        "shadow_depth_max": shadow_depth_max,
    }

    assert model_valid_pixels > 100, f"Expected >100 valid model pixels, got {model_valid_pixels}"
    assert model_cast_shadow_pixels > 10, f"Expected >10 model cast shadow pixels, got {model_cast_shadow_pixels}"
    assert cast_shadow_count > 10, f"Expected cast shadows (val==3), got {cast_shadow_count}"
    assert ground_shadow_count > 5, f"Expected virtual ground shadows, got {ground_shadow_count}"

    # Verify shadows=False culls shadow_map pass and emits zero val==3 pixels
    st_no_sh = RegionalStyleParams.from_preset_dict(
        {**presets.apply_preset(dict(presets.DEFAULTS), "colour_marker"), "shadows": False}
    )
    out_no_sh = pipeline.render(_build_frame(w_odd, h_odd, st_no_sh, vp_odd, fwd, up, eye))
    shade_no_sh = pipeline.readback_u32(out_no_sh.shade.shade_packed)
    assert out_no_sh.passes_culled == ("shadow_map",), f"Expected shadow_map culled, got {out_no_sh.passes_culled}"
    assert int(np.count_nonzero(((shade_no_sh & 1) != 0) & (((shade_no_sh >> 1) & 3) == 3))) == 0

    report["cases"]["npot_gbuffer_hiz_shadows"]["shadow_off_culled_passes"] = list(out_no_sh.passes_culled)
    report["cases"]["npot_gbuffer_hiz_shadows"]["status"] = "passed"

    # -------------------------------------------------------------------------
    # Case 2: All 6 Presets visual/statistical parity check at 320x240
    # -------------------------------------------------------------------------
    w_p, h_p = 320, 240
    vp_p = _persp_gl(42.0, w_p / float(h_p), 0.5, 60.0) @ view
    preset_hashes = {}
    preset_stats = {}
    for pname in ("ink", "grey_marker", "colour_marker", "watercolour", "hatched", "contrast"):
        st = RegionalStyleParams.from_preset_dict(presets.apply_preset(dict(presets.DEFAULTS), pname))
        fout = pipeline.render(_build_frame(w_p, h_p, st, vp_p, fwd, up, eye))
        rgba = pipeline.readback_rgba(fout.regional.fill_canvas)
        if not np.all(np.isfinite(rgba)):
            raise AssertionError(f"Non-finite output for preset {pname}")
        if float(rgba.min()) < -1e-4 or float(rgba.max()) > 1.001:
            raise AssertionError(f"Out-of-range output for {pname}: {(float(rgba.min()), float(rgba.max()))}")
        rgb = rgba[:, :, :3]
        chroma = float(np.abs(rgb[:, :, 0] - rgb[:, :, 2]).max())
        min_luma = float(rgb.min())
        mean_luma = float(rgb.mean())
        sha = hashlib.sha256(np.round(rgb * 255.0).astype(np.uint8).tobytes()).hexdigest()[:16]
        preset_hashes[pname] = sha
        preset_stats[pname] = {
            "min": min_luma,
            "mean": mean_luma,
            "max_rb_chroma": chroma,
            "sha256_prefix": sha,
        }
        if pname == "ink":
            assert min_luma > 0.999, f"Ink preset fill canvas should be pure white, got min={min_luma}"
        elif pname == "grey_marker":
            assert mean_luma < 0.995 and chroma < 0.25
        elif pname == "colour_marker":
            assert chroma > 0.15, f"Expected coloured markers in colour_marker, got chroma={chroma}"
        elif pname == "watercolour":
            assert chroma > 0.08 and mean_luma < 0.995, f"Expected coloured watercolour wash, got {preset_stats[pname]}"
        elif pname == "hatched":
            assert min_luma < 0.85, f"Expected dark hatching lines in hatched, got min={min_luma}"
        elif pname == "contrast":
            assert min_luma < 0.20, f"Expected solid ink mass in contrast, got min={min_luma}"

    assert len(set(preset_hashes.values())) == 6, f"Expected 6 distinct preset outputs: {preset_hashes}"
    report["cases"]["all_6_presets"] = {
        "status": "passed",
        "distinct_outputs": 6,
        "presets": preset_stats,
    }

    # -------------------------------------------------------------------------
    # Case 3: 1080p (1920x1080) Warm Benchmark (10 frames, no mid-frame readbacks)
    # -------------------------------------------------------------------------
    w_hd, h_hd = 1920, 1080
    vp_hd = _persp_gl(42.0, w_hd / float(h_hd), 0.5, 60.0) @ view
    perf_report = {}
    for pname in ("colour_marker", "watercolour"):
        st = RegionalStyleParams.from_preset_dict(presets.apply_preset(dict(presets.DEFAULTS), pname))
        frame_in = _build_frame(w_hd, h_hd, st, vp_hd, fwd, up, eye)
        # Warmup shaders & persistent pool allocations + sync queue
        for _ in range(2):
            fout = pipeline.render(frame_in)
        _ = pipeline.readback_rgba(fout.regional.fill_canvas)

        # Amortized full-pipeline GPU+CPU time over 10 frames (1 queue-drain read at end)
        t0 = perf_counter()
        for _ in range(10):
            fout = pipeline.render(frame_in)
        _ = pipeline.readback_rgba(fout.regional.fill_canvas)
        total_ms = (perf_counter() - t0) * 1000.0
        mean_ms = total_ms / 10.0
        perf_report[pname] = {
            "mean_ms": mean_ms,
            "total_10_frames_ms": total_ms,
            "passes_executed": int(fout.passes_executed),
        }
        assert mean_ms < 25.0, f"1080p Phase 2 {pname} exceeded 25ms budget: {mean_ms:.2f}ms"

    report["cases"]["perf_1080p"] = {
        "status": "passed",
        "benchmarks": perf_report,
    }
    report["status"] = "passed"
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    for b in batches:
        b.close()
    batches.clear()
    if mat_buf is not None and pipeline is not None:
        pipeline.pool.release_buffer(mat_buf)
    mat_buf = None
    if tlas_scene is not None:
        tlas_scene.clear()
    if blas_pool is not None:
        blas_pool.clear()
    if pipeline is not None:
        pipeline.close()
    pipeline = tlas_scene = blas_pool = None
    gc.collect()
    (out_dir / "nextgen-phase2-smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_NEXTGEN_PHASE2_RESULT=" + json.dumps(report, sort_keys=True))

sys.exit(0 if report["status"] == "passed" else 1)
