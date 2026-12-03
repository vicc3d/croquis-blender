"""Blender 5.3 Vulkan/OpenGL smoke & benchmark test for Next-Gen Phase 3 pipeline."""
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
out_dir = Path(out_env) if out_env else (ROOT / "build" / "checks" / "manual-nextgen-phase3")
out_dir.mkdir(parents=True, exist_ok=True)

report = {
    "status": "failed",
    "suite": "nextgen_phase3_smoke",
    "scope": "contour_hiz_cull_compaction_wavefront_ribbons_6_presets_and_1080p_budget",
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
        ContourEdgeGroup,
        GBufferDrawGroup,
        LineStyleParams,
        Phase3FrameInput,
        Phase3Pipeline,
        RegionalStyleParams,
        build_flat_mesh_batch,
        pack_material_table,
    )
    from croquis_blender.renderer.scene import extract_frustum_planes

    caps = probe_device()
    pool = ResourcePool()
    pipeline = Phase3Pipeline(caps=caps, pool=pool)
    blas_pool = BlasPool(pool)
    tlas_scene = TlasScene(blas_pool, pool)

    cube_v, cube_t = _cube_mesh()
    cyl_v, cyl_t = _cylinder_mesh(24)
    blas_cube = blas_pool.get_or_build("cube", 1, cube_v, cube_t, upload_to_gpu=True)
    blas_cyl = blas_pool.get_or_build("cyl", 1, cyl_v, cyl_t, upload_to_gpu=True)
    batch_cube = build_flat_mesh_batch(blas_cube)
    batch_cyl = build_flat_mesh_batch(blas_cyl)
    batches.extend([batch_cube, batch_cyl])

    mat_arr = pack_material_table([
        ((196 / 255.0, 72 / 255.0, 52 / 255.0), None),
        ((80 / 255.0, 120 / 255.0, 180 / 255.0), None),
        ((0.14, 0.14, 0.14), None),
        ((0.55, 0.55, 0.55), None),
    ])
    mat_buf = pool.acquire_buffer(
        BufferDesc(mat_arr.nbytes, usage="storage", exact_size=True, label="p3_materials"),
        initial_data=mat_arr.view(np.uint32),
        persistent=True,
    )

    eye = (5.8, -7.8, 4.6)
    target = (0.3, 0.0, 1.2)
    view, fwd, up = _look_at_gl(eye, target, (0.0, 0.0, 1.0))
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)

    # Case 1 + 2 scene:
    # Front hero objects + front occluder wall + small occluded rear cube placed strictly behind the wall ray
    m_red_box = np.eye(4, dtype=np.float32)
    m_red_box[0, 3], m_red_box[1, 3], m_red_box[2, 3] = -0.8, 0.2, 1.0
    m_dark_pedestal = np.diag([1.6, 1.2, 0.35, 1.0]).astype(np.float32)
    m_dark_pedestal[0, 3], m_dark_pedestal[1, 3], m_dark_pedestal[2, 3] = 0.0, 0.0, 0.35

    front_wall_center = np.array(eye) + 9.2 * fwd - 2.6 * right + 0.1 * up
    m_front_wall = np.diag([1.15, 1.15, 1.15, 1.0]).astype(np.float32)
    m_front_wall[:3, 3] = front_wall_center.astype(np.float32)

    hidden_rear_center = np.array(eye) + 1.55 * (front_wall_center - np.array(eye))
    m_hidden_box = np.diag([0.28, 0.28, 0.28, 1.0]).astype(np.float32)
    m_hidden_box[:3, 3] = hidden_rear_center.astype(np.float32)

    m_blue_cyl = np.diag([0.65, 0.65, 2.2, 1.0]).astype(np.float32)
    m_blue_cyl[0, 3], m_blue_cyl[1, 3], m_blue_cyl[2, 3] = 1.6, -0.4, 2.2

    def _populate_hero_scene() -> None:
        tlas_scene.clear_instances()
        tlas_scene.add_instance(TlasInstance("cube", m_red_box, object_id=101, material_id=0))
        tlas_scene.add_instance(TlasInstance("cube", m_dark_pedestal, object_id=103, material_id=2))
        tlas_scene.add_instance(TlasInstance("cube", m_front_wall, object_id=104, material_id=3))
        tlas_scene.add_instance(TlasInstance("cube", m_hidden_box, object_id=105, material_id=0))
        tlas_scene.add_instance(TlasInstance("cyl", m_blue_cyl, object_id=102, material_id=1))

    def _populate_bench_scene() -> None:
        # 12 instances (~960 edges) for 1080p multi-instance timing check
        tlas_scene.clear_instances()
        oid = 200
        for row in range(2):
            for col in range(3):
                oid += 1
                mc = np.diag([0.75, 0.75, 0.8 + 0.3 * ((row + col) % 3), 1.0]).astype(np.float32)
                mc[:3, 3] = (-2.2 + col * 2.1, -1.2 + row * 2.4, 0.85)
                tlas_scene.add_instance(TlasInstance("cube", mc, object_id=oid, material_id=(oid % 4)))
        for row in range(2):
            for col in range(3):
                oid += 1
                my = np.diag([0.45, 0.45, 1.5, 1.0]).astype(np.float32)
                my[:3, 3] = (-1.6 + col * 1.9, -0.2 + row * 1.8, 1.5)
                tlas_scene.add_instance(TlasInstance("cyl", my, object_id=oid, material_id=((oid + 1) % 4)))

    def _build_frame(
        w: int,
        h: int,
        style: RegionalStyleParams,
        line_style: LineStyleParams,
        view_proj: np.ndarray,
    ) -> Phase3FrameInput:
        planes = extract_frustum_planes(view_proj)
        tlas_res = tlas_scene.cull_and_pack(planes, camera_pos=eye, upload_to_gpu=True)
        draw_groups = []
        edge_groups = []
        packed = tlas_res.packed_gpu
        idx = 0
        while idx < len(packed):
            bidx = int(packed[idx]["blas_index"])
            start = idx
            while idx < len(packed) and int(packed[idx]["blas_index"]) == bidx:
                idx += 1
            if bidx == 0:
                draw_groups.append(GBufferDrawGroup(batch_cube, start, idx - start))
                edge_groups.append(ContourEdgeGroup(blas_cube, start, idx - start))
            else:
                draw_groups.append(GBufferDrawGroup(batch_cyl, start, idx - start))
                edge_groups.append(ContourEdgeGroup(blas_cyl, start, idx - start))

        bmin = tlas_res.packed_gpu["world_min"].min(axis=0)
        bmax = tlas_res.packed_gpu["world_max"].max(axis=0)
        return Phase3FrameInput(
            width=w,
            height=h,
            view_proj_gl=view_proj.astype(np.float32),
            cam_pos=eye,
            cam_target=target,
            cam_forward=(float(fwd[0]), float(fwd[1]), float(fwd[2])),
            cam_up=(float(up[0]), float(up[1]), float(up[2])),
            perspective=True,
            model_aabb_min=tuple(float(v) for v in bmin),
            model_aabb_max=tuple(float(v) for v in bmax),
            tlas_buffer=tlas_res.gpu_buffer,
            material_buffer=mat_buf,
            draw_groups=draw_groups,
            edge_groups=edge_groups,
            style=style,
            line_style=line_style,
            ground_z=0.0,
            ground_reach=4.0,
        )

    # -------------------------------------------------------------------------
    # Case 1: Contour extraction, Hi-Z culling, compaction, ribbons & hand toggle
    # -------------------------------------------------------------------------
    _populate_hero_scene()
    w1, h1 = 320, 240
    vp1 = _persp_gl(42.0, w1 / float(h1), 0.5, 60.0) @ view
    cfg_cm = presets.apply_preset(dict(presets.DEFAULTS), "colour_marker")
    st_cm = RegionalStyleParams.from_preset_dict(cfg_cm)
    ls_cm = LineStyleParams.from_preset_dict(cfg_cm)

    out1 = pipeline.render(_build_frame(w1, h1, st_cm, ls_cm, vp1))
    seg_cnt = pipeline.readback_counters(out1.contour.seg_counters)[:4].tolist()
    st_cnt = pipeline.readback_counters(out1.contour.stroke_counters)[:4].tolist()
    keep1 = pipeline.readback_scalar_f32(out1.contour.ink_keep, 1)

    emitted_segments, candidate_edges, hiz_culled_edges, dropped_segments = [int(x) for x in seg_cnt]
    emitted_strokes, outline_strokes, double_strokes, construction_strokes = [int(x) for x in st_cnt]
    keep_min, keep_max = float(keep1.min()), float(keep1.max())
    ink_dark_pixels = int(np.count_nonzero(keep1 < 0.85))
    sha_keep_hand06 = hashlib.sha256(np.round(keep1 * 255.0).astype(np.uint8).tobytes()).hexdigest()[:16]

    report["cases"]["contour_hiz_and_visibility"] = {
        "status": "checking",
        "emitted_segments": emitted_segments,
        "candidate_edges": candidate_edges,
        "hiz_culled_edges": hiz_culled_edges,
        "dropped_segments": dropped_segments,
        "emitted_strokes": emitted_strokes,
        "outline_strokes": outline_strokes,
        "double_strokes": double_strokes,
        "construction_strokes": construction_strokes,
        "ink_keep_min": keep_min,
        "ink_keep_max": keep_max,
        "ink_dark_pixels": ink_dark_pixels,
    }

    assert candidate_edges > 20, f"Expected >20 candidate edges, got {candidate_edges}"
    assert hiz_culled_edges > 0, f"Expected >0 Hi-Z occluded edges from hidden rear cube, got {hiz_culled_edges}"
    assert dropped_segments == 0, f"Segment buffer overflowed: {dropped_segments}"
    assert emitted_segments > 10, f"Expected >10 visible contour segments, got {emitted_segments}"
    assert emitted_strokes > emitted_segments, (
        f"Expected emitted_strokes ({emitted_strokes}) > emitted_segments ({emitted_segments})"
    )
    assert outline_strokes > 0, f"Expected >0 outline strokes, got {outline_strokes}"
    assert keep_min < 0.35 and keep_max > 0.999 and ink_dark_pixels > 100, (
        f"Unexpected ink_keep stats: min={keep_min}, max={keep_max}, dark={ink_dark_pixels}"
    )

    # Check hand=0.0 vs hand=0.9 produces genuinely different ribbon waveforms
    ls_ruler = LineStyleParams.from_preset_dict({**cfg_cm, "hand": 0})
    out_ruler = pipeline.render(_build_frame(w1, h1, st_cm, ls_ruler, vp1))
    keep_ruler = pipeline.readback_scalar_f32(out_ruler.contour.ink_keep, 1)
    sha_keep_ruler = hashlib.sha256(np.round(keep_ruler * 255.0).astype(np.uint8).tobytes()).hexdigest()[:16]
    assert sha_keep_ruler != sha_keep_hand06, "Expected hand=0 vs hand=0.6 to produce distinct ink waveforms"

    # Check width=0 culls contour_extract and wavefront_ribbon cleanly and composite matches fill
    ls_no_ink = LineStyleParams.from_preset_dict({**cfg_cm, "weight": 0})
    out_no_ink = pipeline.render(_build_frame(w1, h1, st_cm, ls_no_ink, vp1))
    assert set(out_no_ink.passes_culled) == {"contour_extract", "wavefront_ribbon"}, (
        f"Unexpected culled passes for width=0: {out_no_ink.passes_culled}"
    )
    comp_no_ink = pipeline.readback_rgba(out_no_ink.composite_canvas)[:, :, :3]
    fill_no_ink = pipeline.readback_rgba(out_no_ink.regional.fill_canvas)[:, :, :3]
    assert np.allclose(comp_no_ink, fill_no_ink, atol=1e-3), "Composite should equal fill when ink width=0"

    report["cases"]["contour_hiz_and_visibility"]["ruler_hash_distinct"] = True
    report["cases"]["contour_hiz_and_visibility"]["width_zero_culled"] = list(out_no_ink.passes_culled)
    report["cases"]["contour_hiz_and_visibility"]["status"] = "passed"

    # -------------------------------------------------------------------------
    # Case 2: All 6 Presets full composite parity check at 320x240
    # -------------------------------------------------------------------------
    preset_hashes = {}
    preset_stats = {}
    for pname in ("ink", "grey_marker", "colour_marker", "watercolour", "hatched", "contrast"):
        pcfg = presets.apply_preset(dict(presets.DEFAULTS), pname)
        st = RegionalStyleParams.from_preset_dict(pcfg)
        ls = LineStyleParams.from_preset_dict(pcfg)
        fout = pipeline.render(_build_frame(w1, h1, st, ls, vp1))
        rgba = pipeline.readback_rgba(fout.composite_canvas)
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
            assert min_luma < 0.40 and mean_luma < 0.999 and chroma < 0.08, (
                f"Ink preset should show monochrome dark ink lines on white, got {preset_stats[pname]}"
            )
        elif pname == "grey_marker":
            assert min_luma < 0.40 and mean_luma < 0.99 and chroma < 0.25
        elif pname == "colour_marker":
            assert chroma > 0.15 and min_luma < 0.35
        elif pname == "watercolour":
            assert chroma > 0.08 and min_luma < 0.35
        elif pname == "hatched":
            assert min_luma < 0.40 and mean_luma < 0.99
        elif pname == "contrast":
            assert min_luma < 0.20

    assert len(set(preset_hashes.values())) == 6, f"Expected 6 distinct preset composites: {preset_hashes}"
    report["cases"]["all_6_presets_full_composite"] = {
        "status": "passed",
        "distinct_outputs": 6,
        "presets": preset_stats,
    }

    # -------------------------------------------------------------------------
    # Case 3: 1080p (1920x1080) Multi-Instance Full 8-Pass Benchmark
    # -------------------------------------------------------------------------
    _populate_bench_scene()
    w_hd, h_hd = 1920, 1080
    vp_hd = _persp_gl(42.0, w_hd / float(h_hd), 0.5, 60.0) @ view
    perf_report = {}
    for pname in ("ink", "colour_marker", "watercolour"):
        pcfg = presets.apply_preset(dict(presets.DEFAULTS), pname)
        st = RegionalStyleParams.from_preset_dict(pcfg)
        ls = LineStyleParams.from_preset_dict(pcfg)
        frame_in = _build_frame(w_hd, h_hd, st, ls, vp_hd)
        for _ in range(2):
            fout = pipeline.render(frame_in)
        _ = pipeline.readback_pixel_sync(fout.composite_canvas)

        t0 = perf_counter()
        for _ in range(10):
            fout = pipeline.render(frame_in)
        _ = pipeline.readback_pixel_sync(fout.composite_canvas)
        total_ms = (perf_counter() - t0) * 1000.0
        mean_ms = total_ms / 10.0
        st_hd = pipeline.readback_counters(fout.contour.stroke_counters)[:4].tolist()
        perf_report[pname] = {
            "mean_ms": mean_ms,
            "total_10_frames_ms": total_ms,
            "passes_executed": int(fout.passes_executed),
            "emitted_strokes": int(st_hd[0]),
        }
        assert mean_ms < 25.0, f"1080p Phase 3 {pname} exceeded 25ms budget: {mean_ms:.2f}ms"

    report["cases"]["perf_1080p_full_phase3"] = {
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
    (out_dir / "nextgen-phase3-smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_NEXTGEN_PHASE3_RESULT=" + json.dumps(report, sort_keys=True))

sys.exit(0 if report["status"] == "passed" else 1)
