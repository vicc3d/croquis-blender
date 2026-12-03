"""Blender 5.3 Vulkan/OpenGL smoke & benchmark test for Next-Gen Phase 4 pipeline."""
from __future__ import annotations

import gc
import json
import math
import os
import sys
from time import perf_counter
import traceback
from pathlib import Path

import bpy
import numpy as np
import PyOpenColorIO as ocio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

out_env = os.environ.get("CROQUIS_TEST_OUT")
out_dir = Path(out_env) if out_env else (ROOT / "build" / "checks" / "manual-nextgen-phase4")
out_dir.mkdir(parents=True, exist_ok=True)

report = {
    "status": "failed",
    "suite": "nextgen_phase4_smoke",
    "scope": "papers_custom_subject_fade_backrun_transparent_ocio_present_6_presets_and_1080p_budget",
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
present_target = None
present_fb = None

try:
    import gpu

    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    report["blender"] = bpy.app.version_string
    report["backend_effective"] = backend
    report["gpu"] = f"{gpu.platform.vendor_get()} / {gpu.platform.renderer_get()}"
    if report["backend_requested"] and backend != report["backend_requested"].lower():
        raise RuntimeError(f"Requested {report['backend_requested']}, got {backend}")

    from croquis_blender.core import paper as core_paper
    from croquis_blender.core import presets
    from croquis_blender.renderer import (
        PAPER_BASE_RGB,
        BlasPool,
        BufferDesc,
        LineStyleParams,
        PaperCompositeParams,
        Phase4FrameInput,
        Phase4Pipeline,
        RegionalStyleParams,
        ResourcePool,
        TlasInstance,
        TlasScene,
        probe_device,
        srgb_to_linear_np,
    )
    from croquis_blender.renderer.passes import (
        ContourEdgeGroup,
        GBufferDrawGroup,
        build_flat_mesh_batch,
        pack_material_table,
    )
    from croquis_blender.renderer.scene import extract_frustum_planes

    caps = probe_device()
    pool = ResourcePool()
    pipeline = Phase4Pipeline(caps=caps, pool=pool)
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
        ((0.20, 0.22, 0.24), None),
        ((0.88, 0.87, 0.85), None),
    ])
    mat_buf = pool.acquire_buffer(
        BufferDesc(mat_arr.nbytes, usage="storage", exact_size=True, label="p4_materials"),
        initial_data=mat_arr.view(np.uint32),
        persistent=True,
    )

    eye = (5.8, -7.8, 4.6)
    target = (0.0, 0.0, 1.0)
    view, fwd, up = _look_at_gl(eye, target, (0.0, 0.0, 1.0))

    def _populate_hero_scene() -> None:
        tlas_scene.clear_instances()
        m_box = np.eye(4, dtype=np.float32)
        m_box[0, 3], m_box[1, 3], m_box[2, 3] = -0.8, 0.1, 1.0
        m_ped = np.diag([1.6, 1.2, 0.35, 1.0]).astype(np.float32)
        m_ped[2, 3] = 0.35
        m_cyl = np.diag([0.65, 0.65, 1.8, 1.0]).astype(np.float32)
        m_cyl[0, 3], m_cyl[1, 3], m_cyl[2, 3] = 1.4, -0.3, 1.8
        tlas_scene.add_instance(TlasInstance("cube", m_box, object_id=1, material_id=0))
        tlas_scene.add_instance(TlasInstance("cube", m_ped, object_id=2, material_id=2))
        tlas_scene.add_instance(TlasInstance("cyl", m_cyl, object_id=3, material_id=1))

    def _populate_ground_subject_scene() -> None:
        # Large horizontal ground slab taking >= 40% of pixels + off-center tall tower
        tlas_scene.clear_instances()
        m_slab = np.diag([5.2, 5.2, 0.05, 1.0]).astype(np.float32)
        m_slab[0, 3], m_slab[1, 3], m_slab[2, 3] = 1.0, 0.8, 0.0
        m_tower = np.diag([0.65, 0.65, 1.7, 1.0]).astype(np.float32)
        m_tower[0, 3], m_tower[1, 3], m_tower[2, 3] = -1.6, -0.8, 1.75
        m_side = np.diag([0.45, 0.45, 1.1, 1.0]).astype(np.float32)
        m_side[0, 3], m_side[1, 3], m_side[2, 3] = -0.7, -0.4, 1.15
        tlas_scene.add_instance(TlasInstance("cube", m_slab, object_id=10, material_id=3))
        tlas_scene.add_instance(TlasInstance("cube", m_tower, object_id=11, material_id=0))
        tlas_scene.add_instance(TlasInstance("cyl", m_side, object_id=12, material_id=1))

    def _populate_bench_scene() -> None:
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
        paper: PaperCompositeParams,
        view_proj: np.ndarray,
        *,
        empty: bool = False,
        custom_paper_rgba: np.ndarray | None = None,
        custom_paper_token=None,
    ) -> Phase4FrameInput:
        if empty:
            return Phase4FrameInput(
                width=w,
                height=h,
                view_proj_gl=view_proj.astype(np.float32),
                cam_pos=eye,
                cam_target=target,
                cam_forward=(float(fwd[0]), float(fwd[1]), float(fwd[2])),
                cam_up=(float(up[0]), float(up[1]), float(up[2])),
                perspective=True,
                model_aabb_min=(-1.0, -1.0, -1.0),
                model_aabb_max=(1.0, 1.0, 1.0),
                tlas_buffer=None,
                material_buffer=mat_buf,
                draw_groups=(),
                edge_groups=(),
                style=style,
                line_style=line_style,
                paper=paper,
                custom_paper_rgba=custom_paper_rgba,
                custom_paper_token=custom_paper_token,
            )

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

        bmin = packed["world_min"].min(axis=0)
        bmax = packed["world_max"].max(axis=0)
        return Phase4FrameInput(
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
            paper=paper,
            custom_paper_rgba=custom_paper_rgba,
            custom_paper_token=custom_paper_token,
        )

    w1, h1 = 320, 240
    vp1 = _persp_gl(42.0, w1 / float(h1), 0.5, 60.0) @ view

    # -------------------------------------------------------------------------
    # Case 1: All 7 procedural paper presets + GPU cache hit
    # -------------------------------------------------------------------------
    cfg_empty = {**presets.DEFAULTS, "technique": "ink", "materials": "none", "shadows": False, "hatching": False, "unfinished": False, "weight": 0}
    st_empty = RegionalStyleParams.from_preset_dict(cfg_empty)
    ls_empty = LineStyleParams.from_preset_dict(cfg_empty)

    paper_imgs = {}
    paper_stats = {}
    for kind in core_paper.PAPERS:
        p_cfg = PaperCompositeParams(
            paper_kind=kind,
            unfinished=False,
            transparent=False,
            technique="ink",
            colour_mode="none",
            ink_enabled=False,
            output_linear=False,
        )
        out_p = pipeline.render(_build_frame(w1, h1, st_empty, ls_empty, p_cfg, vp1, empty=True))
        img = pipeline.readback_rgba(out_p.final_canvas, flip_y=True)[:, :, :3]
        paper_imgs[kind] = img
        expected_rgb = np.array(PAPER_BASE_RGB[kind], dtype=np.float32) / 255.0
        cpu_ref_mean = core_paper.make(kind, w1, h1).mean(axis=(0, 1)) / 255.0
        mean_rgb = img.mean(axis=(0, 1))
        mean_err = float(np.abs(mean_rgb - expected_rgb).max())
        ref_err = float(np.abs(mean_rgb - cpu_ref_mean).max())
        std_val = float(img.std())
        paper_stats[kind] = {
            "mean_rgb": [round(float(x), 4) for x in mean_rgb],
            "cpu_ref_mean_rgb": [round(float(x), 4) for x in cpu_ref_mean],
            "expected_rgb": [round(float(x), 4) for x in expected_rgb],
            "max_channel_mean_err": round(mean_err, 5),
            "cpu_ref_mean_err": round(ref_err, 5),
            "std": round(std_val, 5),
            "cache_hit_first": out_p.paper_cache_hit,
        }
        assert ref_err < 0.015, f"Paper {kind} deviated from core.paper CPU reference mean: {ref_err}"
        tol = 0.05 if kind in ("grid", "dots") else 0.03
        assert mean_err < tol, f"Paper {kind} mean tone mismatch: {mean_err}"
        assert out_p.paper_cache_hit is False

    # Repeat dots once -> must hit paper cache cleanly
    out_p_repeat = pipeline.render(_build_frame(
        w1, h1, st_empty, ls_empty,
        PaperCompositeParams(paper_kind="dots", unfinished=False, transparent=False, technique="ink", colour_mode="none", ink_enabled=False, output_linear=False),
        vp1, empty=True,
    ))
    assert out_p_repeat.paper_cache_hit is True
    assert float(paper_imgs["kraft"].min()) < float(paper_imgs["kraft"].mean()) - 0.04, "Expected kraft dark fibres"
    assert float(paper_imgs["white"].std()) < float(paper_imgs["cream"].std()), "White paper should be smoother than cream"
    for rk in ("grid", "dots"):
        blue_excess = (paper_imgs[rk][:, :, 2] - paper_imgs[rk][:, :, 0]).max()
        assert float(blue_excess) > 0.015, f"Expected blue-tinted rule marks on {rk}, got {blue_excess}"

    kind_names = list(core_paper.PAPERS)
    min_pair_diff = 1.0
    for i in range(len(kind_names)):
        for j in range(i + 1, len(kind_names)):
            d = float(np.abs(paper_imgs[kind_names[i]] - paper_imgs[kind_names[j]]).mean())
            min_pair_diff = min(min_pair_diff, d)
    assert min_pair_diff > 0.002, f"Two paper kinds appeared too similar: min_pair_diff={min_pair_diff}"
    report["cases"]["procedural_papers"] = {"status": "passed", "min_pair_diff": min_pair_diff, "cache_hit_repeat": True, "kinds": paper_stats}

    # -------------------------------------------------------------------------
    # Case 2: Custom paper (tiled < 1000 px and cropped >= 1000 px)
    # -------------------------------------------------------------------------
    tile_src = np.zeros((64, 64, 3), dtype=np.float32)
    tile_src[:32, :32] = (0.9, 0.25, 0.25)
    tile_src[:32, 32:] = (0.25, 0.85, 0.35)
    tile_src[32:, :32] = (0.25, 0.35, 0.9)
    tile_src[32:, 32:] = (0.95, 0.92, 0.4)
    p_custom = PaperCompositeParams(paper_kind="custom", unfinished=False, transparent=False, technique="ink", colour_mode="none", ink_enabled=False, output_linear=False)
    out_tile = pipeline.render(_build_frame(w1, h1, st_empty, ls_empty, p_custom, vp1, empty=True, custom_paper_rgba=tile_src, custom_paper_token=("tile64", 1)))
    img_tile = pipeline.readback_rgba(out_tile.final_canvas, flip_y=True)[:, :, :3]
    assert np.allclose(img_tile[:64, :64], img_tile[64:128, 64:128], atol=0.02), "Custom small paper did not tile every 64px"

    gx_grad = np.linspace(0.15, 0.9, 1024, dtype=np.float32)[None, :, None]
    gy_grad = np.linspace(0.2, 0.85, 512, dtype=np.float32)[:, None, None]
    crop_src = np.concatenate([gx_grad * np.ones((512, 1024, 1), dtype=np.float32),
                               gy_grad * np.ones((512, 1024, 1), dtype=np.float32),
                               np.full((512, 1024, 1), 0.5, dtype=np.float32)], axis=2)
    out_crop = pipeline.render(_build_frame(w1, h1, st_empty, ls_empty, p_custom, vp1, empty=True, custom_paper_rgba=crop_src, custom_paper_token=("crop1024", 1)))
    img_crop = pipeline.readback_rgba(out_crop.final_canvas, flip_y=True)[:, :, :3]
    assert float(img_crop[120, -1, 0] - img_crop[120, 0, 0]) > 0.25, "Custom wide crop horizontal gradient missing"
    assert float(img_crop[-1, 160, 1] - img_crop[0, 160, 1]) > 0.35, "Custom wide crop vertical gradient missing"
    report["cases"]["custom_paper"] = {"status": "passed", "tiled_verified": True, "crop_verified": True}

    # -------------------------------------------------------------------------
    # Case 3: Pure-GPU Unfinished-Edge Subject Fade + Ground Slab Exclusion
    # -------------------------------------------------------------------------
    _populate_ground_subject_scene()
    cfg_cm = presets.apply_preset(dict(presets.DEFAULTS), "colour_marker")
    st_cm = RegionalStyleParams.from_preset_dict(cfg_cm)
    ls_cm = LineStyleParams.from_preset_dict(cfg_cm)

    out_unfin = pipeline.render(_build_frame(
        w1, h1, st_cm, ls_cm,
        PaperCompositeParams.from_preset_dict(cfg_cm, output_linear=False),
        vp1,
    ))
    assert "subject_fade" not in out_unfin.passes_culled
    ellipse = pipeline.readback_fade_ellipse(out_unfin.fade_ellipse)
    img_unfin = pipeline.readback_rgba(out_unfin.final_canvas, flip_y=True)[:, :, :3]

    out_fin = pipeline.render(_build_frame(
        w1, h1, st_cm, ls_cm,
        PaperCompositeParams.from_preset_dict({**cfg_cm, "unfinished": False}, output_linear=False),
        vp1,
    ))
    assert out_fin.passes_culled == ("subject_fade",)
    img_fin = pipeline.readback_rgba(out_fin.final_canvas, flip_y=True)[:, :, :3]

    # Compare periphery vs center: unfinished=True should leave right-side slab periphery lighter (closer to paper)
    diff_fade = np.abs(img_unfin - img_fin).mean(axis=2)
    periphery_mean_luma_unfin = float(img_unfin[150:220, 220:300].mean())
    periphery_mean_luma_fin = float(img_fin[150:220, 220:300].mean())
    assert ellipse[2] > 10.0 and ellipse[3] > 10.0, f"Invalid GPU fade_ellipse: {ellipse}"
    assert ellipse[0] < w1 * 0.55, f"Expected standing subject ellipse left of center ({ellipse[0]}), slab was excluded"
    assert float(diff_fade.max()) > 0.03 and periphery_mean_luma_unfin > periphery_mean_luma_fin - 1e-4
    report["cases"]["subject_fade"] = {
        "status": "passed",
        "fade_ellipse": [round(x, 2) for x in ellipse],
        "max_fade_delta": float(diff_fade.max()),
        "unfinished_false_culled": list(out_fin.passes_culled),
    }

    # -------------------------------------------------------------------------
    # Case 4: Pigment Edge Darkening / Backrun Bleed & Highlight Preservation
    # -------------------------------------------------------------------------
    _populate_hero_scene()
    cfg_wc = presets.apply_preset(dict(presets.DEFAULTS), "watercolour")
    cfg_wc["unfinished"] = False
    st_wc = RegionalStyleParams.from_preset_dict(cfg_wc)
    ls_wc = LineStyleParams.from_preset_dict(cfg_wc)

    out_wc_rim = pipeline.render(_build_frame(
        w1, h1, st_wc, ls_wc,
        PaperCompositeParams.from_preset_dict(cfg_wc, output_linear=False, backrun_strength=1.0),
        vp1,
    ))
    img_wc_rim = pipeline.readback_rgba(out_wc_rim.final_canvas, flip_y=True)[:, :, :3]

    out_wc_flat = pipeline.render(_build_frame(
        w1, h1, st_wc, ls_wc,
        PaperCompositeParams.from_preset_dict(cfg_wc, output_linear=False, backrun_strength=0.0),
        vp1,
    ))
    img_wc_flat = pipeline.readback_rgba(out_wc_flat.final_canvas, flip_y=True)[:, :, :3]

    wc_delta = np.abs(img_wc_rim - img_wc_flat).max(axis=2)
    wc_changed = int(np.count_nonzero(wc_delta > 0.015))
    sky_mask = pipeline.readback_scalar_f32(out_wc_rim.gbuffer.depth_r32f, 1)[::-1] == 0.0
    # Top corners are far from wash bleed too
    assert float(np.abs(img_wc_rim[:12, :12] - img_wc_flat[:12, :12]).max()) < 1e-4, "Sky corner changed by pigment polish"
    assert float(wc_delta.max()) > 0.02 and wc_changed > 40, f"Backrun bleed too weak: max={wc_delta.max()}, cnt={wc_changed}"
    report["cases"]["pigment_backrun_polish"] = {
        "status": "passed",
        "max_delta": float(wc_delta.max()),
        "changed_pixels": wc_changed,
    }

    # -------------------------------------------------------------------------
    # Case 5: Transparent Film Mode (opacity = 0.0, 0.5, 1.0)
    # -------------------------------------------------------------------------
    depth_top = pipeline.readback_scalar_f32(out_wc_rim.gbuffer.depth_r32f, 1)[::-1]
    model_mask = depth_top > 0.0
    empty_sky = ~model_mask
    # Pick pure corner sky outside cast ground shadow
    corner_sky_max_a = {}
    model_min_a = {}
    for op_pct, tag in ((0, "op0"), (50, "op50"), (100, "op100")):
        out_tr = pipeline.render(_build_frame(
            w1, h1, st_cm, ls_cm,
            PaperCompositeParams.from_preset_dict({**cfg_cm, "opacity": op_pct}, transparent=True, output_linear=False),
            vp1,
        ))
        rgba_tr = pipeline.readback_rgba(out_tr.final_canvas, flip_y=True)
        corner_a = float(rgba_tr[:15, :15, 3].max())
        mod_a_mean = float(rgba_tr[:, :, 3][model_mask].mean())
        mod_a_min = float(rgba_tr[:, :, 3][model_mask].min())
        corner_sky_max_a[tag] = corner_a
        model_min_a[tag] = mod_a_min
        assert corner_a < 1e-4, f"Corner sky alpha non-zero for {tag}: {corner_a}"
        if op_pct == 50:
            assert 0.45 <= mod_a_min and mod_a_mean >= 0.50, f"Unexpected op=50 model alpha min={mod_a_min} mean={mod_a_mean}"
        elif op_pct == 100:
            assert mod_a_min > 0.98, f"Expected opaque model alpha for op=100, got {mod_a_min}"
    report["cases"]["transparent_film"] = {
        "status": "passed",
        "corner_sky_max_alpha": corner_sky_max_a,
        "model_min_alpha": model_min_a,
    }

    # -------------------------------------------------------------------------
    # Case 6: Color Management (srgb_to_linear parity) & PresentPass OCIO Check
    # -------------------------------------------------------------------------
    out_srgb = pipeline.render(_build_frame(
        w1, h1, st_cm, ls_cm,
        PaperCompositeParams.from_preset_dict({**cfg_cm, "opacity": 50}, transparent=True, output_linear=False),
        vp1,
    ))
    rgba_srgb = pipeline.readback_rgba(out_srgb.final_canvas, flip_y=False)

    out_lin = pipeline.render(_build_frame(
        w1, h1, st_cm, ls_cm,
        PaperCompositeParams.from_preset_dict({**cfg_cm, "opacity": 50}, transparent=True, output_linear=True),
        vp1,
    ))
    rgba_lin = pipeline.readback_rgba(out_lin.final_canvas, flip_y=False)
    expected_lin_rgb = srgb_to_linear_np(rgba_srgb[:, :, :3])
    srgb_lin_err = float(np.abs(rgba_lin[:, :, :3] - expected_lin_rgb).max())
    assert srgb_lin_err < 0.004, f"Shader vs NumPy srgb_to_linear mismatch: {srgb_lin_err}"

    # PresentPass onto an RGBA32F background buffer + OCIO Standard / AgX verify
    present_target = gpu.types.GPUTexture((w1, h1), format="RGBA32F")
    present_fb = gpu.types.GPUFrameBuffer(color_slots=[present_target])
    bg = np.array((0.1, 0.3, 0.7), dtype=np.float32)
    with present_fb.bind():
        gpu.state.viewport_set(0, 0, w1, h1)
        present_fb.clear(color=(float(bg[0]), float(bg[1]), float(bg[2]), 1.0))
        st_before = (gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get())
        pipeline.present(out_lin)
        st_after = (gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get())
        actual_comp = np.asarray(present_fb.read_color(0, 0, w1, h1, 4, 0, "FLOAT")).reshape(h1, w1, 4)
    assert st_before == st_after, f"PresentPass mutated GPU state: {st_before} vs {st_after}"
    expected_comp = rgba_lin[:, :, :3] * rgba_lin[:, :, 3:4] + bg[None, None, :] * (1.0 - rgba_lin[:, :, 3:4])
    present_linear_err = float(np.abs(actual_comp[:, :, :3] - expected_comp).max())
    assert present_linear_err < 0.003, f"PresentPass premul composition error {present_linear_err}"

    # Verify OCIO display transform produces matching display colors without double gamma
    config = ocio.GetCurrentConfig()
    role = config.getRoleColorSpace(ocio.ROLE_SCENE_LINEAR)
    scene_disp = bpy.context.scene.display_settings.display_device
    dv = ocio.DisplayViewTransform()
    dv.setSrc(role)
    dv.setDisplay(scene_disp)
    dv.setView("AgX")
    lk = ocio.LookTransform()
    lk.setSrc(role)
    lk.setDst(role)
    lk.setLooks("AgX - Medium High Contrast")
    grp = ocio.GroupTransform()
    grp.appendTransform(lk)
    grp.appendTransform(dv)
    cpu_proc = config.getProcessor(grp).getDefaultCPUProcessor()
    disp_actual = np.ascontiguousarray(actual_comp, dtype=np.float32).copy()
    disp_expect = np.concatenate([expected_comp, np.ones((h1, w1, 1), dtype=np.float32)], axis=2)
    cpu_proc.applyRGBA(disp_actual.reshape(-1, 4))
    cpu_proc.applyRGBA(disp_expect.reshape(-1, 4))
    agx_err = float(np.abs(disp_actual[:, :, :3] - disp_expect[:, :, :3]).max())
    assert agx_err < 0.004, f"AgX display error {agx_err}"
    report["cases"]["color_management_and_present"] = {
        "status": "passed",
        "srgb_to_linear_max_err": srgb_lin_err,
        "present_scene_linear_err": present_linear_err,
        "agx_display_err": agx_err,
        "gpu_state_restored": st_before == st_after,
    }

    # -------------------------------------------------------------------------
    # Case 7: All 6 artistic presets through full Phase 4 pipeline
    # -------------------------------------------------------------------------
    preset_names = ("ink", "grey_marker", "colour_marker", "watercolour", "hatched", "contrast")
    preset_imgs = {}
    for pname in preset_names:
        pcfg = presets.apply_preset(dict(presets.DEFAULTS), pname)
        out_pr = pipeline.render(_build_frame(
            w1, h1,
            RegionalStyleParams.from_preset_dict(pcfg),
            LineStyleParams.from_preset_dict(pcfg),
            PaperCompositeParams.from_preset_dict(pcfg, output_linear=True),
            vp1,
        ))
        arr = pipeline.readback_rgba(out_pr.final_canvas, flip_y=True)[:, :, :3]
        assert np.all(np.isfinite(arr))
        preset_imgs[pname] = arr

    min_p_diff = 1.0
    for i in range(len(preset_names)):
        for j in range(i + 1, len(preset_names)):
            d = float(np.abs(preset_imgs[preset_names[i]] - preset_imgs[preset_names[j]]).mean())
            min_p_diff = min(min_p_diff, d)
    assert min_p_diff > 0.003, f"Expected all 6 Phase 4 presets visually distinct, got {min_p_diff}"
    report["cases"]["presets_parity_6_styles"] = {"status": "passed", "min_pairwise_mean_diff": min_p_diff}

    # -------------------------------------------------------------------------
    # Case 8: 1080p 12-Instance Warm 10-Frame Benchmark (zero full readbacks)
    # -------------------------------------------------------------------------
    _populate_bench_scene()
    wb, hb = 1920, 1080
    vpb = _persp_gl(45.0, wb / float(hb), 0.5, 60.0) @ view
    bench_results = {}
    for pname in ("ink", "colour_marker", "watercolour"):
        pcfg = presets.apply_preset(dict(presets.DEFAULTS), pname)
        st_b = RegionalStyleParams.from_preset_dict(pcfg)
        ls_b = LineStyleParams.from_preset_dict(pcfg)
        pa_b = PaperCompositeParams.from_preset_dict(pcfg, output_linear=True)
        for _ in range(2):
            f_in = _build_frame(wb, hb, st_b, ls_b, pa_b, vpb)
            out_b = pipeline.render(f_in)
            _ = pipeline.readback_pixel_sync(out_b.final_canvas)

        times_ms = []
        last_exec = 0
        for _ in range(10):
            t0 = perf_counter()
            f_in = _build_frame(wb, hb, st_b, ls_b, pa_b, vpb)
            out_b = pipeline.render(f_in)
            _ = pipeline.readback_pixel_sync(out_b.final_canvas)
            times_ms.append((perf_counter() - t0) * 1000.0)
            last_exec = out_b.passes_executed
        mean_ms = float(sum(times_ms) / len(times_ms))
        assert mean_ms <= 16.7, f"1080p {pname} exceeded 16.7 ms budget: {mean_ms:.2f} ms"
        bench_results[pname] = {
            "mean_ms": round(mean_ms, 3),
            "min_ms": round(min(times_ms), 3),
            "max_ms": round(max(times_ms), 3),
            "passes_executed": last_exec,
        }
    report["cases"]["benchmark_1080p_12inst_10pass"] = {"status": "passed", "target_budget_ms": 16.7, "styles": bench_results}
    report["status"] = "passed"
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    present_fb = None
    present_target = None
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
        pipeline = None
    gc.collect()
    (out_dir / "nextgen-phase4-smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("NEXTGEN_PHASE4_SMOKE=" + json.dumps(report), flush=True)

sys.exit(0 if report["status"] == "passed" else 1)
