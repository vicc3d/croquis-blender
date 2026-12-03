"""Phase 3 headless unit tests: LineStyleParams, ribbon strips, seams, ground segments, and RenderGraph wiring."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from croquis_blender.core import presets
from croquis_blender.renderer import (
    BlasPool,
    DeviceCaps,
    ResourcePool,
)
from croquis_blender.renderer.passes import (
    EDGE_FLAG_MATERIAL_SEAM,
    ContourEdgeGroup,
    GBufferDrawGroup,
    LineStyleParams,
    Phase3FrameInput,
    Phase3Pipeline,
    RegionalStyleParams,
    build_flat_mesh_batch,
    compute_ground_segments,
    create_ribbon_strip_batch,
    mark_material_seam_edges,
)


def _persp_gl(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def test_line_style_params_presets_and_width_toggle() -> None:
    seen = set()
    by_name = {}
    for name in ("ink", "grey_marker", "colour_marker", "watercolour", "hatched", "contrast"):
        ls = LineStyleParams.from_preset_dict(presets.apply_preset(dict(presets.DEFAULTS), name))
        by_name[name] = ls
        seen.add((ls.double_stroke, ls.construction, ls.ground, ls.outlines))
        assert ls.enabled is True
        assert abs(ls.hand - 0.6) < 1e-6
        assert abs(ls.width - 2.0) < 1e-6
    assert len(seen) == 3
    assert by_name["hatched"].ground is True and by_name["hatched"].double_stroke is False
    assert by_name["contrast"].construction is False and by_name["contrast"].double_stroke is False

    ls_off = LineStyleParams.from_preset_dict({**presets.DEFAULTS, "weight": 0})
    assert ls_off.enabled is False


def test_ribbon_strip_batch_geometry_headless() -> None:
    batch, uv = create_ribbon_strip_batch(16)
    assert batch is None
    assert uv.shape == (96, 2)
    assert uv.dtype == np.float32
    assert np.all(uv[:, 0] >= 0.0) and np.all(uv[:, 0] <= 1.0)
    assert set(uv[:, 1].tolist()) == {-1.0, 1.0}


def test_mark_material_seam_edges_and_ground_segments() -> None:
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    pool = ResourcePool()
    blas_pool = BlasPool(pool)
    blas = blas_pool.get_or_build("quad", 1, verts, tris)

    same_mats = np.array([0, 0], dtype=np.uint32)
    edges_same = mark_material_seam_edges(blas.edges, same_mats)
    assert not np.any((edges_same["flags"] & EDGE_FLAG_MATERIAL_SEAM) != 0)

    diff_mats = np.array([0, 1], dtype=np.uint32)
    edges_diff = mark_material_seam_edges(blas.edges, diff_mats)
    # Interior shared diagonal (face1 != 0xFFFFFFFF) must be flagged as material seam
    interior = edges_diff["face1"] != np.uint32(0xFFFFFFFF)
    assert int(np.count_nonzero(interior)) == 1
    assert np.all((edges_diff["flags"][interior] & EDGE_FLAG_MATERIAL_SEAM) != 0)
    assert not np.any((edges_diff["flags"][~interior] & EDGE_FLAG_MATERIAL_SEAM) != 0)

    gsegs = compute_ground_segments((-2.0, -1.0, 0.0), (3.0, 2.0, 4.0), ground_z=0.25, main_angle_rad=0.2)
    assert gsegs.shape == (8, 2, 3)
    assert gsegs.dtype == np.float32
    assert np.all(np.isfinite(gsegs))
    assert np.allclose(gsegs[:, :, 2], 0.25)


def test_phase3_pipeline_rendergraph_culling_and_zero_churn() -> None:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.uint32)
    pool = ResourcePool()
    blas_pool = BlasPool(pool)
    blas = blas_pool.get_or_build("tet", 1, verts, tris, upload_to_gpu=False)
    batch = build_flat_mesh_batch(blas)

    vp = _persp_gl(45.0, 16.0 / 9.0, 0.2, 50.0)
    caps = DeviceCaps(backend="headless", has_gpu=False)
    pipe = Phase3Pipeline(caps=caps, pool=pool)
    try:
        base_kw = dict(
            width=128,
            height=96,
            view_proj_gl=vp,
            cam_pos=(0.0, 0.0, 6.0),
            cam_target=(0.0, 0.0, 0.0),
            cam_forward=(0.0, 0.0, -1.0),
            cam_up=(0.0, 1.0, 0.0),
            perspective=True,
            model_aabb_min=blas.aabb_min,
            model_aabb_max=blas.aabb_max,
            tlas_buffer=None,
            material_buffer=None,
            draw_groups=[GBufferDrawGroup(batch, 0, 1)],
            edge_groups=[ContourEdgeGroup(blas, 0, 1)],
        )

        # Full 8-pass frame
        cfg_full = presets.apply_preset(dict(presets.DEFAULTS), "colour_marker")
        out_full = pipe.render(
            Phase3FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_full),
                line_style=LineStyleParams.from_preset_dict(cfg_full),
            )
        )
        assert out_full.passes_executed == 8
        assert out_full.passes_culled == ()
        assert out_full.shadow_map is not None
        assert out_full.contour is not None

        allocs_after_full = pool.stats()["allocations"]

        # Second identical-size frame reuses all targets and SSBOs (0 new allocations)
        out_reuse = pipe.render(
            Phase3FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_full),
                line_style=LineStyleParams.from_preset_dict(cfg_full),
            )
        )
        assert out_reuse.passes_executed == 8
        assert pool.stats()["allocations"] == allocs_after_full

        # Shadows disabled -> cull shadow_map only
        cfg_no_sh = {**cfg_full, "shadows": False}
        out_no_sh = pipe.render(
            Phase3FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_no_sh),
                line_style=LineStyleParams.from_preset_dict(cfg_no_sh),
            )
        )
        assert out_no_sh.passes_culled == ("shadow_map",)
        assert out_no_sh.shadow_map is None

        # Ink weight=0 -> cull contour_extract and wavefront_ribbon together
        cfg_no_ink = {**cfg_full, "weight": 0}
        out_no_ink = pipe.render(
            Phase3FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_no_ink),
                line_style=LineStyleParams.from_preset_dict(cfg_no_ink),
            )
        )
        assert set(out_no_ink.passes_culled) == {"contour_extract", "wavefront_ribbon"}
        assert out_no_ink.contour is None
    finally:
        pipe.close()
