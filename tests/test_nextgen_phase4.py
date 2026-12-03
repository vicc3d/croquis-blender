"""Phase 4 headless unit tests: paper params, sRGB->linear, SubjectFade/Phase4 RenderGraph culling & BlenderSceneBridge."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from croquis_blender.core import paper as core_paper
from croquis_blender.core import presets
from croquis_blender.renderer import (
    PAPER_BASE_RGB,
    PAPER_KIND_IDS,
    BlasPool,
    BlenderSceneBridge,
    DeviceCaps,
    LineStyleParams,
    PaperCompositeParams,
    Phase4FrameInput,
    Phase4Pipeline,
    RegionalStyleParams,
    ResourcePool,
    srgb_to_linear_np,
)
from croquis_blender.renderer.passes import (
    ContourEdgeGroup,
    GBufferDrawGroup,
    build_flat_mesh_batch,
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


def test_paper_composite_params_and_constants() -> None:
    assert set(PAPER_KIND_IDS) == set(core_paper.PAPERS) | {"custom"}
    for kind, (_label, rgb) in core_paper.PAPERS.items():
        assert PAPER_BASE_RGB[kind] == rgb
        p = PaperCompositeParams.from_preset_dict({**presets.DEFAULTS, "paper": kind})
        assert p.paper_kind == kind

    for name in ("ink", "grey_marker", "colour_marker", "watercolour", "hatched", "contrast"):
        cfg = presets.apply_preset(dict(presets.DEFAULTS), name)
        p = PaperCompositeParams.from_preset_dict(
            cfg,
            transparent=True,
            output_linear=True,
            backrun_strength=0.75,
        )
        assert p.technique == cfg["technique"]
        assert p.colour_mode == cfg["materials"]
        assert p.unfinished == cfg["unfinished"]
        assert p.transparent is True
        assert p.output_linear is True
        assert abs(p.backrun_strength - 0.75) < 1e-6
        assert p.ink_enabled is True

    p_no_ink = PaperCompositeParams.from_preset_dict({**presets.DEFAULTS, "weight": 0, "opacity": 50}, transparent=True)
    assert p_no_ink.ink_enabled is False
    assert abs(p_no_ink.opacity - 0.5) < 1e-6


def test_srgb_to_linear_np_iec61966() -> None:
    vals = np.array([-0.2, 0.0, 0.04045, 0.1, 0.5, 0.85, 1.0], dtype=np.float32)
    out = srgb_to_linear_np(vals)
    assert out.dtype == np.float32
    assert out[0] == 0.0 and out[1] == 0.0
    assert abs(float(out[2]) - (0.04045 / 12.92)) < 1e-6
    assert abs(float(out[4]) - (((0.5 + 0.055) / 1.055) ** 2.4)) < 1e-6
    assert abs(float(out[-1]) - 1.0) < 1e-6
    assert np.all(np.diff(out[1:]) > 0.0)


def test_blas_pool_ensure_uploaded_and_replace_edges() -> None:
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    pool = ResourcePool()
    blas_pool = BlasPool(pool)
    entry = blas_pool.get_or_build("quad", 1, verts, tris, upload_to_gpu=False)
    assert entry.vertex_buffer is None
    blas_pool.ensure_uploaded(entry)
    assert entry.vertex_buffer is not None
    assert entry.edge_buffer is not None

    new_edges = np.array(entry.edges, copy=True)
    new_edges["flags"] |= np.uint32(8)
    old_edge_buf = entry.edge_buffer
    blas_pool.replace_edges(entry, new_edges)
    assert np.all((entry.edges["flags"] & 8) != 0)
    assert entry.edge_buffer is not None and entry.edge_buffer is not old_edge_buf
    blas_pool.clear()


def test_phase4_pipeline_rendergraph_culling_and_zero_churn() -> None:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.uint32)
    pool = ResourcePool()
    blas_pool = BlasPool(pool)
    blas = blas_pool.get_or_build("tet", 1, verts, tris, upload_to_gpu=False)
    batch = build_flat_mesh_batch(blas)

    vp = _persp_gl(45.0, 16.0 / 9.0, 0.2, 50.0)
    caps = DeviceCaps(backend="headless", has_gpu=False)
    pipe = Phase4Pipeline(caps=caps, pool=pool)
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

        # Full 10-pass frame
        cfg_full = presets.apply_preset(dict(presets.DEFAULTS), "colour_marker")
        out_full = pipe.render(
            Phase4FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_full),
                line_style=LineStyleParams.from_preset_dict(cfg_full),
                paper=PaperCompositeParams.from_preset_dict(cfg_full),
            )
        )
        assert out_full.passes_executed == 10
        assert out_full.passes_culled == ()
        assert out_full.paper_cache_hit is False
        assert out_full.shadow_map is not None
        assert out_full.contour is not None

        allocs_after_full = pool.stats()["allocations"]

        # Second identical-size frame reuses all pooled targets and hits paper cache
        out_reuse = pipe.render(
            Phase4FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_full),
                line_style=LineStyleParams.from_preset_dict(cfg_full),
                paper=PaperCompositeParams.from_preset_dict(cfg_full),
            )
        )
        assert out_reuse.passes_executed == 10
        assert out_reuse.paper_cache_hit is True
        assert pool.stats()["allocations"] == allocs_after_full

        # Changing paper kind misses paper cache once
        cfg_kraft = {**cfg_full, "paper": "kraft"}
        out_kraft = pipe.render(
            Phase4FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_kraft),
                line_style=LineStyleParams.from_preset_dict(cfg_kraft),
                paper=PaperCompositeParams.from_preset_dict(cfg_kraft),
            )
        )
        assert out_kraft.paper_cache_hit is False

        # Shadows disabled -> cull shadow_map only
        cfg_no_sh = {**cfg_kraft, "shadows": False}
        out_no_sh = pipe.render(
            Phase4FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_no_sh),
                line_style=LineStyleParams.from_preset_dict(cfg_no_sh),
                paper=PaperCompositeParams.from_preset_dict(cfg_no_sh),
            )
        )
        assert out_no_sh.passes_culled == ("shadow_map",)
        assert out_no_sh.shadow_map is None

        # Ink weight=0 -> cull contour_extract, wavefront_ribbon, and unused hiz pyramid
        cfg_no_ink = {**cfg_kraft, "weight": 0}
        out_no_ink = pipe.render(
            Phase4FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_no_ink),
                line_style=LineStyleParams.from_preset_dict(cfg_no_ink),
                paper=PaperCompositeParams.from_preset_dict(cfg_no_ink),
            )
        )
        assert set(out_no_ink.passes_culled) == {"hiz", "contour_extract", "wavefront_ribbon"}
        assert out_no_ink.contour is None

        # unfinished=False -> cull subject_fade cleanly
        cfg_finished = {**cfg_kraft, "unfinished": False}
        out_fin = pipe.render(
            Phase4FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_finished),
                line_style=LineStyleParams.from_preset_dict(cfg_finished),
                paper=PaperCompositeParams.from_preset_dict(cfg_finished),
            )
        )
        assert out_fin.passes_culled == ("subject_fade",)

        # ink preset (fill_enabled=False, hatching=False, unfinished=False) -> cull regional_shading + subject_fade
        cfg_ink = presets.apply_preset(dict(presets.DEFAULTS), "ink")
        out_ink = pipe.render(
            Phase4FrameInput(
                **base_kw,
                style=RegionalStyleParams.from_preset_dict(cfg_ink),
                line_style=LineStyleParams.from_preset_dict(cfg_ink),
                paper=PaperCompositeParams.from_preset_dict(cfg_ink),
            )
        )
        assert set(out_ink.passes_culled) == {"regional_shading", "subject_fade"}
    finally:
        pipe.close()


def _mock_id(kind: str, **attrs):
    ns = SimpleNamespace(bl_rna=SimpleNamespace(identifier=kind), **attrs)
    ns.original = ns
    return ns


def test_blender_scene_bridge_dirty_tracking_headless() -> None:
    pool = ResourcePool()
    bridge = BlenderSceneBridge(pool)
    try:
        # Clear initial flags for isolated update classification checks
        bridge._geometry_dirty = False
        bridge._instances_dirty = False
        bridge._materials_dirty = False
        bridge._sun_dirty = False
        bridge._synced_once = True

        # Camera/Scene/World/Collection updates do not dirty geometry/instances/materials/sun
        for kind in ("Camera", "Scene", "World", "Collection"):
            upd = SimpleNamespace(id=_mock_id(kind), is_updated_transform=True, is_updated_geometry=True, is_updated_shading=True)
            bridge.mark_depsgraph_updates([upd])
        assert not bridge.is_dirty

        # Light sets _sun_dirty only
        bridge.mark_depsgraph_updates([SimpleNamespace(id=_mock_id("Light"), is_updated_transform=True, is_updated_geometry=False, is_updated_shading=False)])
        assert bridge._sun_dirty is True
        assert not bridge._geometry_dirty and not bridge._instances_dirty and not bridge._materials_dirty
        bridge._sun_dirty = False

        # Transform-only Object sets _instances_dirty without BLAS rebuild
        mesh_data = _mock_id("Mesh")
        obj_xform = _mock_id("Object", type="MESH", data=mesh_data)
        bridge.mark_depsgraph_updates([SimpleNamespace(id=obj_xform, is_updated_transform=True, is_updated_geometry=False, is_updated_shading=False)])
        assert bridge._instances_dirty is True
        assert not bridge._geometry_dirty and not bridge._materials_dirty and not bridge._dirty_mesh_ptrs
        bridge._instances_dirty = False

        # Material + shading-only Mesh update sets _materials_dirty only (no BLAS rebuild)
        mat_id = _mock_id("Material")
        bridge.mark_depsgraph_updates([
            SimpleNamespace(id=mat_id, is_updated_geometry=False, is_updated_shading=True),
            SimpleNamespace(id=mesh_data, is_updated_geometry=False, is_updated_shading=True),
        ])
        assert bridge._materials_dirty is True
        assert not bridge._geometry_dirty and not bridge._dirty_mesh_ptrs
        bridge._materials_dirty = False

        # True Mesh geometry update flags exact mesh pointer for BLAS rebuild
        bridge.mark_depsgraph_updates([SimpleNamespace(id=mesh_data, is_updated_geometry=True, is_updated_shading=False)])
        assert bridge._geometry_dirty is True
        assert id(mesh_data) in bridge._dirty_mesh_ptrs
    finally:
        bridge.close()
