"""Phase 2 headless unit tests: Reversed-Z math, light matrix, Hi-Z sizes, materials, and graph wiring."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from croquis_blender.core import palette, presets
from croquis_blender.renderer import (
    BlasPool,
    DeviceCaps,
    ResourcePool,
    TlasInstance,
    TlasScene,
)
from croquis_blender.renderer.passes import (
    GBufferDrawGroup,
    Phase2FrameInput,
    Phase2Pipeline,
    RegionalStyleParams,
    build_flat_mesh_batch,
    build_reversed_z_matrix,
    compute_hiz_mip_sizes,
    compute_light_direction,
    compute_light_matrix,
    compute_wall_floor_angles,
    pack_material_table,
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


def _ortho_gl(half_w: float, half_h: float, near: float, far: float) -> np.ndarray:
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 1.0 / half_w
    m[1, 1] = 1.0 / half_h
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    m[3, 3] = 1.0
    return m


def _project_z(mat: np.ndarray, z_eye: float) -> tuple[float, float]:
    clip = mat @ np.array([0.0, 0.0, z_eye, 1.0], dtype=np.float64)
    z_ndc = float(clip[2] / clip[3])
    hw_depth = z_ndc * 0.5 + 0.5
    return z_ndc, hw_depth


def test_reversed_z_matrix_persp_and_ortho() -> None:
    near, far = 0.5, 100.0
    for proj in (_persp_gl(60.0, 16.0 / 9.0, near, far), _ortho_gl(10.0, 10.0, near, far)):
        rev = build_reversed_z_matrix(proj)
        z_near, d_near = _project_z(rev, -near)
        z_mid, d_mid = _project_z(rev, -10.0)
        z_far, d_far = _project_z(rev, -far)
        assert abs(z_near - 1.0) < 1e-5
        assert abs(d_near - 1.0) < 1e-5
        assert abs(z_far - (-1.0)) < 1e-5
        assert abs(d_far - 0.0) < 1e-5
        assert d_near > d_mid > d_far


def test_compute_light_matrix_bounds_and_order() -> None:
    bmin = (-5.0, 2.0, -1.0)
    bmax = (7.0, 8.0, 9.0)
    light_dir = compute_light_direction((0.0, 1.0, -0.2), (0.0, 0.2, 1.0), kind="classic")
    assert abs(float(np.linalg.norm(light_dir)) - 1.0) < 1e-5

    lmat, texel = compute_light_matrix(bmin, bmax, light_dir, map_size=1024)
    assert texel > 0.0
    corners = np.array([[x, y, z, 1.0] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])])
    clip = corners @ lmat.T
    ndc = clip[:, :3] / clip[:, 3:4]
    assert np.all(ndc >= -1.001) and np.all(ndc <= 1.001)

    center = np.array([1.0, 5.0, 4.0], dtype=np.float64)
    p_closer = np.append(center + light_dir * 2.0, 1.0)
    p_farther = np.append(center - light_dir * 2.0, 1.0)
    z_closer = float((lmat @ p_closer)[2])
    z_farther = float((lmat @ p_farther)[2])
    assert z_closer > z_farther


def test_compute_hiz_mip_sizes() -> None:
    sizes_1080p = compute_hiz_mip_sizes(1920, 1080)
    assert sizes_1080p[0] == (960, 540)
    assert sizes_1080p[-1] == (1, 1)

    sizes_npot = compute_hiz_mip_sizes(137, 91)
    assert sizes_npot == [(69, 46), (35, 23), (18, 12), (9, 6), (5, 3), (3, 2), (2, 1), (1, 1)]
    assert compute_hiz_mip_sizes(1, 1) == [(1, 1)]


def test_pack_material_table_and_presets() -> None:
    brick = palette.MARKERS[0]
    sky = palette.MARKERS[14]
    mat_tbl = pack_material_table([
        ((brick[0] / 255.0, brick[1] / 255.0, brick[2] / 255.0), None),
        ((sky[0] / 255.0, sky[1] / 255.0, sky[2] / 255.0), 0.72),
        (None, None),
        ((0.1, 0.1, 0.1), None),
    ])
    assert int(mat_tbl[0]["marker_idx_plus_1"]) == 1
    assert int(mat_tbl[1]["marker_idx_plus_1"]) == 15
    assert abs(float(mat_tbl[1]["tone"]) - 0.72) < 1e-6
    assert int(mat_tbl[2]["marker_idx_plus_1"]) == 0
    assert float(mat_tbl[2]["tone"]) < 0.0
    assert float(mat_tbl[3]["tone"]) < 0.42

    seen_modes = set()
    for name in ("ink", "grey_marker", "colour_marker", "watercolour", "hatched", "contrast"):
        st = RegionalStyleParams.from_preset_dict(presets.apply_preset(dict(presets.DEFAULTS), name))
        seen_modes.add((st.technique, st.colour_mode, st.hatching, st.fill_enabled))
        if name == "ink":
            assert st.fill_enabled is False and st.hatching is False
        elif name == "contrast":
            assert st.fill_enabled is True and st.is_contrast is True
        elif name == "hatched":
            assert st.fill_enabled is False and st.hatching is True
        elif name == "watercolour":
            assert st.technique == "watercolour" and st.hatching is True
    assert len(seen_modes) == 6


def test_phase2_pipeline_graph_shadow_culling_and_wall_floor_angles() -> None:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    tris = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.uint32)
    pool = ResourcePool()
    blas_pool = BlasPool(pool)
    blas = blas_pool.get_or_build("tet", 1, verts, tris)
    batch = build_flat_mesh_batch(blas)
    assert batch.vertex_count == 6 and batch.triangle_count == 2

    tlas = TlasScene(blas_pool, pool)
    tlas.add_instance(TlasInstance("tet", np.eye(4, dtype=np.float32), object_id=1))
    proj = _persp_gl(45.0, 16.0 / 9.0, 0.2, 50.0)
    # Camera looking toward (0,0,0) from (0,-5,2) -> simple translate view
    view = np.eye(4, dtype=np.float32)
    view[2, 3] = -6.0
    vp = proj @ view
    w_ang, f_ang = compute_wall_floor_angles(vp, (0.0, 0.0, 0.0), 320, 240)
    assert math.isfinite(w_ang) and math.isfinite(f_ang)

    caps = DeviceCaps(backend="headless", has_gpu=False)
    pipe = Phase2Pipeline(caps=caps, pool=pool)
    try:
        frame_no_shadow = Phase2FrameInput(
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
            style=RegionalStyleParams.from_preset_dict(
                {**presets.apply_preset(dict(presets.DEFAULTS), "colour_marker"), "shadows": False}
            ),
        )
        out0 = pipe.render(frame_no_shadow)
        assert out0.passes_culled == ("shadow_map",)
        assert out0.shadow_map is None

        allocs_after_first = pool.stats()["allocations"]
        frame_shadow = Phase2FrameInput(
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
            style=RegionalStyleParams.from_preset_dict(
                presets.apply_preset(dict(presets.DEFAULTS), "colour_marker")
            ),
        )
        out1 = pipe.render(frame_shadow)
        assert out1.passes_culled == ()
        assert out1.shadow_map is not None
        # No new texture allocations needed on identical-size second frame
        assert pool.stats()["allocations"] == allocs_after_first
    finally:
        pipe.close()
