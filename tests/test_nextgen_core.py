"""Phase 1 unit & parity tests for RHI, RenderGraph, BLAS/TLAS, and C++20 native ABI."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from croquis_blender.native import (
    CROQUIS_ABI_VERSION,
    EDGE_FLAG_BOUNDARY,
    EDGE_FLAG_FLAT,
    EDGE_FLAG_HARD,
    NATIVE_AVAILABLE,
    cull_and_pack_tlas,
    extract_mesh_topology,
    hash_u64,
    load_native,
    native_abi_version,
)
from croquis_blender.renderer import (
    BlasPool,
    BufferDesc,
    DeviceCaps,
    GpuTelemetry,
    GraphExecutor,
    RenderGraph,
    ResourcePool,
    ResourceUsage,
    ShaderKey,
    ShaderLibrary,
    ShaderSpec,
    TextureDesc,
    TlasInstance,
    TlasScene,
    probe_device,
)
from croquis_blender.renderer.scene import extract_frustum_planes


def _make_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    # Outward CCW triangles
    tris = np.array(
        [
            [0, 3, 2], [0, 2, 1],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.uint32,
    )
    return verts, tris


def _make_cylinder_mesh(segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Closed cylinder: hard cap rims (90 deg), smooth side quads (<30 deg), flat diagonals (0 deg)."""
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    verts = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]  # 0: bottom center, 1: top center
    for a in angles:
        verts.append([math.cos(a), math.sin(a), -1.0])
    for a in angles:
        verts.append([math.cos(a), math.sin(a), 1.0])
    tris = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0 = 2 + i
        b1 = 2 + nxt
        t0 = 2 + segments + i
        t1 = 2 + segments + nxt
        # Bottom cap (outward -Z)
        tris.append([0, b1, b0])
        # Top cap (outward +Z)
        tris.append([1, t0, t1])
        # Side quad split into 2 tris
        tris.append([b0, b1, t1])
        tris.append([b0, t1, t0])
    return np.array(verts, dtype=np.float32), np.array(tris, dtype=np.uint32)


def _make_grid_mesh(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Build (nx*ny*2) triangles on a wavy surface."""
    xs = np.linspace(-10.0, 10.0, nx + 1, dtype=np.float32)
    ys = np.linspace(-10.0, 10.0, ny + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    gz = np.sin(gx * 0.5) * np.cos(gy * 0.5)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)
    stride = nx + 1
    jj, ii = np.meshgrid(np.arange(ny, dtype=np.uint32), np.arange(nx, dtype=np.uint32), indexing="ij")
    v00 = jj * stride + ii
    v10 = v00 + 1
    v01 = v00 + stride
    v11 = v01 + 1
    t0 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
    t1 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
    tris = np.concatenate([t0, t1], axis=0).astype(np.uint32)
    return verts, tris


def _perspective_matrix_gl(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _assert_topology_parity(verts: np.ndarray, tris: np.ndarray) -> tuple[dict, dict]:
    cpp = extract_mesh_topology(verts, tris, use_native=True)
    py = extract_mesh_topology(verts, tris, use_native=False)
    assert cpp["used_native"] is True
    assert py["used_native"] is False
    np.testing.assert_allclose(cpp["aabb_min"], py["aabb_min"], atol=1e-6)
    np.testing.assert_allclose(cpp["aabb_max"], py["aabb_max"], atol=1e-6)

    ce, pe = cpp["edges"], py["edges"]
    assert len(ce) == len(pe)
    for field in ("v0", "v1", "face0", "face1", "flags", "edge_seed"):
        np.testing.assert_array_equal(ce[field], pe[field], err_msg=f"Field {field} mismatch")
    for field in ("n0_x", "n0_y", "n0_z", "n1_x", "n1_y", "n1_z"):
        np.testing.assert_allclose(ce[field], pe[field], atol=1e-6, err_msg=f"Normal {field} mismatch")
    return cpp, py


def test_device_caps_headless_fallback() -> None:
    caps = probe_device()
    assert isinstance(caps, DeviceCaps)
    assert caps.backend in ("headless", "none", "vulkan", "opengl", "metal")


def test_resource_pool_reuse_and_cleanup() -> None:
    pool = ResourcePool()
    d1 = TextureDesc(128, 64, "RGBA16F", label="gbuffer_a")
    d2 = TextureDesc(128, 64, "RGBA16F", label="gbuffer_b")
    t1 = pool.acquire_texture(d1)
    assert pool.stats()["allocations"] == 1
    pool.release_texture(t1)
    t2 = pool.acquire_texture(d2)
    assert t2 is t1
    assert pool.stats()["hits"] == 1
    assert pool.stats()["allocations"] == 1

    pbuf = pool.acquire_buffer(BufferDesc(100, usage="storage"), persistent=True)
    tbuf = pool.acquire_buffer(BufferDesc(300, usage="storage"), persistent=False)
    assert pbuf.allocated_bytes == 256
    assert tbuf.allocated_bytes == 512
    pool.release_all_transients()
    assert tbuf.in_use is False
    assert pbuf.in_use is True

    pool.clear()
    st = pool.stats()
    assert st["active_textures"] == 0
    assert st["pooled_textures"] == 0
    assert st["active_buffers"] == 0
    assert st["pooled_buffers"] == 0


def test_shader_library_key_order_and_caching() -> None:
    compiles = 0

    def mock_compiler(spec: ShaderSpec, key: ShaderKey) -> dict:
        nonlocal compiles
        compiles += 1
        return {"spec": spec, "key": key, "id": compiles}

    lib = ShaderLibrary(compiler=mock_compiler)

    @lib.register("gbuffer")
    def _build(key: ShaderKey) -> ShaderSpec:
        return ShaderSpec(stage="graphics", fragment_outs=((0, "VEC4", "out_col"),))

    k1 = ShaderKey.make("gbuffer", backend="Vulkan", defines={"A": 1, "B": 2})
    k2 = ShaderKey.make("gbuffer", backend="vulkan", defines={"B": "2", "A": "1"})
    assert k1 == k2

    s1 = lib.get(k1)
    s2 = lib.get(k2)
    assert s1 is s2
    assert compiles == 1
    assert lib.cached_count() == 1
    lib.clear()
    assert lib.cached_count() == 0


def test_render_graph_ordering_culling_and_aliasing() -> None:
    graph = RenderGraph()
    pool = ResourcePool()
    telemetry = GpuTelemetry()
    executor = GraphExecutor(pool=pool, telemetry=telemetry)

    desc = TextureDesc(256, 256, "RGBA16F")
    t_gbuf = graph.create_texture("gbuffer", desc)
    t_lit = graph.create_texture("lit", desc)
    t_dead = graph.create_texture("dead_scratch", desc)
    t_shared = graph.create_texture("shared_rw", TextureDesc(64, 64, "R32F"))
    out_target = graph.import_texture("backbuffer", desc, external_handle="OUT_TARGET", is_output=True)

    order: list[str] = []
    seen_handles: dict[str, object] = {}

    # Declare compose BEFORE its dependencies to verify topological sort.
    with graph.add_pass("compose", lambda ctx: order.append("compose")) as p:
        p.read_texture(t_lit)
        p.write_color(out_target)

    with graph.add_pass("unused_dead_pass", lambda ctx: order.append("unused_dead_pass")) as p:
        p.write_color(t_dead)

    def _fill(ctx) -> None:
        order.append("fill")
        seen_handles["t_gbuf_in_fill"] = ctx.get(t_gbuf)
        seen_handles["t_lit_in_fill"] = ctx.get(t_lit)

    with graph.add_pass("fill", _fill) as p:
        p.read_texture(t_gbuf)
        p.read_texture(t_shared)  # WAR hazard test: fill reads before writer overwrites
        p.write_color(t_lit)
        ctx_notes_unused = None  # noqa: F841

    def _gbuf(ctx) -> None:
        order.append("gbuffer")
        seen_handles["t_gbuf_in_gbuf"] = ctx.get(t_gbuf)

    with graph.add_pass("gbuffer", _gbuf) as p:
        p.write_color(t_gbuf)
        p.write_color(t_shared)

    # Pinned side-effect pass writes t_shared AFTER fill reads it.
    with graph.add_pass("overwrite_shared_war", lambda ctx: order.append("war_writer"), side_effect=True) as p:
        p.write_color(t_shared)

    compiled = graph.compile()
    assert compiled.culled_passes == ("unused_dead_pass",)
    result = executor.execute(compiled)

    assert result.passes_culled == ("unused_dead_pass",)
    assert "unused_dead_pass" not in order
    assert order.index("gbuffer") < order.index("fill") < order.index("compose")
    assert order.index("fill") < order.index("war_writer")

    # Pass 0 writes t_gbuf (lifetime 0..1), Pass 1 reads t_gbuf and writes t_lit (lifetime 1..2).
    # t_gbuf is released at end of Pass 1 and t_lit stays live until end of Pass 2; after Pass 2,
    # both reuse cleanly on a second frame without new allocations.
    assert seen_handles["t_gbuf_in_gbuf"] is seen_handles["t_gbuf_in_fill"]
    alloc_after_first = pool.stats()["allocations"]
    executor.execute(compiled)
    assert pool.stats()["allocations"] == alloc_after_first
    assert pool.stats()["hits"] >= 1
    assert telemetry.last_frame is not None
    assert telemetry.last_frame.passes_executed == 4
    assert telemetry.last_frame.passes_culled == 1


def test_render_graph_disjoint_transient_aliasing() -> None:
    graph = RenderGraph()
    pool = ResourcePool()
    executor = GraphExecutor(pool=pool)

    desc = TextureDesc(128, 128, "R32F")
    t1 = graph.create_texture("t1", desc)
    t2 = graph.create_texture("t2", desc)
    t3 = graph.create_texture("t3", desc)
    out_tex = graph.import_texture("out", desc, external_handle="EXT", is_output=True)

    handles: list[object] = []

    with graph.add_pass("p0", lambda ctx: handles.append(ctx.get(t1))) as p:
        p.write_color(t1)
    with graph.add_pass("p1", lambda ctx: handles.append((ctx.get(t1), ctx.get(t2)))) as p:
        p.read_texture(t1)
        p.write_color(t2)
    with graph.add_pass("p2", lambda ctx: handles.append((ctx.get(t2), ctx.get(t3)))) as p:
        p.read_texture(t2)
        p.write_color(t3)
    with graph.add_pass("p3", lambda ctx: handles.append(ctx.get(t3))) as p:
        p.read_texture(t3)
        p.write_color(out_tex)

    compiled = graph.compile()
    res = executor.execute(compiled)
    # Peak live transient textures at any single pass is 2 (never 3!) -> pool allocated only 2 total
    assert pool.stats()["allocations"] == 2
    assert pool.stats()["hits"] >= 1
    assert res.peak_pool_bytes == 2 * desc.estimated_bytes()
    # t3 (pass 2) must alias the exact PooledTexture instance released after t1 (pass 1)
    assert handles[0] is handles[2][1]


def test_native_dll_loaded_and_abi_parity() -> None:
    load_info = load_native(force_reload=True)
    assert load_info["available"] is True, f"Expected compiled croquis_native.dll: {load_info}"
    assert NATIVE_AVAILABLE is True
    assert native_abi_version() == CROQUIS_ABI_VERSION

    for key, seed in [(0, 0), (1, 42), (0x123456789ABCDEF0, 0xFEDCBA9876543210), (0xFFFFFFFFFFFFFFFF, 1)]:
        assert hash_u64(key, seed, use_native=True) == hash_u64(key, seed, use_native=False)


def test_mesh_topology_cube_boundary_cylinder_parity() -> None:
    # 1. Cube: 12 hard (90 deg) + 6 flat diagonals (0 deg)
    cube_v, cube_t = _make_cube_mesh()
    cpp_cube, _ = _assert_topology_parity(cube_v, cube_t)
    edges = cpp_cube["edges"]
    assert len(edges) == 18
    assert int(np.count_nonzero(edges["flags"] == EDGE_FLAG_HARD)) == 12
    assert int(np.count_nonzero(edges["flags"] == EDGE_FLAG_FLAT)) == 6
    assert int(np.count_nonzero(edges["flags"] & EDGE_FLAG_BOUNDARY)) == 0

    # 2. Boundary sheet: 2 coplanar tris -> 4 boundary + 1 flat interior diagonal
    sheet_v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    sheet_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    cpp_sheet, _ = _assert_topology_parity(sheet_v, sheet_t)
    assert len(cpp_sheet["edges"]) == 5
    assert int(np.count_nonzero(cpp_sheet["edges"]["flags"] == EDGE_FLAG_BOUNDARY)) == 4
    assert int(np.count_nonzero(cpp_sheet["edges"]["flags"] == EDGE_FLAG_FLAT)) == 1

    # 3. Cylinder (24 segments -> 15 deg smooth side edges < 30 deg, hard cap rims = 90 deg)
    cyl_v, cyl_t = _make_cylinder_mesh(24)
    cpp_cyl, _ = _assert_topology_parity(cyl_v, cyl_t)
    flags = cpp_cyl["edges"]["flags"]
    assert int(np.count_nonzero(flags == EDGE_FLAG_HARD)) == 48   # 24 top rim + 24 bottom rim
    assert int(np.count_nonzero(flags == 0)) == 24                # 24 vertical smooth edges (15 deg)
    assert int(np.count_nonzero(flags == EDGE_FLAG_FLAT)) > 0     # cap radial edges (coplanar)


def test_tlas_cull_and_pack_parity_and_lod() -> None:
    pool = ResourcePool()
    blas_pool = BlasPool(pool)
    cube_v, cube_t = _make_cube_mesh()
    blas = blas_pool.get_or_build("cube", version=1, vertices=cube_v, triangles=cube_t)
    # Cache hit on same version, miss on bumped version
    assert blas_pool.get_or_build("cube", version=1, vertices=cube_v, triangles=cube_t) is blas
    assert blas_pool.stats()["hits"] == 1

    tlas = TlasScene(blas_pool, pool)
    # Camera at origin looking down -Z (standard GL perspective)
    proj = _perspective_matrix_gl(60.0, 16.0 / 9.0, 0.5, 100.0)
    planes = extract_frustum_planes(proj)

    m_in = np.eye(4, dtype=np.float32)
    m_in[2, 3] = -10.0  # Well inside frustum, distance=10
    m_behind = np.eye(4, dtype=np.float32)
    m_behind[2, 3] = 5.0  # Behind camera (+Z), must be culled
    m_far = np.eye(4, dtype=np.float32)
    m_far[2, 3] = -50.0  # Inside frustum, distance=50 -> halfway between fade 40..60 => lod_fade=0.5

    tlas.add_instance(TlasInstance("cube", m_in, object_id=11, material_id=1, fade_start=40.0, fade_end=60.0))
    tlas.add_instance(TlasInstance("cube", m_behind, object_id=22, material_id=2))
    tlas.add_instance(TlasInstance("cube", m_far, object_id=33, material_id=3, fade_start=40.0, fade_end=60.0))

    res_cpp = tlas.cull_and_pack(planes, camera_pos=(0.0, 0.0, 0.0), use_native=True)
    res_py = tlas.cull_and_pack(planes, camera_pos=(0.0, 0.0, 0.0), use_native=False)

    assert res_cpp.visible_count == 2
    assert res_cpp.culled_count == 1
    assert res_py.visible_count == 2
    np.testing.assert_array_equal(res_cpp.packed_gpu["object_id"], np.array([11, 33], dtype=np.uint32))
    np.testing.assert_array_equal(res_cpp.packed_gpu["material_id"], res_py.packed_gpu["material_id"])
    np.testing.assert_allclose(res_cpp.packed_gpu["lod_fade"], np.array([1.0, 0.5], dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(res_cpp.packed_gpu["model_col"][0], m_in.T.reshape(16), atol=1e-6)
    np.testing.assert_allclose(res_cpp.packed_gpu["model_col"], res_py.packed_gpu["model_col"], atol=1e-6)
    np.testing.assert_allclose(res_cpp.packed_gpu["world_min"], res_py.packed_gpu["world_min"], atol=1e-5)
    np.testing.assert_allclose(res_cpp.packed_gpu["world_max"], res_py.packed_gpu["world_max"], atol=1e-5)


def test_native_topology_20k_benchmark() -> None:
    # 100x100 quads = 20,000 triangles
    verts, tris = _make_grid_mesh(100, 100)
    assert len(tris) == 20_000

    t0 = perf_counter()
    cpp_res = extract_mesh_topology(verts, tris, use_native=True)
    cpp_ms = (perf_counter() - t0) * 1000.0

    t1 = perf_counter()
    py_res = extract_mesh_topology(verts, tris, use_native=False)
    py_ms = (perf_counter() - t1) * 1000.0

    assert len(cpp_res["edges"]) == len(py_res["edges"])
    np.testing.assert_array_equal(cpp_res["edges"]["flags"], py_res["edges"]["flags"])
    assert cpp_ms < 250.0, f"Native 20k-tri extraction too slow: {cpp_ms:.2f}ms (py={py_ms:.2f}ms)"
