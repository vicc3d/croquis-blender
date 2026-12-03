"""ctypes ABI v1 loader for `croquis_native` with exact Python/NumPy parity fallback."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import sys
from typing import Any
import numpy as np

CROQUIS_ABI_VERSION = 1

EDGE_FLAG_BOUNDARY = 1
EDGE_FLAG_HARD = 2
EDGE_FLAG_FLAT = 4

EDGE_RECORD_DTYPE = np.dtype(
    [
        ("v0", np.uint32),
        ("v1", np.uint32),
        ("face0", np.uint32),
        ("face1", np.uint32),
        ("n0_x", np.float32),
        ("n0_y", np.float32),
        ("n0_z", np.float32),
        ("flags", np.uint32),
        ("n1_x", np.float32),
        ("n1_y", np.float32),
        ("n1_z", np.float32),
        ("edge_seed", np.uint32),
    ],
    align=True,
)

TLAS_INPUT_DTYPE = np.dtype(
    [
        ("model", np.float32, (16,)),
        ("local_min", np.float32, (3,)),
        ("local_max", np.float32, (3,)),
        ("object_id", np.uint32),
        ("material_id", np.uint32),
        ("blas_index", np.uint32),
        ("instance_flags", np.uint32),
        ("fade_start", np.float32),
        ("fade_end", np.float32),
    ],
    align=True,
)

TLAS_GPU_DTYPE = np.dtype(
    [
        ("model_col", np.float32, (16,)),
        ("world_min", np.float32, (3,)),
        ("object_id", np.uint32),
        ("world_max", np.float32, (3,)),
        ("material_id", np.uint32),
        ("blas_index", np.uint32),
        ("instance_index", np.uint32),
        ("distance_to_cam", np.float32),
        ("lod_fade", np.float32),
    ],
    align=True,
)

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LOAD_ERROR: str | None = None
NATIVE_AVAILABLE = False


def _platform_tag_and_filename() -> tuple[str, str]:
    if sys.platform.startswith("win"):
        return ("win_x64", "croquis_native.dll")
    if sys.platform == "darwin":
        return ("darwin", "croquis_native.dylib")
    return ("linux_x64", "croquis_native.so")


def _candidate_library_paths() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    plat, fname = _platform_tag_and_filename()
    candidates = [
        pkg_dir / "bin" / plat / fname,
        pkg_dir / "bin" / fname,
        repo_root / "build" / "native" / fname,
    ]
    env_override = os.environ.get("CROQUIS_NATIVE_LIB")
    if env_override:
        candidates.insert(0, Path(env_override))
    return candidates


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.croquis_abi_version.argtypes = []
    lib.croquis_abi_version.restype = ctypes.c_uint32

    lib.croquis_hash_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.croquis_hash_u64.restype = ctypes.c_uint64

    lib.croquis_extract_mesh_topology.argtypes = [
        ctypes.c_void_p,  # vertices_xyz
        ctypes.c_uint32,  # vertex_count
        ctypes.c_void_p,  # triangles_idx
        ctypes.c_uint32,  # triangle_count
        ctypes.c_float,   # cos_hard_threshold
        ctypes.c_float,   # cos_flat_threshold
        ctypes.c_void_p,  # out_edges
        ctypes.c_uint32,  # out_edge_capacity
        ctypes.POINTER(ctypes.c_uint32),  # out_edge_count
        ctypes.c_void_p,  # out_aabb_min_xyz
        ctypes.c_void_p,  # out_aabb_max_xyz
    ]
    lib.croquis_extract_mesh_topology.restype = ctypes.c_int32

    lib.croquis_cull_and_pack_tlas.argtypes = [
        ctypes.c_void_p,  # instances
        ctypes.c_uint32,  # instance_count
        ctypes.c_void_p,  # frustum_planes_24
        ctypes.c_void_p,  # camera_pos_3
        ctypes.c_void_p,  # out_visible
        ctypes.c_uint32,  # out_capacity
        ctypes.POINTER(ctypes.c_uint32),  # out_visible_count
    ]
    lib.croquis_cull_and_pack_tlas.restype = ctypes.c_int32


def load_native(*, force_reload: bool = False) -> dict[str, Any]:
    """Attempt to load `croquis_native` shared library and bind ABI v1 functions."""
    global _LIB, _LIB_PATH, _LOAD_ERROR, NATIVE_AVAILABLE
    if _LIB is not None and not force_reload:
        return {"available": True, "path": str(_LIB_PATH), "error": None}

    _LIB = None
    _LIB_PATH = None
    _LOAD_ERROR = None
    NATIVE_AVAILABLE = False

    errors: list[str] = []
    for path in _candidate_library_paths():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            abi = int(lib.croquis_abi_version())
            if abi != CROQUIS_ABI_VERSION:
                raise RuntimeError(f"ABI version mismatch: got {abi}, expected {CROQUIS_ABI_VERSION}")
            _LIB = lib
            _LIB_PATH = path
            NATIVE_AVAILABLE = True
            return {"available": True, "path": str(path), "error": None}
        except Exception as exc:
            errors.append(f"{path}: {exc!r}")

    _LOAD_ERROR = "; ".join(errors) if errors else "shared library not found"
    return {"available": False, "path": None, "error": _LOAD_ERROR}


def native_library_path() -> Path | None:
    if not NATIVE_AVAILABLE:
        load_native()
    return _LIB_PATH


def native_abi_version() -> int | None:
    if not NATIVE_AVAILABLE:
        load_native()
    if _LIB is None:
        return None
    return int(_LIB.croquis_abi_version())


def _hash_u64_py(key: int, seed: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    x = (int(key) ^ (int(seed) + 0x9E3779B97F4A7C15)) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    x = (x ^ (x >> 31)) & mask
    return x


def hash_u64(key: int, seed: int, *, use_native: bool | None = None) -> int:
    """Deterministic 64-bit SplitMix hash matching the C++ ABI v1 implementation."""
    want_native = NATIVE_AVAILABLE if use_native is None else use_native
    if want_native and _LIB is not None:
        return int(_LIB.croquis_hash_u64(int(key), int(seed)))
    return _hash_u64_py(key, seed)


def _extract_mesh_topology_py(
    verts_f32: np.ndarray,
    tris_u32: np.ndarray,
    cos_hard_threshold: float,
    cos_flat_threshold: float,
) -> dict[str, Any]:
    vertex_count = len(verts_f32)
    triangle_count = len(tris_u32)

    if vertex_count == 0:
        aabb_min = np.zeros(3, dtype=np.float32)
        aabb_max = np.zeros(3, dtype=np.float32)
    else:
        aabb_min = np.ascontiguousarray(verts_f32.min(axis=0), dtype=np.float32)
        aabb_max = np.ascontiguousarray(verts_f32.max(axis=0), dtype=np.float32)

    if triangle_count == 0 or vertex_count == 0:
        return {
            "edges": np.zeros((0,), dtype=EDGE_RECORD_DTYPE),
            "aabb_min": aabb_min,
            "aabb_max": aabb_max,
            "used_native": False,
        }

    if int(tris_u32.max()) >= vertex_count:
        raise IndexError("Triangle vertex index out of range")

    v_f64 = verts_f32.astype(np.float64)
    p0 = v_f64[tris_u32[:, 0]]
    p1 = v_f64[tris_u32[:, 1]]
    p2 = v_f64[tris_u32[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    lengths = np.linalg.norm(cross, axis=1)
    valid = lengths > 1e-12
    tri_normals = np.zeros_like(cross)
    tri_normals[valid] = cross[valid] / lengths[valid, None]

    # Build canonical undirected half-edges grouped by (key, tri_idx)
    tri_idx_col = np.repeat(np.arange(triangle_count, dtype=np.uint32), 3)
    per_tri_pairs = np.stack([
        tris_u32[:, [0, 1]],
        tris_u32[:, [1, 2]],
        tris_u32[:, [2, 0]],
    ], axis=1).reshape(-1, 2)
    u = np.minimum(per_tri_pairs[:, 0], per_tri_pairs[:, 1])
    v = np.maximum(per_tri_pairs[:, 0], per_tri_pairs[:, 1])
    keep = u != v
    if not np.any(keep):
        return {
            "edges": np.zeros((0,), dtype=EDGE_RECORD_DTYPE),
            "aabb_min": aabb_min,
            "aabb_max": aabb_max,
            "used_native": False,
        }

    u = u[keep].astype(np.uint64)
    v = v[keep].astype(np.uint64)
    tri_idx_kept = tri_idx_col[keep]
    keys = (u << np.uint64(32)) | v
    order = np.lexsort((tri_idx_kept, keys))
    keys = keys[order]
    tri_idx_kept = tri_idx_kept[order]

    # Locate unique key group boundaries
    diff = np.empty(len(keys), dtype=bool)
    diff[0] = True
    diff[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(keys)
    counts = ends - starts

    edge_count = len(starts)
    out = np.zeros((edge_count,), dtype=EDGE_RECORD_DTYPE)
    g_keys = keys[starts]
    v0_arr = (g_keys >> np.uint64(32)).astype(np.uint32)
    v1_arr = (g_keys & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    f0_arr = tri_idx_kept[starts]
    n0_f64 = tri_normals[f0_arr]

    out["v0"] = v0_arr
    out["v1"] = v1_arr
    out["face0"] = f0_arr
    out["n0_x"] = n0_f64[:, 0].astype(np.float32)
    out["n0_y"] = n0_f64[:, 1].astype(np.float32)
    out["n0_z"] = n0_f64[:, 2].astype(np.float32)

    boundary_mask = counts == 1
    out["face1"][boundary_mask] = np.uint32(0xFFFFFFFF)
    out["flags"][boundary_mask] = np.uint32(EDGE_FLAG_BOUNDARY)

    multi_mask = ~boundary_mask
    if np.any(multi_mask):
        f1_arr = tri_idx_kept[starts[multi_mask] + 1]
        n1_f64 = tri_normals[f1_arr]
        out["face1"][multi_mask] = f1_arr
        out["n1_x"][multi_mask] = n1_f64[:, 0].astype(np.float32)
        out["n1_y"][multi_mask] = n1_f64[:, 1].astype(np.float32)
        out["n1_z"][multi_mask] = n1_f64[:, 2].astype(np.float32)

        sub_counts = counts[multi_mask]
        sub_flags = np.zeros(len(f1_arr), dtype=np.uint32)

        gt2 = sub_counts > 2
        eq2 = ~gt2
        sub_flags[gt2] = EDGE_FLAG_BOUNDARY | EDGE_FLAG_HARD

        if np.any(eq2):
            f0_eq2 = f0_arr[multi_mask][eq2]
            f1_eq2 = f1_arr[eq2]
            n0_sub = n0_f64[multi_mask][eq2]
            n1_sub = n1_f64[eq2]
            inv_pair = ~(valid[f0_eq2] & valid[f1_eq2])
            dots = np.einsum("ij,ij->i", n0_sub, n1_sub)
            eq2_flags = np.zeros(len(f0_eq2), dtype=np.uint32)
            hard = inv_pair | (dots <= float(cos_hard_threshold))
            flat = (~inv_pair) & (~hard) & (dots >= float(cos_flat_threshold))
            eq2_flags[hard] = EDGE_FLAG_HARD
            eq2_flags[flat] = EDGE_FLAG_FLAT
            sub_flags[eq2] = eq2_flags

        out["flags"][multi_mask] = sub_flags

    # Deterministic uint32 SplitMix64 edge seeds
    seeds = np.fromiter(
        (
            _hash_u64_py(int(k), int(f0) ^ ((int(v0) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFF
            for k, f0, v0 in zip(g_keys, f0_arr, v0_arr)
        ),
        dtype=np.uint32,
        count=edge_count,
    )
    out["edge_seed"] = seeds

    return {
        "edges": out,
        "aabb_min": aabb_min,
        "aabb_max": aabb_max,
        "used_native": False,
    }


def extract_mesh_topology(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    hard_angle_deg: float = 30.0,
    flat_angle_deg: float = 0.5,
    use_native: bool | None = None,
) -> dict[str, Any]:
    """Extract unique classified mesh edges and AABB via C++20 DLL or NumPy fallback."""
    verts_f32 = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris_u32 = np.ascontiguousarray(triangles, dtype=np.uint32).reshape(-1, 3)
    cos_hard = math.cos(math.radians(hard_angle_deg))
    cos_flat = math.cos(math.radians(flat_angle_deg))

    want_native = NATIVE_AVAILABLE if use_native is None else bool(use_native)
    if want_native and _LIB is not None:
        tri_count = len(tris_u32)
        cap = max(1, tri_count * 3)
        out_edges = np.empty((cap,), dtype=EDGE_RECORD_DTYPE)
        out_count = ctypes.c_uint32(0)
        aabb_min = np.zeros(3, dtype=np.float32)
        aabb_max = np.zeros(3, dtype=np.float32)
        rc = _LIB.croquis_extract_mesh_topology(
            verts_f32.ctypes.data if len(verts_f32) else 0,
            ctypes.c_uint32(len(verts_f32)),
            tris_u32.ctypes.data if tri_count else 0,
            ctypes.c_uint32(tri_count),
            ctypes.c_float(cos_hard),
            ctypes.c_float(cos_flat),
            out_edges.ctypes.data,
            ctypes.c_uint32(cap),
            ctypes.byref(out_count),
            aabb_min.ctypes.data,
            aabb_max.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"croquis_extract_mesh_topology failed with code {rc}")
        return {
            "edges": np.ascontiguousarray(out_edges[: int(out_count.value)]),
            "aabb_min": aabb_min,
            "aabb_max": aabb_max,
            "used_native": True,
        }

    return _extract_mesh_topology_py(verts_f32, tris_u32, cos_hard, cos_flat)


def _cull_and_pack_tlas_py(
    inputs: np.ndarray,
    planes: np.ndarray,
    camera_pos_3: np.ndarray,
) -> np.ndarray:
    n = len(inputs)
    if n == 0:
        return np.zeros((0,), dtype=TLAS_GPU_DTYPE)

    out_records = []
    cam_x, cam_y, cam_z = float(camera_pos_3[0]), float(camera_pos_3[1]), float(camera_pos_3[2])

    for i in range(n):
        row = inputs[i]
        m = row["model"].reshape(4, 4)
        lmin = row["local_min"]
        lmax = row["local_max"]
        c = 0.5 * (lmin + lmax)
        e = 0.5 * (lmax - lmin)
        wc = m[:3, :3] @ c + m[:3, 3]
        we = np.abs(m[:3, :3]) @ e

        culled = False
        for p in range(6):
            nx, ny, nz, pd = float(planes[p, 0]), float(planes[p, 1]), float(planes[p, 2]), float(planes[p, 3])
            signed_dist = nx * float(wc[0]) + ny * float(wc[1]) + nz * float(wc[2]) + pd
            radius = abs(nx) * float(we[0]) + abs(ny) * float(we[1]) + abs(nz) * float(we[2])
            if signed_dist + radius < 0.0:
                culled = True
                break
        if culled:
            continue

        dx = float(wc[0]) - cam_x
        dy = float(wc[1]) - cam_y
        dz = float(wc[2]) - cam_z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        fade_start = float(row["fade_start"])
        fade_end = float(row["fade_end"])
        fade = 1.0
        if fade_end > fade_start:
            t = max(0.0, min(1.0, (dist - fade_start) / (fade_end - fade_start)))
            fade = 1.0 - t

        rec = np.zeros((), dtype=TLAS_GPU_DTYPE)
        rec["model_col"] = np.ascontiguousarray(m.T, dtype=np.float32).reshape(16)
        rec["world_min"] = (wc - we).astype(np.float32)
        rec["object_id"] = row["object_id"]
        rec["world_max"] = (wc + we).astype(np.float32)
        rec["material_id"] = row["material_id"]
        rec["blas_index"] = row["blas_index"]
        rec["instance_index"] = np.uint32(i)
        rec["distance_to_cam"] = np.float32(dist)
        rec["lod_fade"] = np.float32(fade)
        out_records.append(rec)

    if not out_records:
        return np.zeros((0,), dtype=TLAS_GPU_DTYPE)
    return np.ascontiguousarray(np.stack(out_records, axis=0), dtype=TLAS_GPU_DTYPE)


def cull_and_pack_tlas(
    instances: np.ndarray,
    frustum_planes: np.ndarray,
    camera_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    use_native: bool | None = None,
) -> np.ndarray:
    """Frustum-cull TLAS instances and pack std430-aligned GPU records."""
    inputs = np.ascontiguousarray(instances, dtype=TLAS_INPUT_DTYPE).reshape(-1)
    planes = np.ascontiguousarray(frustum_planes, dtype=np.float32).reshape(6, 4)
    cam = np.ascontiguousarray(camera_pos, dtype=np.float32).reshape(3)

    if len(inputs) == 0:
        return np.zeros((0,), dtype=TLAS_GPU_DTYPE)

    want_native = NATIVE_AVAILABLE if use_native is None else bool(use_native)
    if want_native and _LIB is not None:
        out_buf = np.empty((len(inputs),), dtype=TLAS_GPU_DTYPE)
        visible_count = ctypes.c_uint32(0)
        rc = _LIB.croquis_cull_and_pack_tlas(
            inputs.ctypes.data,
            ctypes.c_uint32(len(inputs)),
            planes.ctypes.data,
            cam.ctypes.data,
            out_buf.ctypes.data,
            ctypes.c_uint32(len(inputs)),
            ctypes.byref(visible_count),
        )
        if rc != 0:
            raise RuntimeError(f"croquis_cull_and_pack_tlas failed with code {rc}")
        return np.ascontiguousarray(out_buf[: int(visible_count.value)])

    return _cull_and_pack_tlas_py(inputs, planes, cam)


# Attempt best-effort automatic initialization on package import.
load_native()
