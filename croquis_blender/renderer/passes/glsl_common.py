"""Shared GLSL snippets, palette constants, math transforms, and mesh batch helpers for Phase 2."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Sequence
import numpy as np

from ...core.palette import MARKERS, nearest_marker
from ..scene.blas_pool import BlasEntry

# Artistic constants mirrored from croquis_blender/core/{marker,watercolour,drawing}.py
LIGHT_GREY = (196, 190, 181)
DARK_GREY = (150, 144, 136)
SHADOW_GREY = (140, 148, 160)
CONTRAST_DARK = (92, 90, 88)
CONTRAST_SHADOW = (70, 74, 84)
SHADE_WASH = (128, 134, 158)
SHADOW_WASH = (96, 108, 160)
TONE_WASH = (118, 116, 112)
CONTRAST_WASH = (70, 72, 82)
INK_COLOR = (29, 26, 23)
PAPER_COLOR = (247, 243, 234)
DARK_TONE = 0.42
MID_TONE = 0.68

# Phase 3 edge / segment / stroke bitflags
EDGE_FLAG_BOUNDARY = 1
EDGE_FLAG_HARD = 2
EDGE_FLAG_FLAT = 4
EDGE_FLAG_MATERIAL_SEAM = 8

RAW_SEG_FLAG_OUTLINE = 1
RAW_SEG_FLAG_END0_CORNER = 2
RAW_SEG_FLAG_END1_CORNER = 4
RAW_SEG_FLAG_GROUND = 64

STROKE_FLAG_OUTLINE = 1
STROKE_FLAG_DOUBLE = 2
STROKE_FLAG_CONSTRUCTION = 4
STROKE_FLAG_GROUND = 8

# 32-byte GPU material record matching GLSL MaterialGpu struct
MATERIAL_GPU_DTYPE = np.dtype(
    [
        ("albedo", np.float32, (3,)),
        ("tone", np.float32),
        ("marker_idx_plus_1", np.uint32),
        ("flags", np.uint32),
        ("pad0", np.uint32),
        ("pad1", np.uint32),
    ],
    align=True,
)
assert MATERIAL_GPU_DTYPE.itemsize == 32


GLSL_STRUCT_TLAS = """
struct TlasInstanceGpu {
    mat4 model;
    vec3 world_min;
    uint object_id;
    vec3 world_max;
    uint material_id;
    uint blas_index;
    uint instance_index;
    float distance_to_cam;
    float lod_fade;
};
"""

GLSL_STRUCT_MATERIAL = """
struct MaterialGpu {
    vec4 albedo_tone;
    uvec4 meta;
};
"""

GLSL_PRNG_AND_NOISE = """
uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float hash_u2(ivec2 p, uint seed) {
    uint h = pcg_hash(uint(p.x) * 374761393u ^ uint(p.y) * 668265263u ^ seed * 1442695041u);
    return float(h & 0x00FFFFFFu) / 16777215.0;
}

float smooth_value_noise(vec2 p, float cell, uint seed) {
    float c = max(cell, 1e-4);
    vec2 g = p / c;
    ivec2 i0 = ivec2(floor(g));
    vec2 f = fract(g);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash_u2(i0, seed);
    float b = hash_u2(i0 + ivec2(1, 0), seed);
    float c0 = hash_u2(i0 + ivec2(0, 1), seed);
    float d = hash_u2(i0 + ivec2(1, 1), seed);
    return mix(mix(a, b, u.x), mix(c0, d, u.x), u.y);
}
"""

GLSL_OCT_NORMAL_AND_PLANE = """
vec2 oct_wrap(vec2 v) {
    vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    return (1.0 - abs(v.yx)) * s;
}

uint pack_oct_normal(vec3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.xy / max(l1, 1e-12);
    if (n.z < 0.0) {
        p = oct_wrap(p);
    }
    vec2 sn = clamp(p, vec2(-1.0), vec2(1.0)) * 32767.0;
    ivec2 q = ivec2(round(sn));
    return (uint(q.x) & 0xFFFFu) | ((uint(q.y) & 0xFFFFu) << 16u);
}

vec3 unpack_oct_normal(uint packed_val) {
    int ix = int(packed_val & 0xFFFFu);
    int iy = int((packed_val >> 16u) & 0xFFFFu);
    if (ix >= 32768) ix -= 65536;
    if (iy >= 32768) iy -= 65536;
    vec2 f = vec2(float(ix), float(iy)) / 32767.0;
    vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = clamp(-n.z, 0.0, 1.0);
    n.x += (n.x >= 0.0 ? -t : t);
    n.y += (n.y >= 0.0 ? -t : t);
    return normalize(n);
}

uint compute_plane_hash(vec3 n, vec3 world_pos) {
    float dist = dot(n, world_pos);
    ivec4 q = ivec4(
        int(round(n.x * 50.0)),
        int(round(n.y * 50.0)),
        int(round(n.z * 50.0)),
        int(round(dist * 20.0))
    );
    uint h = pcg_hash(uint(q.x));
    h = pcg_hash(h ^ uint(q.y));
    h = pcg_hash(h ^ uint(q.z));
    h = pcg_hash(h ^ uint(q.w));
    return h;
}
"""


def _build_glsl_palette() -> str:
    lines = ["vec3 marker_rgb(uint idx) {"]
    for i, (r, g, b) in enumerate(MARKERS):
        cond = "if" if i == 0 else "else if"
        lines.append(
            f"    {cond} (idx == {i}u) return vec3({r / 255.0:.6f}, {g / 255.0:.6f}, {b / 255.0:.6f});"
        )
    lines.append("    return vec3(1.0);")
    lines.append("}")
    return "\n".join(lines)


GLSL_PALETTE_AND_CONSTANTS = (
    f"const float DARK_TONE = {DARK_TONE:.4f};\n"
    f"const float MID_TONE = {MID_TONE:.4f};\n"
    f"const vec3 LIGHT_GREY = vec3({LIGHT_GREY[0]/255.0:.6f}, {LIGHT_GREY[1]/255.0:.6f}, {LIGHT_GREY[2]/255.0:.6f});\n"
    f"const vec3 DARK_GREY = vec3({DARK_GREY[0]/255.0:.6f}, {DARK_GREY[1]/255.0:.6f}, {DARK_GREY[2]/255.0:.6f});\n"
    f"const vec3 SHADOW_GREY = vec3({SHADOW_GREY[0]/255.0:.6f}, {SHADOW_GREY[1]/255.0:.6f}, {SHADOW_GREY[2]/255.0:.6f});\n"
    f"const vec3 CONTRAST_DARK = vec3({CONTRAST_DARK[0]/255.0:.6f}, {CONTRAST_DARK[1]/255.0:.6f}, {CONTRAST_DARK[2]/255.0:.6f});\n"
    f"const vec3 CONTRAST_SHADOW = vec3({CONTRAST_SHADOW[0]/255.0:.6f}, {CONTRAST_SHADOW[1]/255.0:.6f}, {CONTRAST_SHADOW[2]/255.0:.6f});\n"
    f"const vec3 SHADE_WASH = vec3({SHADE_WASH[0]/255.0:.6f}, {SHADE_WASH[1]/255.0:.6f}, {SHADE_WASH[2]/255.0:.6f});\n"
    f"const vec3 SHADOW_WASH = vec3({SHADOW_WASH[0]/255.0:.6f}, {SHADOW_WASH[1]/255.0:.6f}, {SHADOW_WASH[2]/255.0:.6f});\n"
    f"const vec3 TONE_WASH = vec3({TONE_WASH[0]/255.0:.6f}, {TONE_WASH[1]/255.0:.6f}, {TONE_WASH[2]/255.0:.6f});\n"
    f"const vec3 CONTRAST_WASH = vec3({CONTRAST_WASH[0]/255.0:.6f}, {CONTRAST_WASH[1]/255.0:.6f}, {CONTRAST_WASH[2]/255.0:.6f});\n"
    f"const vec3 INK_COLOR = vec3({INK_COLOR[0]/255.0:.6f}, {INK_COLOR[1]/255.0:.6f}, {INK_COLOR[2]/255.0:.6f});\n"
    + _build_glsl_palette()
)


def build_reversed_z_matrix(view_proj_gl: np.ndarray) -> np.ndarray:
    """Flip row 2 of a standard [-1, 1] clip matrix so near=+1 (depth=1.0) and far=-1 (depth=0.0)."""
    m = np.array(view_proj_gl, dtype=np.float32, copy=True).reshape(4, 4)
    m[2, :] = -m[2, :]
    return np.ascontiguousarray(m, dtype=np.float32)


def compute_light_direction(
    cam_forward: Sequence[float],
    cam_up: Sequence[float],
    *,
    kind: str = "classic",
    sun_dir: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute world-space unit vector pointing toward the light (matching core/marker.py)."""
    if kind == "sun" and sun_dir is not None:
        v = np.asarray(sun_dir, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            return (v / n).astype(np.float32)

    fwd = np.asarray(cam_forward, dtype=np.float64).reshape(3)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    up = np.asarray(cam_up, dtype=np.float64).reshape(3)
    up /= max(float(np.linalg.norm(up)), 1e-12)
    right = np.cross(fwd, up)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    v = -0.62 * right + 0.70 * up - 0.35 * fwd
    v /= max(float(np.linalg.norm(v)), 1e-12)
    return v.astype(np.float32)


def compute_light_matrix(
    aabb_min: Sequence[float],
    aabb_max: Sequence[float],
    light_dir: Sequence[float],
    *,
    map_size: int = 1024,
) -> tuple[np.ndarray, float]:
    """Build parallel ortho light matrix in Reversed-Z [-1, 1] framing the world AABB."""
    bmin = np.asarray(aabb_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(aabb_max, dtype=np.float64).reshape(3)
    xs = (bmin[0], bmax[0])
    ys = (bmin[1], bmax[1])
    zs = (bmin[2], bmax[2])
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)

    L = np.asarray(light_dir, dtype=np.float64).reshape(3)
    L /= max(float(np.linalg.norm(L)), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(L[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, L)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(L, u)

    su = corners @ u
    sv = corners @ v
    sd = corners @ L
    cu = 0.5 * (su.min() + su.max())
    cv = 0.5 * (sv.min() + sv.max())
    cd = 0.5 * (sd.min() + sd.max())
    hu = max(0.5 * (su.max() - su.min()), 1e-4) * 1.02
    hv = max(0.5 * (sv.max() - sv.min()), 1e-4) * 1.02
    hd = max(0.5 * (sd.max() - sd.min()), 1e-4) * 1.05

    # Standard ortho maps z toward -L in [-1, 1]; Reversed-Z makes closer-to-light (+L) -> +1.0!
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, :3], m[0, 3] = u / hu, -cu / hu
    m[1, :3], m[1, 3] = v / hv, -cv / hv
    m[2, :3], m[2, 3] = L / hd, -cd / hd
    m[3, 3] = 1.0
    texel = max(hu, hv) * 2.0 / float(max(1, map_size))
    return np.ascontiguousarray(m, dtype=np.float32), float(texel)


def compute_wall_floor_angles(
    view_proj_gl: np.ndarray,
    target_pos: Sequence[float],
    width: int,
    height: int,
) -> tuple[float, float]:
    """Compute bottom-up screen stroke angles (radians) for walls (+Z) and floors (flattest X/Y)."""
    vp = np.asarray(view_proj_gl, dtype=np.float64).reshape(4, 4)
    p = np.asarray(target_pos, dtype=np.float64).reshape(3)

    def _angle_for(d: np.ndarray) -> float | None:
        pts = np.array([[p[0], p[1], p[2], 1.0], [p[0] + d[0], p[1] + d[1], p[2] + d[2], 1.0]])
        c = pts @ vp.T
        if np.any(c[:, 3] <= 1e-9):
            return None
        ndc = c[:, :2] / c[:, 3:4]
        sx = (ndc[:, 0] * 0.5 + 0.5) * width
        sy = (ndc[:, 1] * 0.5 + 0.5) * height
        return math.atan2(sy[1] - sy[0], sx[1] - sx[0])

    up = _angle_for(np.array([0.0, 0.0, 1.0]))
    wall = up if up is not None else math.pi * 0.5
    cands = [a for a in (_angle_for(np.array([1.0, 0.0, 0.0])), _angle_for(np.array([0.0, 1.0, 0.0]))) if a is not None]
    floor = min(cands, key=lambda a: abs(math.sin(a))) if cands else 0.0
    return float(wall), float(floor)


def compute_hiz_mip_sizes(width: int, height: int) -> list[tuple[int, int]]:
    """Return Hi-Z mip dimensions down to 1x1 using conservative ceil-half sizing."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Hi-Z dimensions must be positive, got {(width, height)}")
    sizes: list[tuple[int, int]] = []
    w, h = int(width), int(height)
    while w > 1 or h > 1:
        w = max(1, (w + 1) // 2)
        h = max(1, (h + 1) // 2)
        sizes.append((w, h))
    if not sizes:
        sizes.append((1, 1))
    return sizes


def pack_material_table(
    materials: Sequence[tuple[tuple[float, float, float] | None, float | None]],
) -> np.ndarray:
    """Pack `(rgb_0_to_1, optional_tone)` list into GPU-ready 32-byte `MATERIAL_GPU_DTYPE` array."""
    if not materials:
        arr = np.zeros((1,), dtype=MATERIAL_GPU_DTYPE)
        arr[0]["albedo"] = (0.8, 0.8, 0.8)
        arr[0]["tone"] = -1.0
        return arr

    arr = np.zeros((len(materials),), dtype=MATERIAL_GPU_DTYPE)
    for idx, (rgb, explicit_tone) in enumerate(materials):
        if rgb is None:
            arr[idx]["albedo"] = (1.0, 1.0, 1.0)
            arr[idx]["tone"] = -1.0 if explicit_tone is None else float(explicit_tone)
            arr[idx]["marker_idx_plus_1"] = 0
            continue
        r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        arr[idx]["albedo"] = (r, g, b)
        tone = (
            float(explicit_tone)
            if explicit_tone is not None
            else (0.2126 * r + 0.7152 * g + 0.0722 * b)
        )
        arr[idx]["tone"] = tone
        m_idx = nearest_marker((r, g, b))
        arr[idx]["marker_idx_plus_1"] = 0 if m_idx < 0 else (int(m_idx) + 1)
    return arr


@dataclass
class FlatMeshBatch:
    """Flat-shaded expanded triangle mesh batch ready for GBuffer & Shadow instanced draws."""

    mesh_key: str
    version: int
    vertex_count: int
    triangle_count: int
    batch: Any
    vbo: Any

    def close(self) -> None:
        self.batch = None
        self.vbo = None


def build_flat_mesh_batch(
    blas: BlasEntry,
    *,
    tri_material_ids: np.ndarray | None = None,
) -> FlatMeshBatch:
    """Expand indexed BLAS triangles to non-indexed F32 vertices with face normals and metadata."""
    t_count = int(blas.triangle_count)
    if t_count == 0:
        return FlatMeshBatch(blas.mesh_key, blas.version, 0, 0, None, None)

    v = blas.vertices
    tris = blas.triangles
    p0 = v[tris[:, 0]]
    p1 = v[tris[:, 1]]
    p2 = v[tris[:, 2]]
    fn = np.cross((p1 - p0).astype(np.float64), (p2 - p0).astype(np.float64))
    ln = np.linalg.norm(fn, axis=1)
    ln = np.where(ln > 1e-12, ln, 1.0)
    fn = (fn / ln[:, None]).astype(np.float32)

    flat_pos = np.stack([p0, p1, p2], axis=1).reshape(-1, 3).astype(np.float32)
    flat_nrm = np.repeat(fn, 3, axis=0).astype(np.float32)

    tri_ids = np.repeat(np.arange(t_count, dtype=np.float32), 3)
    if tri_material_ids is None:
        mat_ids = np.zeros(t_count * 3, dtype=np.float32)
    else:
        mat_ids = np.repeat(np.asarray(tri_material_ids, dtype=np.float32).reshape(t_count), 3)
    flat_meta = np.stack([tri_ids, mat_ids], axis=1).astype(np.float32)

    try:
        import gpu  # type: ignore
    except ImportError:
        return FlatMeshBatch(
            blas.mesh_key,
            blas.version,
            t_count * 3,
            t_count,
            None,
            (flat_pos, flat_nrm, flat_meta),
        )

    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
    fmt.attr_add(id="normal", comp_type="F32", len=3, fetch_mode="FLOAT")
    fmt.attr_add(id="face_meta", comp_type="F32", len=2, fetch_mode="FLOAT")
    vbo = gpu.types.GPUVertBuf(fmt, t_count * 3)
    vbo.attr_fill(id="pos", data=np.ascontiguousarray(flat_pos))
    vbo.attr_fill(id="normal", data=np.ascontiguousarray(flat_nrm))
    vbo.attr_fill(id="face_meta", data=np.ascontiguousarray(flat_meta))
    batch = gpu.types.GPUBatch(type="TRIS", buf=vbo)
    return FlatMeshBatch(blas.mesh_key, blas.version, t_count * 3, t_count, batch, vbo)


def create_fullscreen_quad_batch() -> tuple[Any, Any]:
    """Create a 6-vertex `[0, 1]^2` quad GPUBatch for fullscreen clear/graphics passes."""
    coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    try:
        import gpu  # type: ignore
    except ImportError:
        return None, coords

    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="pos", comp_type="F32", len=2, fetch_mode="FLOAT")
    vbo = gpu.types.GPUVertBuf(fmt, len(coords))
    vbo.attr_fill(id="pos", data=coords)
    batch = gpu.types.GPUBatch(type="TRIS", buf=vbo)
    return batch, vbo


# -----------------------------------------------------------------------------
# Phase 3: GPU Contour Extraction, Compaction & Wavefront Brush Ribbons
# -----------------------------------------------------------------------------

GLSL_STRUCT_BLAS_EDGE = """
struct BlasEdgeGpu {
    uint v0;
    uint v1;
    uint face0;
    uint face1;
    vec3 n0;
    uint flags;
    vec3 n1;
    uint edge_seed;
};
"""

GLSL_STRUCT_RAW_SEGMENT = """
struct RawSegmentGpu {
    vec4 p0_p1;
    uint flags;
    uint seed;
    float lod_fade;
    float depth_mid;
    vec4 meta;
};
"""

GLSL_STRUCT_STROKE = """
struct StrokeGpu {
    vec4 p0_p1;
    vec4 style_a;
    vec4 style_b;
    uvec4 meta;
};
"""


@dataclass(frozen=True)
class LineStyleParams:
    """Line and composition styling parameters driving Phase 3 ink passes."""

    hand: float = 0.6
    width: float = 2.0
    profile_scale: float = 2.0
    overshoot: float = 1.0
    double_stroke: bool = True
    breaks: bool = True
    opacity: float = 0.9
    construction: bool = True
    ground: bool = False
    outlines: bool = True

    @classmethod
    def from_preset_dict(cls, settings: dict[str, Any]) -> "LineStyleParams":
        from ...core import presets as core_presets

        cleaned = core_presets.clean(settings)
        return cls(
            hand=float(cleaned["hand"]) / 100.0,
            width=float(cleaned["weight"]) / 10.0,
            profile_scale=2.0 if cleaned["outlines"] else 1.0,
            overshoot=float(cleaned["overshoot"]) / 100.0,
            double_stroke=bool(cleaned["twice"]),
            breaks=bool(cleaned["breaks"]),
            opacity=0.9,
            construction=bool(cleaned["construction"]),
            ground=bool(cleaned["ground"]),
            outlines=bool(cleaned["outlines"]),
        )

    @property
    def enabled(self) -> bool:
        return self.width > 0.0


def mark_material_seam_edges(
    edges: np.ndarray,
    tri_material_ids: np.ndarray | None,
) -> np.ndarray:
    """Return a copy of `edges` with EDGE_FLAG_MATERIAL_SEAM set across material borders."""
    out = np.array(edges, copy=True)
    if len(out) == 0 or tri_material_ids is None or len(tri_material_ids) == 0:
        return out
    f0 = out["face0"]
    f1 = out["face1"]
    interior = (f1 != np.uint32(0xFFFFFFFF)) & (f0 < len(tri_material_ids)) & (f1 < len(tri_material_ids))
    if np.any(interior):
        seams = np.zeros(len(out), dtype=bool)
        seams[interior] = tri_material_ids[f0[interior]] != tri_material_ids[f1[interior]]
        out["flags"][seams] |= np.uint32(EDGE_FLAG_MATERIAL_SEAM)
    return out


def create_ribbon_strip_batch(segments: int = 16) -> tuple[Any, Any]:
    """Create a `(segments * 6)` non-indexed unit strip GPUBatch with `a_uv = (u, side)`."""
    segs = max(1, int(segments))
    coords = np.empty((segs * 6, 2), dtype=np.float32)
    for i in range(segs):
        u0 = float(i) / float(segs)
        u1 = float(i + 1) / float(segs)
        base = i * 6
        coords[base + 0] = (u0, -1.0)
        coords[base + 1] = (u1, -1.0)
        coords[base + 2] = (u1, 1.0)
        coords[base + 3] = (u0, -1.0)
        coords[base + 4] = (u1, 1.0)
        coords[base + 5] = (u0, 1.0)

    try:
        import gpu  # type: ignore
    except ImportError:
        return None, coords

    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="a_uv", comp_type="F32", len=2, fetch_mode="FLOAT")
    vbo = gpu.types.GPUVertBuf(fmt, len(coords))
    vbo.attr_fill(id="a_uv", data=coords)
    batch = gpu.types.GPUBatch(type="TRIS", buf=vbo)
    return batch, vbo


def compute_ground_segments(
    aabb_min: Sequence[float],
    aabb_max: Sequence[float],
    ground_z: float,
    main_angle_rad: float = 0.0,
    seed: int = 23,
) -> np.ndarray:
    """Generate `(K, 2, 3)` float32 world-space ground guide segments around the footprint."""
    bmin = np.asarray(aabb_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(aabb_max, dtype=np.float64).reshape(3)
    u = np.array([math.cos(main_angle_rad), math.sin(main_angle_rad), 0.0], dtype=np.float64)
    v = np.array([-math.sin(main_angle_rad), math.cos(main_angle_rad), 0.0], dtype=np.float64)

    corners = np.array(
        [[x, y, 0.0] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1])],
        dtype=np.float64,
    )
    pu = corners @ u
    pv = corners @ v
    u0, u1 = float(pu.min()), float(pu.max())
    v0, v1 = float(pv.min()), float(pv.max())
    size = max(u1 - u0, v1 - v0, 1e-4)

    rng = random.Random(seed)
    segs: list[np.ndarray] = []
    for a0, a1, b0, b1, along, across in (
        (u0, u1, v0, v1, u, v),
        (v0, v1, u0, u1, v, u),
    ):
        for _ in range(4):
            b = rng.uniform(b0 - 0.15 * size, b1 + 0.15 * size)
            if rng.random() < 0.5:
                s0 = a1 + rng.uniform(0.02, 0.15) * size
                s1 = s0 + rng.uniform(0.25, 0.8) * size
            else:
                s1 = a0 - rng.uniform(0.02, 0.15) * size
                s0 = s1 - rng.uniform(0.25, 0.8) * size
            p0 = along * s0 + across * b
            p1 = along * s1 + across * b
            p0[2] = ground_z
            p1[2] = ground_z
            segs.append(np.stack([p0, p1], axis=0))

    return np.ascontiguousarray(np.stack(segs, axis=0), dtype=np.float32)
