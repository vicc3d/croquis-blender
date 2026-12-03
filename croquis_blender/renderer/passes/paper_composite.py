"""Phase 4 passes: GPU paper generation/caching, subject fade reduction, pigment polish composite & OCIO present."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from ..rhi.device import DeviceCaps
from ..rhi.resource_pool import PooledBuffer, PooledTexture
from ..rhi.shader_lib import ShaderKey, ShaderLibrary, ShaderSpec
from .glsl_common import (
    GLSL_OCT_NORMAL_AND_PLANE,
    GLSL_PALETTE_AND_CONSTANTS,
    GLSL_PRNG_AND_NOISE,
    create_fullscreen_quad_batch,
)

PAPER_KIND_IDS: dict[str, int] = {
    "cream": 0,
    "white": 1,
    "kraft": 2,
    "grey": 3,
    "tracing": 4,
    "grid": 5,
    "dots": 6,
    "custom": 7,
}

PAPER_BASE_RGB: dict[str, tuple[int, int, int]] = {
    "cream": (247, 243, 234),
    "white": (252, 252, 250),
    "kraft": (198, 172, 134),
    "grey": (208, 207, 202),
    "tracing": (236, 240, 240),
    "grid": (248, 247, 242),
    "dots": (248, 247, 242),
}

PAPER_TILE_BELOW = 1000
SUBJECT_BUCKET_COUNT = 65
SUBJECT_BUCKET_WORDS = SUBJECT_BUCKET_COUNT * 5


def srgb_to_linear_np(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB floats in [0, 1] to scene-linear using the exact IEC 61966-2-1 curve."""
    c = np.maximum(np.asarray(rgb, dtype=np.float32), 0.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


@dataclass(frozen=True)
class PaperCompositeParams:
    """Configuration driving GPU paper synthesis, unfinished fade, pigment finish & color space."""

    paper_kind: str = "cream"
    paper_image: str = ""
    paper_seed: int = 7
    unfinished: bool = True
    transparent: bool = False
    opacity: float = 0.0
    technique: str = "marker"
    colour_mode: str = "colour"
    strength: float = 1.0
    ink_enabled: bool = True
    output_linear: bool = True
    backrun_strength: float = 1.0

    @classmethod
    def from_preset_dict(
        cls,
        settings: dict[str, Any],
        *,
        transparent: bool = False,
        output_linear: bool = True,
        backrun_strength: float = 1.0,
    ) -> "PaperCompositeParams":
        from ...core import presets as core_presets

        cleaned = core_presets.clean(settings)
        return cls(
            paper_kind=str(cleaned["paper"]),
            paper_image=str(cleaned["paper_image"]),
            paper_seed=7,
            unfinished=bool(cleaned["unfinished"]),
            transparent=bool(transparent),
            opacity=max(0.0, min(1.0, float(cleaned["opacity"]) / 100.0)),
            technique=str(cleaned["technique"]),
            colour_mode=str(cleaned["materials"]),
            strength=float(cleaned["strength"]) / 100.0,
            ink_enabled=float(cleaned["weight"]) > 0.0,
            output_linear=bool(output_linear),
            backrun_strength=float(backrun_strength),
        )


_GLSL_KRAFT_HELPER = """
float eval_kraft_fibres(vec2 pf, uint seed) {
    const float CELL = 26.0;
    vec2 cell_f = floor(pf / CELL);
    float acc = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            vec2 nb = cell_f + vec2(float(dx), float(dy));
            ivec2 ic = ivec2(nb);
            float r0 = hash_u2(ic, seed + 11u);
            float r1 = hash_u2(ic, seed + 23u);
            float r2 = hash_u2(ic, seed + 37u);
            float r3 = hash_u2(ic, seed + 53u);
            float r4 = hash_u2(ic, seed + 71u);
            vec2 a = (nb + vec2(r0, r1)) * CELL;
            float ang = r2 * 3.14159265;
            float flen = mix(4.0, 20.0, r3);
            vec2 b = a + vec2(cos(ang), sin(ang)) * flen;
            vec2 ab = b - a;
            float ab2 = max(dot(ab, ab), 1e-5);
            float t = clamp(dot(pf - a, ab) / ab2, 0.0, 1.0);
            float d = length(pf - (a + ab * t));
            if (d < 0.85) {
                float w = (1.0 - d / 0.85) * mix(0.3, 1.0, r4);
                acc = max(acc, w);
            }
        }
    }
    return acc;
}
"""


def _build_paper_gen_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + _GLSL_KRAFT_HELPER,),
        images=((0, "RGBA16F", "FLOAT_2D", "out_paper", ("WRITE",)),),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_kind_seed"),   # x=kind_id (0..6), y=seed
            ("VEC4", "u_base_rgb"),     # rgb=base paper 0..1, w=grid step
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                vec2 pf = vec2(float(p.x), float(p.y));
                int kind = u_kind_seed.x;
                uint seed = uint(u_kind_seed.y);

                float grain3 = (smooth_value_noise(pf, 3.0, seed) - 0.5) * 2.2;
                float tone = 1.0;
                if (kind == 2) {
                    float fibres = eval_kraft_fibres(pf, seed + 1u);
                    tone = 1.0 + 0.05 * grain3 - 0.04 * fibres;
                } else if (kind == 4) {
                    float cloud_cell = max(3.0, float(u_image_size.x) / 30.0);
                    float cloud = (smooth_value_noise(pf, cloud_cell, seed) - 0.5) * 2.2;
                    float fine = (smooth_value_noise(pf, 3.0, seed + 1u) - 0.5) * 2.2;
                    tone = 1.0 + 0.015 * fine + 0.025 * cloud;
                } else if (kind == 1) {
                    tone = 1.0 + 0.015 * grain3;
                } else {
                    tone = 1.0 + 0.035 * grain3;
                }

                vec3 rgb = u_base_rgb.rgb * tone;

                if (kind == 5 || kind == 6) {
                    int step = max(6, int(round(u_base_rgb.w)));
                    int core_y = u_image_size.y - 1 - p.y;
                    vec3 rule_ink = vec3(150.0 / 255.0, 175.0 / 255.0, 205.0 / 255.0);
                    if (kind == 5) {
                        if ((p.x % step) == 0 || (core_y % step) == 0) {
                            rgb = mix(rgb, rule_ink, 0.35);
                        }
                    } else {
                        int mx = p.x % step;
                        int my = core_y % step;
                        int half_s = step / 2;
                        int rad = max(1, step / 12);
                        if (abs(mx - half_s) <= rad && abs(my - half_s) <= rad) {
                            rgb = mix(rgb, rule_ink, 0.55);
                        }
                    }
                }

                imageStore(out_paper, p, vec4(clamp(rgb, vec3(0.0), vec3(1.0)), 1.0));
            }
        """,
    )


def _build_paper_custom_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        images=(
            (0, "RGBA32F", "FLOAT_2D", "src_paper", ("READ",)),
            (1, "RGBA16F", "FLOAT_2D", "out_paper", ("WRITE",)),
        ),
        push_constants=(
            ("IVEC2", "u_dst_size"),
            ("IVEC2", "u_src_size"),
            ("INT", "u_tile_mode"),
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_dst_size.x || p.y >= u_dst_size.y) return;

                if (u_tile_mode != 0) {
                    int core_y = u_dst_size.y - 1 - p.y;
                    int sx = p.x % max(1, u_src_size.x);
                    int cy = core_y % max(1, u_src_size.y);
                    int sy = max(0, u_src_size.y - 1 - cy);
                    vec3 col = imageLoad(src_paper, ivec2(sx, sy)).rgb;
                    imageStore(out_paper, p, vec4(clamp(col, vec3(0.0), vec3(1.0)), 1.0));
                    return;
                }

                vec2 dst_f = vec2(float(u_dst_size.x), float(u_dst_size.y));
                vec2 src_f = vec2(float(u_src_size.x), float(u_src_size.y));
                float k = max(dst_f.x / max(src_f.x, 1.0), dst_f.y / max(src_f.y, 1.0));
                vec2 big = max(dst_f, src_f * k);
                vec2 off = 0.5 * (big - dst_f);
                vec2 uv = (vec2(float(p.x) + 0.5, float(p.y) + 0.5) + off) / big;
                vec2 coord = clamp(uv * src_f - vec2(0.5), vec2(0.0), max(vec2(0.0), src_f - vec2(1.0)));
                ivec2 p0 = ivec2(floor(coord));
                ivec2 p1 = min(p0 + ivec2(1), max(ivec2(0), u_src_size - ivec2(1)));
                vec2 f = coord - vec2(p0);
                vec3 c00 = imageLoad(src_paper, ivec2(p0.x, p0.y)).rgb;
                vec3 c10 = imageLoad(src_paper, ivec2(p1.x, p0.y)).rgb;
                vec3 c01 = imageLoad(src_paper, ivec2(p0.x, p1.y)).rgb;
                vec3 c11 = imageLoad(src_paper, ivec2(p1.x, p1.y)).rgb;
                vec3 col = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
                imageStore(out_paper, p, vec4(clamp(col, vec3(0.0), vec3(1.0)), 1.0));
            }
        """,
    )


def _build_subject_clear_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(64, 1, 1),
        storage_bufs=(
            (0, "uint", "subject_buckets[]", ("READ", "WRITE")),
            (1, "vec4", "fade_ellipse[]", ("READ", "WRITE")),
        ),
        push_constants=(("INT", "u_bucket_words"),),
        compute_source="""
            void main() {
                uint gid = gl_GlobalInvocationID.x;
                if (gid == 0u) {
                    fade_ellipse[0] = vec4(0.0);
                }
                if (gid < uint(u_bucket_words)) {
                    subject_buckets[gid] = 0u;
                }
            }
        """,
    )


def _build_subject_reduce_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(16, 16, 1),
        typedefs=(
            GLSL_PRNG_AND_NOISE,
            GLSL_OCT_NORMAL_AND_PLANE,
            "struct SubjectReduceUbo {\n    mat4 inv_vp_rev;\n    vec4 z_bounds;\n};",
            f"shared uint s_cnt[{SUBJECT_BUCKET_COUNT}];",
            f"shared uint s_minx[{SUBJECT_BUCKET_COUNT}];",
            f"shared uint s_miny[{SUBJECT_BUCKET_COUNT}];",
            f"shared uint s_maxx[{SUBJECT_BUCKET_COUNT}];",
            f"shared uint s_maxy[{SUBJECT_BUCKET_COUNT}];",
        ),
        uniform_bufs=((0, "SubjectReduceUbo", "u_sub"),),
        images=(
            (0, "R32F", "FLOAT_2D", "gbuf_depth", ("READ",)),
            (1, "RGBA32UI", "UINT_2D", "gbuf_packed", ("READ",)),
        ),
        storage_bufs=((0, "uint", "subject_buckets[]", ("READ", "WRITE")),),
        push_constants=(("IVEC2", "u_image_size"),),
        compute_source=f"""
            void main() {{
                uint lid = gl_LocalInvocationIndex;
                if (lid < {SUBJECT_BUCKET_COUNT}u) {{
                    s_cnt[lid] = 0u;
                    s_minx[lid] = 0u;
                    s_miny[lid] = 0u;
                    s_maxx[lid] = 0u;
                    s_maxy[lid] = 0u;
                }}
                barrier();

                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x < u_image_size.x && p.y < u_image_size.y) {{
                    float d = imageLoad(gbuf_depth, p).r;
                    if (d > 0.0) {{
                        uvec4 gp = imageLoad(gbuf_packed, p);
                        vec3 n = unpack_oct_normal(gp.y);
                        uint bucket = 0u;
                        if (abs(n.z) > 0.97) {{
                            float ndc_x = (float(p.x) + 0.5) / float(u_image_size.x) * 2.0 - 1.0;
                            float ndc_y = (float(p.y) + 0.5) / float(u_image_size.y) * 2.0 - 1.0;
                            vec4 wp = u_sub.inv_vp_rev * vec4(ndc_x, ndc_y, d * 2.0 - 1.0, 1.0);
                            float wz = wp.z / wp.w;
                            float t = clamp((wz - u_sub.z_bounds.x) / max(u_sub.z_bounds.y, 1e-4), 0.0, 1.0);
                            bucket = 1u + uint(clamp(int(round(t * 63.0)), 0, 63));
                        }}
                        atomicAdd(s_cnt[bucket], 1u);
                        atomicMax(s_minx[bucket], ~uint(p.x));
                        atomicMax(s_miny[bucket], ~uint(p.y));
                        atomicMax(s_maxx[bucket], uint(p.x));
                        atomicMax(s_maxy[bucket], uint(p.y));
                    }}
                }}
                barrier();

                if (lid < {SUBJECT_BUCKET_COUNT}u) {{
                    uint c = s_cnt[lid];
                    if (c > 0u) {{
                        uint base = lid * 5u;
                        atomicAdd(subject_buckets[base + 0u], c);
                        atomicMax(subject_buckets[base + 1u], s_minx[lid]);
                        atomicMax(subject_buckets[base + 2u], s_miny[lid]);
                        atomicMax(subject_buckets[base + 3u], s_maxx[lid]);
                        atomicMax(subject_buckets[base + 4u], s_maxy[lid]);
                    }}
                }}
            }}
        """,
    )


def _build_subject_finalize_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(1, 1, 1),
        storage_bufs=(
            (0, "uint", "subject_buckets[]", ("READ",)),
            (1, "vec4", "fade_ellipse[]", ("READ", "WRITE")),
        ),
        push_constants=(("IVEC2", "u_image_size"),),
        compute_source=f"""
            void main() {{
                uint total = 0u;
                uint best_flat = 0u;
                uint best_flat_cnt = 0u;
                for (uint b = 0u; b < {SUBJECT_BUCKET_COUNT}u; ++b) {{
                    uint c = subject_buckets[b * 5u];
                    total += c;
                    if (b > 0u && c > best_flat_cnt) {{
                        best_flat_cnt = c;
                        best_flat = b;
                    }}
                }}
                if (total == 0u) {{
                    fade_ellipse[0] = vec4(0.0);
                    return;
                }}

                uint skip_bucket = 999u;
                if (best_flat > 0u && float(best_flat_cnt) >= 0.35 * float(total) && best_flat_cnt < total) {{
                    skip_bucket = best_flat;
                }}

                bool has_any = false;
                uint inv_minx = 0u;
                uint inv_miny = 0u;
                uint maxx = 0u;
                uint maxy = 0u;
                for (uint b = 0u; b < {SUBJECT_BUCKET_COUNT}u; ++b) {{
                    if (b == skip_bucket) continue;
                    uint base = b * 5u;
                    uint c = subject_buckets[base + 0u];
                    if (c == 0u) continue;
                    uint b_iminx = subject_buckets[base + 1u];
                    uint b_iminy = subject_buckets[base + 2u];
                    uint b_maxx = subject_buckets[base + 3u];
                    uint b_maxy = subject_buckets[base + 4u];
                    if (!has_any) {{
                        inv_minx = b_iminx;
                        inv_miny = b_iminy;
                        maxx = b_maxx;
                        maxy = b_maxy;
                        has_any = true;
                    }} else {{
                        inv_minx = max(inv_minx, b_iminx);
                        inv_miny = max(inv_miny, b_iminy);
                        maxx = max(maxx, b_maxx);
                        maxy = max(maxy, b_maxy);
                    }}
                }}

                if (!has_any) {{
                    fade_ellipse[0] = vec4(0.0);
                    return;
                }}

                float x_min = float(~inv_minx);
                float y_min = float(~inv_miny);
                float x_max = float(maxx);
                float y_max = float(maxy);
                float cx = 0.5 * (x_min + x_max);
                float cy = 0.5 * (y_min + y_max);
                float rx = max(4.0, 0.5 * (x_max - x_min));
                float ry = max(4.0, 0.5 * (y_max - y_min));
                float scale = float(u_image_size.y) / 1000.0;
                fade_ellipse[0] = vec4(cx, cy, rx * 1.35 + 30.0 * scale, ry * 1.25 + 30.0 * scale);
            }}
        """,
    )


def _build_paper_composite_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_PALETTE_AND_CONSTANTS,),
        images=(
            (0, "RGBA16F", "FLOAT_2D", "paper_sheet", ("READ",)),
            (1, "RGBA16F", "FLOAT_2D", "fill_canvas", ("READ",)),
            (2, "R32F", "FLOAT_2D", "ink_keep", ("READ",)),
            (3, "R32F", "FLOAT_2D", "gbuf_depth", ("READ",)),
            (4, "R32UI", "UINT_2D", "shade_packed", ("READ",)),
            (5, "RGBA16F", "FLOAT_2D", "out_final", ("WRITE",)),
        ),
        storage_bufs=((0, "vec4", "fade_ellipse[]", ("READ",)),),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC4", "u_flags"),     # x=bitmask(1=ink,2=unfinished,4=transparent,8=linear), y=tech, z=mode, w=fill_on
            ("VEC4", "u_params"),     # x=scale, y=opacity, z=backrun_strength, w=strength
        ),
        compute_source="""
            vec3 srgb_to_linear(vec3 c) {
                vec3 low = c / 12.92;
                vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
                return mix(high, low, lessThanEqual(c, vec3(0.04045)));
            }

            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                vec2 pf = vec2(float(p.x), float(p.y));
                vec3 paper = clamp(imageLoad(paper_sheet, p).rgb, vec3(0.0), vec3(1.0));
                vec3 factor = (u_flags.w != 0)
                    ? clamp(imageLoad(fill_canvas, p).rgb, vec3(0.0), vec3(1.0))
                    : vec3(1.0);
                float keep = ((u_flags.x & 1) != 0) ? clamp(imageLoad(ink_keep, p).r, 0.0, 1.0) : 1.0;
                float depth = imageLoad(gbuf_depth, p).r;
                uint sp = imageLoad(shade_packed, p).r;
                float scale = u_params.x;

                // Pigment edge darkening (watercolour backrun rim + marker edge pooling) & tooth highlight preservation
                if (u_flags.w != 0 && u_params.z > 0.0) {
                    int r = max(1, int(round(2.0 * scale)));
                    ivec2 max_p = u_image_size - ivec2(1);
                    vec3 f_r = clamp(imageLoad(fill_canvas, min(p + ivec2(r, 0), max_p)).rgb, vec3(0.0), vec3(1.0));
                    vec3 f_l = clamp(imageLoad(fill_canvas, max(p - ivec2(r, 0), ivec2(0))).rgb, vec3(0.0), vec3(1.0));
                    vec3 f_u = clamp(imageLoad(fill_canvas, min(p + ivec2(0, r), max_p)).rgb, vec3(0.0), vec3(1.0));
                    vec3 f_d = clamp(imageLoad(fill_canvas, max(p - ivec2(0, r), ivec2(0))).rgb, vec3(0.0), vec3(1.0));

                    float pig_here = 1.0 - min(factor.r, min(factor.g, factor.b));
                    float pig_min_nb = 1.0 - max(
                        max(min(f_r.r, min(f_r.g, f_r.b)), min(f_l.r, min(f_l.g, f_l.b))),
                        max(min(f_u.r, min(f_u.g, f_u.b)), min(f_d.r, min(f_d.g, f_d.b)))
                    );
                    float edge_grad = clamp(pig_here - pig_min_nb, 0.0, 1.0);
                    float base_boost = (u_flags.y == 1) ? 0.34 : ((u_flags.y == 0 && u_flags.z != 2) ? 0.12 : 0.0);
                    float edge_boost = base_boost * u_params.z * clamp(u_params.w, 0.2, 1.5);
                    float paper_luma = dot(paper, vec3(0.299, 0.587, 0.114));
                    float tooth = clamp((paper_luma - 0.85) * 4.0, -0.5, 0.5);
                    float rim_dark = clamp(edge_grad * edge_boost * (1.0 - 0.25 * tooth), 0.0, 0.35);
                    factor = clamp(factor * (1.0 - rim_dark * (vec3(1.0) - factor)), vec3(0.0), vec3(1.0));

                    if (depth > 0.0 && (sp & 1u) != 0u && ((sp >> 1u) & 3u) == 0u && u_flags.y != 2 && u_flags.z != 2) {
                        float hi_spark = smoothstep(0.62, 0.92, smooth_value_noise(pf, 3.0 * scale, 193u));
                        float hi_lift = clamp(0.14 * hi_spark * u_params.z, 0.0, 0.25);
                        factor = mix(factor, vec3(1.0), hi_lift);
                    }
                }

                // Unfinished-edge ragged fade (thins colour toward subject periphery)
                if ((u_flags.x & 2) != 0) {
                    vec4 ell = fade_ellipse[0];
                    if (ell.z > 0.0 && ell.w > 0.0) {
                        float wander = smooth_value_noise(pf, 90.0 * scale, 61u);
                        float d_ell = length(vec2((pf.x - ell.x) / ell.z, (pf.y - ell.y) / ell.w));
                        float fade = clamp((1.1 - d_ell) / 0.45 + (wander - 0.5) * 0.7, 0.0, 1.0);
                        factor = 1.0 - (1.0 - factor) * fade;
                    }
                }

                float ink_a = 1.0 - keep;
                vec4 out_col;
                if ((u_flags.x & 4) == 0) {
                    vec3 col = mix(paper * factor, INK_COLOR, ink_a);
                    out_col = vec4(clamp(col, vec3(0.0), vec3(1.0)), 1.0);
                } else {
                    float wash_a = 1.0 - min(factor.r, min(factor.g, factor.b));
                    vec3 wash = clamp(vec3(1.0) - (vec3(1.0) - factor) / max(wash_a, 1e-6), vec3(0.0), vec3(1.0));
                    float solid = (depth > 0.0) ? clamp(u_params.y, 0.0, 1.0) : 0.0;
                    float film_a = solid + (1.0 - solid) * wash_a;
                    vec3 film_rgb = ((paper * factor) * solid + wash * ((1.0 - solid) * wash_a))
                        / (film_a > 1e-6 ? film_a : 1.0);
                    float final_a = ink_a + film_a * keep;
                    vec3 premul = INK_COLOR * ink_a + film_rgb * (film_a * keep);
                    vec3 final_rgb = (final_a > 1e-6) ? (premul / final_a) : vec3(0.0);
                    out_col = vec4(clamp(final_rgb, vec3(0.0), vec3(1.0)), clamp(final_a, 0.0, 1.0));
                }

                if ((u_flags.x & 8) != 0) {
                    out_col.rgb = srgb_to_linear(out_col.rgb);
                }

                imageStore(out_final, p, out_col);
            }
        """,
    )


def _build_present_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="graphics",
        vertex_ins=((0, "VEC2", "pos"),),
        interface_name="p4_present_iface",
        interface_vars=(("smooth", "VEC2", "v_uv"),),
        samplers=((0, "FLOAT_2D", "src_image"),),
        push_constants=(("VEC4", "u_image_rect"),),
        fragment_outs=((0, "VEC4", "frag_color"),),
        vertex_source="""
            void main() {
                v_uv = pos;
                gl_Position = vec4(mix(u_image_rect.xy, u_image_rect.zw, pos), 0.0, 1.0);
            }
        """,
        fragment_source="""
            void main() {
                vec4 c = texture(src_image, v_uv);
                frag_color = vec4(c.rgb * c.a, c.a);
            }
        """,
    )


class PaperSheetPass:
    """Cached GPU generator for Croquis procedural papers and tiled/cropped custom images."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._cached_key: tuple[Any, ...] | None = None
        self._custom_tex: Any = None
        self._custom_tex_token: Any = None
        self._custom_size: tuple[int, int] = (0, 0)
        self.last_cache_hit: bool = False
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p4_paper_gen", _build_paper_gen_spec)
        shaders.register("p4_paper_custom", _build_paper_custom_spec)

    def invalidate_cache(self) -> None:
        self._cached_key = None

    def _ensure_custom_texture(
        self,
        gpu: Any,
        custom_rgba: np.ndarray,
        custom_token: Any,
    ) -> tuple[Any, int, int] | None:
        arr = np.asarray(custom_rgba, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] < 3:
            return None
        sh, sw = int(arr.shape[0]), int(arr.shape[1])
        token = custom_token if custom_token is not None else (id(custom_rgba), sw, sh)
        if self._custom_tex is not None and self._custom_tex_token == token and self._custom_size == (sw, sh):
            return self._custom_tex, sw, sh

        rgba = np.ones((sh, sw, 4), dtype=np.float32)
        rgba[:, :, :3] = np.clip(arr[:, :, :3], 0.0, 1.0)
        if arr.shape[2] >= 4:
            rgba[:, :, 3] = np.clip(arr[:, :, 3], 0.0, 1.0)
        # Flip vertically so GPU row 0 is bottom while custom_rgba row 0 was top.
        flipped = np.ascontiguousarray(rgba[::-1], dtype=np.float32)
        buf = gpu.types.Buffer("FLOAT", [sh, sw, 4], flipped.reshape(-1))
        self._custom_tex = gpu.types.GPUTexture((sw, sh), format="RGBA32F", data=buf)
        self._custom_tex_token = token
        self._custom_size = (sw, sh)
        return self._custom_tex, sw, sh

    def execute(
        self,
        *,
        out_paper: PooledTexture,
        params: PaperCompositeParams,
        custom_rgba: np.ndarray | None = None,
        custom_token: Any = None,
    ) -> bool:
        """Populate `out_paper` if invalidated; returns True on cache hit (0 dispatches)."""
        w, h = int(out_paper.desc.width), int(out_paper.desc.height)
        want_custom = params.paper_kind == "custom" and custom_rgba is not None and len(custom_rgba) > 0
        resolved_kind = "custom" if want_custom else (params.paper_kind if params.paper_kind in PAPER_BASE_RGB else "cream")
        ctok = custom_token if want_custom else None
        if want_custom and ctok is None:
            arr = np.asarray(custom_rgba)
            ctok = (id(custom_rgba), arr.shape)
        cache_key = (id(out_paper.handle), w, h, resolved_kind, int(params.paper_seed), ctok)
        if self._cached_key == cache_key:
            self.last_cache_hit = True
            return True

        self.last_cache_hit = False
        if not self._caps.has_gpu:
            self._cached_key = cache_key
            return False

        import gpu  # type: ignore

        if want_custom:
            uploaded = self._ensure_custom_texture(gpu, custom_rgba, ctok)
            if uploaded is not None:
                src_tex, sw, sh = uploaded
                cs = self._shaders.get(ShaderKey.make("p4_paper_custom", backend=self._caps.backend))
                cs.bind()
                cs.image("src_paper", src_tex)
                cs.image("out_paper", out_paper.handle)
                cs.uniform_int("u_dst_size", (w, h))
                cs.uniform_int("u_src_size", (sw, sh))
                cs.uniform_int("u_tile_mode", 1 if sw < PAPER_TILE_BELOW else 0)
                gpu.compute.dispatch(cs, (w + 7) // 8, (h + 7) // 8, 1)
                self._cached_key = cache_key
                return False
            resolved_kind = "cream"

        kind_id = PAPER_KIND_IDS.get(resolved_kind, 0)
        base_r, base_g, base_b = PAPER_BASE_RGB.get(resolved_kind, PAPER_BASE_RGB["cream"])
        grid_step = float(max(6, int(round(float(h) / 36.0))))
        cs = self._shaders.get(ShaderKey.make("p4_paper_gen", backend=self._caps.backend))
        cs.bind()
        cs.image("out_paper", out_paper.handle)
        cs.uniform_int("u_image_size", (w, h))
        cs.uniform_int("u_kind_seed", (int(kind_id), int(params.paper_seed)))
        cs.uniform_float("u_base_rgb", (base_r / 255.0, base_g / 255.0, base_b / 255.0, grid_step))
        gpu.compute.dispatch(cs, (w + 7) // 8, (h + 7) // 8, 1)
        self._cached_key = cache_key
        return False

    def close(self) -> None:
        self._cached_key = None
        self._custom_tex = None
        self._custom_tex_token = None
        self._custom_size = (0, 0)


class SubjectFadePass:
    """100% GPU-resident subject-box reduction (ground-plane excluding) producing fade_ellipse."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._ubo: Any = None
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p4_subject_clear", _build_subject_clear_spec)
        shaders.register("p4_subject_reduce", _build_subject_reduce_spec)
        shaders.register("p4_subject_finalize", _build_subject_finalize_spec)

    def execute(
        self,
        *,
        gbuf_depth: PooledTexture,
        gbuf_packed: PooledTexture,
        subject_buckets: PooledBuffer,
        fade_ellipse: PooledBuffer,
        inv_vp_rev: np.ndarray,
        z_min: float,
        z_max: float,
    ) -> int:
        if not self._caps.has_gpu:
            return 0

        import gpu  # type: ignore

        w, h = int(gbuf_depth.desc.width), int(gbuf_depth.desc.height)
        s_clear = self._shaders.get(ShaderKey.make("p4_subject_clear", backend=self._caps.backend))
        s_clear.bind()
        s_clear.storage_block("subject_buckets", subject_buckets.handle)
        s_clear.storage_block("fade_ellipse", fade_ellipse.handle)
        s_clear.uniform_int("u_bucket_words", SUBJECT_BUCKET_WORDS)
        gpu.compute.dispatch(s_clear, (SUBJECT_BUCKET_WORDS + 63) // 64, 1, 1)

        arr = np.empty(20, dtype=np.float32)
        arr[0:16] = np.asarray(inv_vp_rev, dtype=np.float32).reshape(4, 4).flatten(order="F")
        z_span = max(float(z_max) - float(z_min), 1e-4)
        arr[16:20] = (float(z_min), z_span, 0.0, 0.0)
        ubo_buf = gpu.types.Buffer("FLOAT", [20], arr)
        if self._ubo is not None and hasattr(self._ubo, "update"):
            self._ubo.update(ubo_buf)
        else:
            self._ubo = gpu.types.GPUUniformBuf(ubo_buf)

        s_red = self._shaders.get(ShaderKey.make("p4_subject_reduce", backend=self._caps.backend))
        s_red.bind()
        s_red.uniform_block("u_sub", self._ubo)
        s_red.image("gbuf_depth", gbuf_depth.handle)
        s_red.image("gbuf_packed", gbuf_packed.handle)
        s_red.storage_block("subject_buckets", subject_buckets.handle)
        s_red.uniform_int("u_image_size", (w, h))
        gpu.compute.dispatch(s_red, (w + 15) // 16, (h + 15) // 16, 1)

        s_fin = self._shaders.get(ShaderKey.make("p4_subject_finalize", backend=self._caps.backend))
        s_fin.bind()
        s_fin.storage_block("subject_buckets", subject_buckets.handle)
        s_fin.storage_block("fade_ellipse", fade_ellipse.handle)
        s_fin.uniform_int("u_image_size", (w, h))
        gpu.compute.dispatch(s_fin, 1, 1, 1)
        return 3

    def close(self) -> None:
        self._ubo = None


class PaperFinishCompositePass:
    """Pigment edge darkening, highlight preservation, unfinished fade, transparent film & linear conversion."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p4_paper_composite", _build_paper_composite_spec)

    def execute(
        self,
        *,
        paper_sheet: PooledTexture,
        fill_canvas: PooledTexture,
        ink_keep: PooledTexture,
        gbuf_depth: PooledTexture,
        shade_packed: PooledTexture,
        fade_ellipse: PooledBuffer,
        out_final: PooledTexture,
        params: PaperCompositeParams,
        fill_enabled: bool,
    ) -> None:
        if not self._caps.has_gpu:
            return

        import gpu  # type: ignore

        w, h = int(out_final.desc.width), int(out_final.desc.height)
        scale = float(h) / 1000.0
        flag_bits = (
            (1 if params.ink_enabled else 0)
            | (2 if params.unfinished else 0)
            | (4 if params.transparent else 0)
            | (8 if params.output_linear else 0)
        )
        tech_id = {"marker": 0, "watercolour": 1, "ink": 2}.get(params.technique, 0)
        mode_id = {"colour": 0, "greys": 1, "contrast": 2, "none": 3}.get(params.colour_mode, 3)

        cs = self._shaders.get(ShaderKey.make("p4_paper_composite", backend=self._caps.backend))
        cs.bind()
        cs.image("paper_sheet", paper_sheet.handle)
        cs.image("fill_canvas", fill_canvas.handle)
        cs.image("ink_keep", ink_keep.handle)
        cs.image("gbuf_depth", gbuf_depth.handle)
        cs.image("shade_packed", shade_packed.handle)
        cs.image("out_final", out_final.handle)
        cs.storage_block("fade_ellipse", fade_ellipse.handle)
        cs.uniform_int("u_image_size", (w, h))
        cs.uniform_int("u_flags", (flag_bits, tech_id, mode_id, 1 if fill_enabled else 0))
        cs.uniform_float(
            "u_params",
            (scale, float(params.opacity), float(params.backrun_strength), float(params.strength)),
        )
        gpu.compute.dispatch(cs, (w + 7) // 8, (h + 7) // 8, 1)

    def close(self) -> None:
        return None


class PresentPass:
    """Presents scene-linear RGBA texture into Blender GPUViewport without a second display transform."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._quad_batch: Any = None
        self._quad_vbo: Any = None
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p4_present", _build_present_spec)

    def execute(
        self,
        texture: PooledTexture | Any,
        *,
        image_aspect: float | None = None,
        viewport_aspect: float | None = None,
        image_rect: tuple[float, float, float, float] | None = None,
    ) -> None:
        if not self._caps.has_gpu:
            return

        import gpu  # type: ignore

        if self._quad_batch is None:
            self._quad_batch, self._quad_vbo = create_fullscreen_quad_batch()

        tex_handle = texture.handle if isinstance(texture, PooledTexture) else texture
        shader = self._shaders.get(ShaderKey.make("p4_present", backend=self._caps.backend))

        scale_x, scale_y = 1.0, 1.0
        if image_aspect and viewport_aspect and image_aspect > 0.0 and viewport_aspect > 0.0:
            rel = float(image_aspect) / float(viewport_aspect)
            if rel < 1.0:
                scale_x, scale_y = rel, 1.0
            else:
                scale_x, scale_y = 1.0, 1.0 / rel
        rect = image_rect if image_rect is not None else (-scale_x, -scale_y, scale_x, scale_y)

        old = (
            gpu.state.blend_get(),
            gpu.state.depth_test_get(),
            gpu.state.depth_mask_get(),
        )
        try:
            gpu.state.blend_set("ALPHA_PREMULT")
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
            gpu.state.face_culling_set("NONE")
            shader.bind()
            shader.uniform_float("u_image_rect", tuple(float(v) for v in rect))
            shader.uniform_sampler("src_image", tex_handle)
            self._quad_batch.draw(shader)
        finally:
            gpu.state.blend_set(old[0])
            gpu.state.depth_test_set(old[1])
            gpu.state.depth_mask_set(old[2])
            gpu.state.face_culling_set("NONE")

    def close(self) -> None:
        self._quad_batch = None
        self._quad_vbo = None
