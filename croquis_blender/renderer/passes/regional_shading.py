"""Tile-classified GPU regional shading for Ink, Marker, Watercolour, Contrast, and Hatching."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ..rhi.device import DeviceCaps
from ..rhi.resource_pool import PooledTexture
from ..rhi.shader_lib import ShaderKey, ShaderLibrary, ShaderSpec
from .glsl_common import GLSL_PALETTE_AND_CONSTANTS, GLSL_PRNG_AND_NOISE


@dataclass(frozen=True)
class RegionalStyleParams:
    """Technique and artistic parameters driving Phase 2 regional fill and hatching passes."""

    technique: str = "marker"         # "ink", "marker", "watercolour"
    colour_mode: str = "colour"       # "colour", "greys", "contrast", "none"
    shadows: bool = True
    hatching: bool = False
    hatch_along: bool = True
    hatch_turn: float = 0.0
    offset: float = 12.0
    nib: float = 26.0
    strength: float = 1.0
    natural: bool = False
    ink_texture: bool = False
    light: str = "classic"

    @classmethod
    def from_preset_dict(cls, settings: dict[str, Any]) -> "RegionalStyleParams":
        from ...core import presets as core_presets

        cleaned = core_presets.clean(settings)
        return cls(
            technique=cleaned["technique"],
            colour_mode=cleaned["materials"],
            shadows=bool(cleaned["shadows"]),
            hatching=bool(cleaned["hatching"]),
            hatch_along=bool(cleaned["hatch_along"]),
            hatch_turn=float(cleaned["hatch_turn"]),
            offset=float(cleaned["offset"]),
            nib=float(cleaned["nib"]),
            strength=float(cleaned["strength"]) / 100.0,
            natural=bool(cleaned["natural"]),
            ink_texture=bool(cleaned["ink_texture"]),
            light=cleaned["light"],
        )

    @property
    def is_contrast(self) -> bool:
        return self.colour_mode == "contrast"

    @property
    def fill_enabled(self) -> bool:
        return self.technique != "ink" or self.is_contrast


@dataclass(frozen=True)
class RegionalShadingOutputs:
    """Outputs produced by Phase 2 regional shading."""

    width: int
    height: int
    fill_canvas: PooledTexture   # RGBA16F paper-multiplication factors in [0, 1]
    tile_masks: PooledTexture    # R32UI per 16x16 tile bitmask


def _build_tile_classify_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(16, 16, 1),
        typedefs=("shared uint s_tile_mask;",),
        samplers=((0, "UINT_2D", "shade_packed"),),
        images=((0, "R32UI", "UINT_2D", "out_tiles", ("WRITE",)),),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("IVEC2", "u_offset_px"),
        ),
        compute_source="""
            void main() {
                if (gl_LocalInvocationIndex == 0u) {
                    s_tile_mask = 0u;
                }
                barrier();

                ivec2 tile_id = ivec2(gl_WorkGroupID.xy);
                ivec2 p = tile_id * 16 + ivec2(gl_LocalInvocationID.xy);
                uint local_bits = 0u;

                if (p.x < u_image_size.x && p.y < u_image_size.y) {
                    uint sp0 = texelFetch(shade_packed, p, 0).r;
                    if ((sp0 & 1u) != 0u) {
                        local_bits |= (1u << 20u);
                        uint m0 = (sp0 >> 3u) & 0x3Fu;
                        if (m0 >= 1u && m0 <= 20u) {
                            local_bits |= (1u << (m0 - 1u));
                        }
                    }
                    ivec2 ps = p - u_offset_px;
                    if (ps.x >= 0 && ps.x < u_image_size.x && ps.y >= 0 && ps.y < u_image_size.y) {
                        uint sp1 = texelFetch(shade_packed, ps, 0).r;
                        if ((sp1 & 1u) != 0u) {
                            local_bits |= (1u << 20u);
                            uint m1 = (sp1 >> 3u) & 0x3Fu;
                            if (m1 >= 1u && m1 <= 20u) {
                                local_bits |= (1u << (m1 - 1u));
                            }
                        }
                    }
                }

                if (local_bits != 0u) {
                    atomicOr(s_tile_mask, local_bits);
                }
                barrier();

                if (gl_LocalInvocationIndex == 0u &&
                    tile_id.x < u_tile_grid.x && tile_id.y < u_tile_grid.y) {
                    imageStore(out_tiles, tile_id, uvec4(s_tile_mask));
                }
            }
        """,
    )


def _build_tile_dilate_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        samplers=((0, "UINT_2D", "src_tiles"),),
        images=((0, "R32UI", "UINT_2D", "dst_tiles", ("WRITE",)),),
        push_constants=(
            ("IVEC2", "u_tile_grid"),
            ("INT", "u_halo_tiles"),
        ),
        compute_source="""
            void main() {
                ivec2 t = ivec2(gl_GlobalInvocationID.xy);
                if (t.x >= u_tile_grid.x || t.y >= u_tile_grid.y) return;
                uint m = 0u;
                int h = clamp(u_halo_tiles, 1, 3);
                for (int dy = -h; dy <= h; ++dy) {
                    for (int dx = -h; dx <= h; ++dx) {
                        ivec2 nb = clamp(t + ivec2(dx, dy), ivec2(0), u_tile_grid - 1);
                        m |= texelFetch(src_tiles, nb, 0).r;
                    }
                }
                imageStore(dst_tiles, t, uvec4(m));
            }
        """,
    )


def _build_pack_masks_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PALETTE_AND_CONSTANTS,),
        samplers=((0, "UINT_2D", "shade_packed"),),
        images=(
            (0, "RGBA16F", "FLOAT_2D", "out_mask_a", ("WRITE",)),
            (1, "RGBA16F", "FLOAT_2D", "out_mask_b", ("WRITE",)),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_offset_px"),
            ("INT", "u_mode_id"),      # 0=colour, 1=greys, 2=contrast, 3=none
            ("INT", "u_is_watercolour"),
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                ivec2 ps = (u_mode_id == 2) ? p : (p - u_offset_px);
                if (ps.x < 0 || ps.x >= u_image_size.x || ps.y < 0 || ps.y >= u_image_size.y) {
                    imageStore(out_mask_a, p, vec4(0.0));
                    imageStore(out_mask_b, p, vec4(0.0));
                    return;
                }

                uint sp = texelFetch(shade_packed, ps, 0).r;
                if ((sp & 1u) == 0u) {
                    imageStore(out_mask_a, p, vec4(0.0));
                    imageStore(out_mask_b, p, vec4(0.0));
                    return;
                }

                uint val = (sp >> 1u) & 3u;
                uint marker_p1 = (sp >> 3u) & 0x3Fu;
                float tone = float((sp >> 9u) & 0xFFu) / 255.0;
                bool has_tone = ((sp >> 17u) & 1u) != 0u;

                bool eligible = false;
                if (u_mode_id == 0) {
                    eligible = has_tone && (marker_p1 == 0u);
                } else if (u_mode_id == 1) {
                    eligible = has_tone;
                }
                bool dark = eligible && (tone < DARK_TONE);
                bool mid = eligible && (tone >= DARK_TONE) && (tone < MID_TONE);

                float shade1 = 0.0;
                if (u_is_watercolour != 0) {
                    shade1 = (val == 1u) ? 0.45 : ((val == 2u) ? 1.0 : 0.0);
                } else {
                    shade1 = (val == 1u || val == 2u) ? 1.0 : 0.0;
                }
                float val2 = (val == 2u) ? 1.0 : 0.0;
                float val3 = (val == 3u) ? 1.0 : 0.0;

                float a4 = 0.0;
                if (u_mode_id == 2) {
                    bool dark_c = has_tone && (tone < DARK_TONE);
                    a4 = (val == 2u || val == 3u || dark_c) ? 1.0 : 0.0;
                } else {
                    a4 = (mid || dark) ? 1.0 : 0.0;
                }
                float wc_tone = mid ? 0.45 : (dark ? 1.0 : 0.0);

                imageStore(out_mask_a, p, vec4(shade1, val2, val3, a4));
                imageStore(out_mask_b, p, vec4(dark ? 1.0 : 0.0, wc_tone, 0.0, 0.0));
            }
        """,
    )


def _build_box_blur_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        images=(
            (0, "RGBA16F", "FLOAT_2D", "src_tex", ("READ",)),
            (1, "R32UI", "UINT_2D", "tile_masks", ("READ",)),
            (2, "RGBA16F", "FLOAT_2D", "dst_tex", ("WRITE",)),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("IVEC2", "u_axis"),
            ("INT", "u_radius"),
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                ivec2 tid = clamp(p / 16, ivec2(0), u_tile_grid - 1);
                if (imageLoad(tile_masks, tid).r == 0u) {
                    imageStore(dst_tex, p, vec4(0.0));
                    return;
                }

                int r = max(0, u_radius);
                if (r == 0) {
                    imageStore(dst_tex, p, imageLoad(src_tex, p));
                    return;
                }
                int step_sz = max(1, (2 * r + 1) / 17);
                vec4 acc = vec4(0.0);
                float weight = 0.0;
                for (int d = -r; d <= r; d += step_sz) {
                    ivec2 q = clamp(p + u_axis * d, ivec2(0), u_image_size - 1);
                    acc += imageLoad(src_tex, q);
                    weight += 1.0;
                }
                imageStore(dst_tex, p, acc / max(weight, 1.0));
            }
        """,
    )


def _build_ink_mass_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_PALETTE_AND_CONSTANTS,),
        images=(
            (0, "RGBA16F", "FLOAT_2D", "raw_masks_a", ("READ",)),
            (1, "RGBA16F", "FLOAT_2D", "blur_masks_a", ("READ",)),
            (2, "R32UI", "UINT_2D", "tile_masks", ("READ",)),
            (3, "RGBA16F", "FLOAT_2D", "io_canvas", ("READ", "WRITE")),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("VEC4", "u_params"),  # x=scale, y=strength, z=texture_flag
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                ivec2 tid = clamp(p / 16, ivec2(0), u_tile_grid - 1);
                if (imageLoad(tile_masks, tid).r == 0u) return;

                float near = imageLoad(blur_masks_a, p).a;
                float raw_m = imageLoad(raw_masks_a, p).a;
                float scale = u_params.x;
                float strength = clamp(u_params.y, 0.0, 1.0);
                float m = 0.0;
                if (u_params.z > 0.5) {
                    vec2 pf = vec2(float(p.x), float(p.y));
                    float speck = smooth_value_noise(pf, 1.6 * scale, 71u);
                    float drag = smooth_value_noise(pf, 14.0 * scale, 73u);
                    float edge_hit = (near + (speck - 0.5) * 0.9 + (drag - 0.5) * 0.35 > 0.62) ? 1.0 : 0.0;
                    float inside_or_core = (raw_m > 0.5 || near > 0.85) ? 1.0 : 0.0;
                    m = edge_hit * inside_or_core;
                } else {
                    m = clamp(near * 1.2 - 0.1, 0.0, 1.0);
                }
                if (m <= 0.0) return;

                float a = clamp(m * strength, 0.0, 1.0);
                vec4 cur = imageLoad(io_canvas, p);
                vec3 factor = 1.0 - a * (1.0 - INK_COLOR);
                imageStore(io_canvas, p, vec4(cur.rgb * factor, 1.0));
            }
        """,
    )


_GLSL_MARKER_HELPER = """
float eval_marker_stroke(
    float soft,
    float angle_px,
    uint plane_id,
    float nib,
    uint seed,
    float skip,
    vec2 coord,
    float streak_y_off
) {
    float u_coord = -coord.x * sin(angle_px) + coord.y * cos(angle_px);
    float spacing = nib * 0.82;
    float band_f = floor(u_coord / spacing);
    float local = u_coord - band_f * spacing;
    bool overlap = local < (nib - spacing);

    uint b_u = uint(int(band_f));
    uint hsh = (b_u * 73856093u) ^ (plane_id * 19349663u) ^ seed;
    float dens = 0.80 + 0.20 * (float(hsh & 1023u) / 1023.0);
    float reach = (float((hsh >> 10u) & 1023u) / 1023.0 - 0.5) * 0.5;
    float cover = clamp((soft + reach - 0.42) / 0.12, 0.0, 1.0);
    if (skip > 0.0) {
        float keep_f = float((hsh >> 20u) & 1023u) / 1023.0;
        if (keep_f < skip) {
            cover = 0.0;
        }
    }
    vec2 sc = vec2(coord.x, coord.y + streak_y_off);
    float streak = 0.88 + 0.12 * smooth_value_noise(sc, max(1.0, nib * 0.35), 5u);
    float ink = dens * streak * (overlap ? 1.45 : 1.0);
    return clamp(cover * ink, 0.0, 1.0);
}
"""


def _build_marker_fill_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_PALETTE_AND_CONSTANTS + _GLSL_MARKER_HELPER,),
        images=(
            (0, "R32UI", "UINT_2D", "shade_packed", ("READ",)),
            (1, "RGBA32UI", "UINT_2D", "shade_aux", ("READ",)),
            (2, "RGBA16F", "FLOAT_2D", "blur_a", ("READ",)),
            (3, "RGBA16F", "FLOAT_2D", "blur_b", ("READ",)),
            (4, "R32UI", "UINT_2D", "tile_masks", ("READ",)),
            (5, "RGBA16F", "FLOAT_2D", "out_canvas", ("WRITE",)),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("IVEC2", "u_offset_px"),
            ("VEC4", "u_style_f"),   # x=scale, y=nib, z=strength, w=blur_r
            ("INT", "u_mode_id"),    # 0=colour, 1=greys, 3=none
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                ivec2 tid = clamp(p / 16, ivec2(0), u_tile_grid - 1);
                uint tmask = imageLoad(tile_masks, tid).r;
                if (tmask == 0u) {
                    imageStore(out_canvas, p, vec4(1.0));
                    return;
                }

                ivec2 ps = clamp(p - u_offset_px, ivec2(0), u_image_size - 1);
                uvec4 aux = imageLoad(shade_aux, ps);
                uint plane_id = aux.x;
                float angle_px = uintBitsToFloat(aux.y);
                float scale = u_style_f.x;
                float nib = max(4.0, u_style_f.y * scale);
                float strength = u_style_f.z;
                int blur_r = max(1, int(round(u_style_f.w)));

                vec2 pf = vec2(float(p.x), float(p.y));
                float rough = smooth_value_noise(pf, 18.0 * scale, 11u);
                float rough_jit = (rough - 0.5) * 0.25;
                float h_f = float(u_image_size.y);

                vec3 rgb = vec3(1.0);

                // 1. Per-colour material marker strokes (only present bits in this tile)
                uint col_bits = (u_mode_id == 0) ? (tmask & 0xFFFFFu) : 0u;
                if (col_bits != 0u) {
                    int step_r = max(1, blur_r);
                    for (uint k = 0u; k < 20u; ++k) {
                        if ((col_bits & (1u << k)) == 0u) continue;
                        uint target_p1 = k + 1u;
                        float sum_lit = 0.0;
                        float sum_rest = 0.0;
                        for (int oy = -1; oy <= 1; ++oy) {
                            for (int ox = -1; ox <= 1; ++ox) {
                                ivec2 qs = p - u_offset_px + ivec2(ox * step_r, oy * step_r);
                                if (qs.x >= 0 && qs.x < u_image_size.x && qs.y >= 0 && qs.y < u_image_size.y) {
                                    uint qsp = imageLoad(shade_packed, qs).r;
                                    if ((qsp & 1u) != 0u && ((qsp >> 3u) & 0x3Fu) == target_p1) {
                                        uint qval = (qsp >> 1u) & 3u;
                                        if (qval == 0u) {
                                            sum_lit += 1.0;
                                        } else {
                                            sum_rest += 1.0;
                                        }
                                    }
                                }
                            }
                        }
                        vec3 mk_col = marker_rgb(k);
                        if (sum_lit > 0.0) {
                            float soft_l = (sum_lit / 9.0) + rough_jit;
                            float ink_l = eval_marker_stroke(soft_l, angle_px - 0.05, plane_id, nib, 101u + k, 0.4, pf, mod(float(101u + k) * 37.0, h_f));
                            float a_l = clamp(ink_l * 0.6, 0.0, 1.0);
                            rgb *= (1.0 - a_l * (1.0 - mk_col));
                        }
                        if (sum_rest > 0.0) {
                            float soft_r = (sum_rest / 9.0) + rough_jit;
                            float ink_r = eval_marker_stroke(soft_r, angle_px - 0.05, plane_id, nib, 131u + k, 0.0, pf, mod(float(131u + k) * 37.0, h_f));
                            float a_r = clamp(ink_r * 0.85, 0.0, 1.0);
                            rgb *= (1.0 - a_r * (1.0 - mk_col));
                        }
                        col_bits &= ~(1u << k);
                        if (col_bits == 0u) break;
                    }
                }

                // 2. Material neutral tones (mid / dark)
                vec4 ba = imageLoad(blur_a, p);
                vec4 bb = imageLoad(blur_b, p);
                if (u_mode_id == 0 || u_mode_id == 1) {
                    if (ba.a > 0.0) {
                        float ink_t1 = eval_marker_stroke(ba.a + rough_jit, angle_px + 0.03, plane_id, nib, 71u, 0.0, pf, mod(71.0 * 37.0, h_f));
                        float a_t1 = clamp(ink_t1 * (0.62 * strength), 0.0, 1.0);
                        rgb *= (1.0 - a_t1 * (1.0 - LIGHT_GREY));
                    }
                    if (bb.r > 0.0) {
                        float soft_d = bb.r + rough_jit;
                        float ink_t2 = eval_marker_stroke(soft_d, angle_px - 0.08, plane_id, nib, 73u, 0.0, pf, mod(73.0 * 37.0, h_f));
                        float a_t2 = clamp(ink_t2 * (0.70 * strength), 0.0, 1.0);
                        rgb *= (1.0 - a_t2 * (1.0 - DARK_GREY));
                        float ink_t3 = eval_marker_stroke(soft_d, angle_px + 0.10, plane_id, nib, 79u, 0.0, pf, mod(79.0 * 37.0, h_f));
                        float a_t3 = clamp(ink_t3 * (0.55 * strength), 0.0, 1.0);
                        rgb *= (1.0 - a_t3 * (1.0 - DARK_GREY));
                    }
                }

                // 3. Value shading & cast shadow marker passes
                float gs = 0.62 * strength;
                if (ba.r > 0.0) {
                    float ink1 = eval_marker_stroke(ba.r + rough_jit, angle_px, plane_id, nib, 21u, 0.0, pf, mod(21.0 * 37.0, h_f));
                    rgb *= (1.0 - clamp(ink1 * gs, 0.0, 1.0) * (1.0 - LIGHT_GREY));
                }
                if (ba.g > 0.0) {
                    float ink2 = eval_marker_stroke(ba.g + rough_jit, angle_px + 0.12, plane_id, nib, 37u, 0.0, pf, mod(37.0 * 37.0, h_f));
                    rgb *= (1.0 - clamp(ink2 * gs, 0.0, 1.0) * (1.0 - DARK_GREY));
                }
                if (ba.b > 0.0) {
                    float ink3 = eval_marker_stroke(ba.b + rough_jit, angle_px + 0.06, plane_id, nib, 53u, 0.0, pf, mod(53.0 * 37.0, h_f));
                    rgb *= (1.0 - clamp(ink3 * gs, 0.0, 1.0) * (1.0 - SHADOW_GREY));
                    float ink4 = eval_marker_stroke(ba.b + rough_jit, angle_px - 0.10, plane_id, nib, 59u, 0.0, pf, mod(59.0 * 37.0, h_f));
                    rgb *= (1.0 - clamp(ink4 * gs, 0.0, 1.0) * (1.0 - SHADOW_GREY));
                }

                imageStore(out_canvas, p, vec4(rgb, 1.0));
            }
        """,
    )


_GLSL_WATERCOLOUR_HELPER = """
vec3 eval_wash_from_m(float m, vec3 tint, float strength, vec2 pf, float scale, uint seed) {
    if (m <= 0.0) return vec3(1.0);
    float blotch = smooth_value_noise(pf, 70.0 * scale, seed + 1u);
    float grain = smooth_value_noise(pf, 2.2 * scale, seed + 2u);
    float density = (0.55 + 0.6 * blotch) * (0.85 + 0.3 * grain);
    float alpha = clamp(m * density * strength, 0.0, 1.0);
    return 1.0 - alpha * (1.0 - tint);
}

vec3 eval_wash_with_rim(
    float bleed_blur,
    float inner_blur,
    float wide_blur,
    vec3 tint,
    float strength,
    vec2 pf,
    float scale,
    uint seed
) {
    float wander = smooth_value_noise(pf, 40.0 * scale, seed);
    float soft = bleed_blur + (wander - 0.5) * 0.7;
    float m = clamp((soft - 0.32) / 0.08, 0.0, 1.0);
    m *= (wide_blur > 0.02 || bleed_blur > 0.02) ? 1.0 : 0.0;
    if (m <= 0.0) return vec3(1.0);

    float blotch = smooth_value_noise(pf, 70.0 * scale, seed + 1u);
    float grain = smooth_value_noise(pf, 2.2 * scale, seed + 2u);
    float rim = clamp(m - inner_blur, 0.0, 1.0) * 2.2;
    float density = (0.55 + 0.6 * blotch) * (0.85 + 0.3 * grain) + rim;
    float alpha = clamp(m * density * strength, 0.0, 1.0);
    return 1.0 - alpha * (1.0 - tint);
}
"""


def _build_watercolour_fill_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_PALETTE_AND_CONSTANTS + _GLSL_WATERCOLOUR_HELPER,),
        images=(
            (0, "R32UI", "UINT_2D", "shade_packed", ("READ",)),
            (1, "RGBA16F", "FLOAT_2D", "blur_bleed_a", ("READ",)),
            (2, "RGBA16F", "FLOAT_2D", "blur_bleed_b", ("READ",)),
            (3, "RGBA16F", "FLOAT_2D", "blur_wide_a", ("READ",)),
            (4, "RGBA16F", "FLOAT_2D", "blur_inner_a", ("READ",)),
            (5, "R32UI", "UINT_2D", "tile_masks", ("READ",)),
            (6, "RGBA16F", "FLOAT_2D", "out_canvas", ("WRITE",)),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("IVEC2", "u_offset_px"),
            ("VEC4", "u_style_f"),   # x=scale, y=bleed, z=strength
            ("INT", "u_mode_id"),    # 0=colour, 1=greys, 3=none
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                ivec2 tid = clamp(p / 16, ivec2(0), u_tile_grid - 1);
                uint tmask = imageLoad(tile_masks, tid).r;
                if (tmask == 0u) {
                    imageStore(out_canvas, p, vec4(1.0));
                    return;
                }

                vec2 pf = vec2(float(p.x), float(p.y));
                float scale = u_style_f.x;
                int bleed_r = max(1, int(round(u_style_f.y)));
                float strength = u_style_f.z;
                vec3 rgb = vec3(1.0);

                // 1. Tile-classified per-colour watercolour washes (disc + rim estimation)
                uint col_bits = (u_mode_id == 0) ? (tmask & 0xFFFFFu) : 0u;
                if (col_bits != 0u) {
                    int r_b = bleed_r;
                    int r_in = max(1, int(round(4.0 * scale)));
                    int r_w = max(r_b + 1, 3 * r_b);
                    for (uint k = 0u; k < 20u; ++k) {
                        if ((col_bits & (1u << k)) == 0u) continue;
                        uint target_p1 = k + 1u;
                        float bleed_lit = 0.0, bleed_rest = 0.0;
                        float inner_lit = 0.0, inner_rest = 0.0;
                        float wide_lit = 0.0, wide_rest = 0.0;
                        for (int oy = -1; oy <= 1; ++oy) {
                            for (int ox = -1; ox <= 1; ++ox) {
                                ivec2 qb = p - u_offset_px + ivec2(ox * r_b, oy * r_b);
                                if (qb.x >= 0 && qb.x < u_image_size.x && qb.y >= 0 && qb.y < u_image_size.y) {
                                    uint qsp = imageLoad(shade_packed, qb).r;
                                    if ((qsp & 1u) != 0u && ((qsp >> 3u) & 0x3Fu) == target_p1) {
                                        if (((qsp >> 1u) & 3u) == 0u) bleed_lit += 1.0; else bleed_rest += 1.0;
                                    }
                                }
                                ivec2 qi = p - u_offset_px + ivec2(ox * r_in, oy * r_in);
                                if (qi.x >= 0 && qi.x < u_image_size.x && qi.y >= 0 && qi.y < u_image_size.y) {
                                    uint qsp_i = imageLoad(shade_packed, qi).r;
                                    if ((qsp_i & 1u) != 0u && ((qsp_i >> 3u) & 0x3Fu) == target_p1) {
                                        if (((qsp_i >> 1u) & 3u) == 0u) inner_lit += 1.0; else inner_rest += 1.0;
                                    }
                                }
                                ivec2 qw = p - u_offset_px + ivec2(ox * r_w, oy * r_w);
                                if (qw.x >= 0 && qw.x < u_image_size.x && qw.y >= 0 && qw.y < u_image_size.y) {
                                    uint qsp_w = imageLoad(shade_packed, qw).r;
                                    if ((qsp_w & 1u) != 0u && ((qsp_w >> 3u) & 0x3Fu) == target_p1) {
                                        if (((qsp_w >> 1u) & 3u) == 0u) wide_lit += 1.0; else wide_rest += 1.0;
                                    }
                                }
                            }
                        }
                        vec3 wc_col = marker_rgb(k);
                        if (bleed_lit > 0.0 || wide_lit > 0.0) {
                            rgb *= eval_wash_with_rim(bleed_lit / 9.0, inner_lit / 9.0, wide_lit / 9.0, wc_col, 0.45 * strength, pf, scale, 300u + k);
                        }
                        if (bleed_rest > 0.0 || wide_rest > 0.0) {
                            rgb *= eval_wash_with_rim(bleed_rest / 9.0, inner_rest / 9.0, wide_rest / 9.0, wc_col, 0.80 * strength, pf, scale, 340u + k);
                        }
                        col_bits &= ~(1u << k);
                        if (col_bits == 0u) break;
                    }
                }

                // 2. Neutral tone wash
                vec4 b_bleed = imageLoad(blur_bleed_a, p);
                vec4 b_tone = imageLoad(blur_bleed_b, p);
                vec4 b_wide = imageLoad(blur_wide_a, p);
                vec4 b_inner = imageLoad(blur_inner_a, p);
                if (u_mode_id == 0 || u_mode_id == 1) {
                    if (b_tone.g > 0.0) {
                        rgb *= eval_wash_with_rim(b_tone.g, b_tone.g, b_tone.g, TONE_WASH, 0.75 * strength, pf, scale, 411u);
                    }
                }

                // 3. Shade & cast shadow washes with pigment rim
                rgb *= eval_wash_with_rim(b_bleed.r, b_inner.r, b_wide.r, SHADE_WASH, 0.60 * strength, pf, scale, 401u);
                rgb *= eval_wash_with_rim(b_bleed.b, b_inner.b, b_wide.b, SHADOW_WASH, 0.75 * strength, pf, scale, 409u);

                imageStore(out_canvas, p, vec4(rgb, 1.0));
            }
        """,
    )


def _build_hatch_overlay_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_PALETTE_AND_CONSTANTS,),
        images=(
            (0, "R32UI", "UINT_2D", "shade_packed", ("READ",)),
            (1, "RGBA32UI", "UINT_2D", "shade_aux", ("READ",)),
            (2, "R32UI", "UINT_2D", "tile_masks", ("READ",)),
            (3, "RGBA16F", "FLOAT_2D", "io_canvas", ("READ", "WRITE")),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("VEC4", "u_hatch_params"),  # x=scale, y=spacing_base, z=turn_rad, w=default_rad
            ("INT", "u_hatch_along"),
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;

                ivec2 tid = clamp(p / 16, ivec2(0), u_tile_grid - 1);
                if (imageLoad(tile_masks, tid).r == 0u) return;

                uint sp = imageLoad(shade_packed, p).r;
                if ((sp & 1u) == 0u) return;
                uint val = (sp >> 1u) & 3u;
                if (val != 2u && val != 3u) return;

                float scale = u_hatch_params.x;
                float spacing = u_hatch_params.y * ((val == 3u) ? 0.62 : 1.0);
                uint seed = (val == 3u) ? 5u : 3u;

                float angle_rad = u_hatch_params.w;
                if (u_hatch_along != 0) {
                    float a = uintBitsToFloat(imageLoad(shade_aux, p).y) + u_hatch_params.z;
                    float deg = degrees(a);
                    deg = mod(deg + 360.0, 180.0);
                    deg = round(deg / 4.0) * 4.0;
                    angle_rad = radians(deg);
                }

                vec2 dir = vec2(cos(angle_rad), sin(angle_rad));
                vec2 nrm = vec2(-dir.y, dir.x);
                vec2 pf = vec2(float(p.x), float(p.y));
                float u_val = dot(pf, nrm);
                float t_val = dot(pf, dir);

                // Subtle organic hand wobble along the pen stroke
                float wobble = (smooth_value_noise(vec2(t_val, floor(u_val / max(spacing, 1.0)) * 17.0), max(4.0, 28.0 * scale), seed + 11u) - 0.5) * (0.9 * scale);
                float u_shifted = u_val + wobble;
                float band_f = floor(u_shifted / max(spacing, 1.0));
                float jitter = (float(pcg_hash(uint(int(band_f)) ^ seed) & 1023u) / 1023.0 - 0.5) * 0.36 * spacing;
                float dist = abs(u_shifted - ((band_f + 0.5) * spacing + jitter));
                float half_w = max(0.45, 0.45 * scale);
                float cov = 1.0 - smoothstep(half_w * 0.4, half_w + 0.7, dist);
                if (cov <= 0.01) return;

                vec4 cur = imageLoad(io_canvas, p);
                float alpha = clamp(cov * 0.62, 0.0, 1.0);
                vec3 factor = 1.0 - alpha * (1.0 - INK_COLOR);
                imageStore(io_canvas, p, vec4(cur.rgb * factor, 1.0));
            }
        """,
    )


class RegionalShadingPass:
    """Executes GPU tile classification and technique-specific regional fills + hatching."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._canvas_fb: Any = None
        self._canvas_fb_key: int | None = None
        self.register_shaders(shaders)

    def _ensure_canvas_fb(self, fill_canvas: PooledTexture) -> Any:
        key = id(fill_canvas.handle)
        if self._canvas_fb is None or self._canvas_fb_key != key:
            import gpu  # type: ignore

            self._canvas_fb = gpu.types.GPUFrameBuffer(color_slots=[fill_canvas.handle])
            self._canvas_fb_key = key
        return self._canvas_fb

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p2_tile_classify", _build_tile_classify_spec)
        shaders.register("p2_tile_dilate", _build_tile_dilate_spec)
        shaders.register("p2_pack_masks", _build_pack_masks_spec)
        shaders.register("p2_box_blur", _build_box_blur_spec)
        shaders.register("p2_ink_mass", _build_ink_mass_spec)
        shaders.register("p2_marker_fill", _build_marker_fill_spec)
        shaders.register("p2_watercolour_fill", _build_watercolour_fill_spec)
        shaders.register("p2_hatch_overlay", _build_hatch_overlay_spec)

    @staticmethod
    def mode_id_for(style: RegionalStyleParams) -> int:
        return {"colour": 0, "greys": 1, "contrast": 2, "none": 3}.get(style.colour_mode, 3)

    def _run_blur(
        self,
        gpu: Any,
        shader: Any,
        src: PooledTexture,
        tmp: PooledTexture,
        dst: PooledTexture,
        tile_masks: PooledTexture,
        w: int,
        h: int,
        tw: int,
        th: int,
        radius: int,
    ) -> None:
        gx, gy = (w + 7) // 8, (h + 7) // 8
        shader.bind()
        shader.image("src_tex", src.handle)
        shader.image("tile_masks", tile_masks.handle)
        shader.image("dst_tex", tmp.handle)
        shader.uniform_int("u_image_size", (w, h))
        shader.uniform_int("u_tile_grid", (tw, th))
        shader.uniform_int("u_axis", (1, 0))
        shader.uniform_int("u_radius", int(radius))
        gpu.compute.dispatch(shader, gx, gy, 1)

        shader.bind()
        shader.image("src_tex", tmp.handle)
        shader.image("tile_masks", tile_masks.handle)
        shader.image("dst_tex", dst.handle)
        shader.uniform_int("u_image_size", (w, h))
        shader.uniform_int("u_tile_grid", (tw, th))
        shader.uniform_int("u_axis", (0, 1))
        shader.uniform_int("u_radius", int(radius))
        gpu.compute.dispatch(shader, gx, gy, 1)

    def execute(
        self,
        *,
        shade_packed: PooledTexture,
        shade_aux: PooledTexture,
        tile_raw: PooledTexture,
        tile_dilated: PooledTexture,
        mask_a: PooledTexture,
        mask_b: PooledTexture,
        blur_tmp: PooledTexture,
        blur_a: PooledTexture,
        blur_b: PooledTexture,
        blur_wide_a: PooledTexture,
        blur_inner_a: PooledTexture,
        fill_canvas: PooledTexture,
        style: RegionalStyleParams,
    ) -> RegionalShadingOutputs:
        w, h = fill_canvas.desc.width, fill_canvas.desc.height
        if not self._caps.has_gpu:
            return RegionalShadingOutputs(w, h, fill_canvas, tile_dilated)

        import gpu  # type: ignore

        tw, th = tile_raw.desc.width, tile_raw.desc.height
        scale = float(h) / 1000.0
        dx = int(round(style.offset * scale * 0.8)) if style.fill_enabled and not style.is_contrast else 0
        dy = int(round(style.offset * scale * 0.6)) if style.fill_enabled and not style.is_contrast else 0
        mode_id = self.mode_id_for(style)
        is_wc = style.technique == "watercolour" and not style.is_contrast

        # Clear fill canvas unconditionally via framebuffer clear
        fb = self._ensure_canvas_fb(fill_canvas)
        with fb.bind():
            fb.clear(color=(1.0, 1.0, 1.0, 1.0))

        # 1. Tile classification + halo dilation
        s_cls = self._shaders.get(ShaderKey.make("p2_tile_classify", backend=self._caps.backend))
        s_cls.bind()
        s_cls.uniform_sampler("shade_packed", shade_packed.handle)
        s_cls.image("out_tiles", tile_raw.handle)
        s_cls.uniform_int("u_image_size", (w, h))
        s_cls.uniform_int("u_tile_grid", (tw, th))
        s_cls.uniform_int("u_offset_px", (dx, dy))
        gpu.compute.dispatch(s_cls, tw, th, 1)

        bleed_r = max(1, int(round(7.0 * scale)))
        marker_r = max(1, int(round(3.0 * scale)))
        max_r = (3 * bleed_r) if is_wc else (max(1, int(round(6.0 * scale))) if style.ink_texture else marker_r)
        halo_tiles = max(1, min(3, (max(abs(dx), abs(dy)) + max_r + 15) // 16))

        s_dil = self._shaders.get(ShaderKey.make("p2_tile_dilate", backend=self._caps.backend))
        s_dil.bind()
        s_dil.uniform_sampler("src_tiles", tile_raw.handle)
        s_dil.image("dst_tiles", tile_dilated.handle)
        s_dil.uniform_int("u_tile_grid", (tw, th))
        s_dil.uniform_int("u_halo_tiles", halo_tiles)
        gpu.compute.dispatch(s_dil, (tw + 7) // 8, (th + 7) // 8, 1)

        gx, gy = (w + 7) // 8, (h + 7) // 8

        # 2 & 3. Pack masks and evaluate technique fills only when active
        if style.fill_enabled:
            s_pack = self._shaders.get(ShaderKey.make("p2_pack_masks", backend=self._caps.backend))
            s_pack.bind()
            s_pack.uniform_sampler("shade_packed", shade_packed.handle)
            s_pack.image("out_mask_a", mask_a.handle)
            s_pack.image("out_mask_b", mask_b.handle)
            s_pack.uniform_int("u_image_size", (w, h))
            s_pack.uniform_int("u_offset_px", (dx, dy))
            s_pack.uniform_int("u_mode_id", mode_id)
            s_pack.uniform_int("u_is_watercolour", 1 if is_wc else 0)
            gpu.compute.dispatch(s_pack, gx, gy, 1)

            s_blur = self._shaders.get(ShaderKey.make("p2_box_blur", backend=self._caps.backend))
            if style.is_contrast:
                ink_r = max(1, int(round(6.0 * scale))) if style.ink_texture else 1
                self._run_blur(gpu, s_blur, mask_a, blur_tmp, blur_a, tile_dilated, w, h, tw, th, ink_r)
                s_ink = self._shaders.get(ShaderKey.make("p2_ink_mass", backend=self._caps.backend))
                s_ink.bind()
                s_ink.image("raw_masks_a", mask_a.handle)
                s_ink.image("blur_masks_a", blur_a.handle)
                s_ink.image("tile_masks", tile_dilated.handle)
                s_ink.image("io_canvas", fill_canvas.handle)
                s_ink.uniform_int("u_image_size", (w, h))
                s_ink.uniform_int("u_tile_grid", (tw, th))
                s_ink.uniform_float("u_params", (scale, min(1.0, style.strength), 1.0 if style.ink_texture else 0.0, 0.0))
                gpu.compute.dispatch(s_ink, gx, gy, 1)
            elif is_wc:
                self._run_blur(gpu, s_blur, mask_a, blur_tmp, blur_a, tile_dilated, w, h, tw, th, bleed_r)
                self._run_blur(gpu, s_blur, mask_b, blur_tmp, blur_b, tile_dilated, w, h, tw, th, bleed_r)
                self._run_blur(gpu, s_blur, mask_a, blur_tmp, blur_wide_a, tile_dilated, w, h, tw, th, 3 * bleed_r)
                inner_r = max(1, int(round(4.0 * scale)))
                self._run_blur(gpu, s_blur, mask_a, blur_tmp, blur_inner_a, tile_dilated, w, h, tw, th, inner_r)

                s_wc = self._shaders.get(ShaderKey.make("p2_watercolour_fill", backend=self._caps.backend))
                s_wc.bind()
                s_wc.image("shade_packed", shade_packed.handle)
                s_wc.image("blur_bleed_a", blur_a.handle)
                s_wc.image("blur_bleed_b", blur_b.handle)
                s_wc.image("blur_wide_a", blur_wide_a.handle)
                s_wc.image("blur_inner_a", blur_inner_a.handle)
                s_wc.image("tile_masks", tile_dilated.handle)
                s_wc.image("out_canvas", fill_canvas.handle)
                s_wc.uniform_int("u_image_size", (w, h))
                s_wc.uniform_int("u_tile_grid", (tw, th))
                s_wc.uniform_int("u_offset_px", (dx, dy))
                s_wc.uniform_float("u_style_f", (scale, float(bleed_r), style.strength, 0.0))
                s_wc.uniform_int("u_mode_id", mode_id)
                gpu.compute.dispatch(s_wc, gx, gy, 1)
            else:
                self._run_blur(gpu, s_blur, mask_a, blur_tmp, blur_a, tile_dilated, w, h, tw, th, marker_r)
                self._run_blur(gpu, s_blur, mask_b, blur_tmp, blur_b, tile_dilated, w, h, tw, th, marker_r)

                s_mk = self._shaders.get(ShaderKey.make("p2_marker_fill", backend=self._caps.backend))
                s_mk.bind()
                s_mk.image("shade_packed", shade_packed.handle)
                s_mk.image("shade_aux", shade_aux.handle)
                s_mk.image("blur_a", blur_a.handle)
                s_mk.image("blur_b", blur_b.handle)
                s_mk.image("tile_masks", tile_dilated.handle)
                s_mk.image("out_canvas", fill_canvas.handle)
                s_mk.uniform_int("u_image_size", (w, h))
                s_mk.uniform_int("u_tile_grid", (tw, th))
                s_mk.uniform_int("u_offset_px", (dx, dy))
                s_mk.uniform_float("u_style_f", (scale, style.nib, style.strength, float(marker_r)))
                s_mk.uniform_int("u_mode_id", mode_id)
                gpu.compute.dispatch(s_mk, gx, gy, 1)

        # 4. Oriented Ink Hatching Overlay (hatched / watercolour)
        if style.hatching:
            s_hatch = self._shaders.get(ShaderKey.make("p2_hatch_overlay", backend=self._caps.backend))
            s_hatch.bind()
            s_hatch.image("shade_packed", shade_packed.handle)
            s_hatch.image("shade_aux", shade_aux.handle)
            s_hatch.image("tile_masks", tile_dilated.handle)
            s_hatch.image("io_canvas", fill_canvas.handle)
            s_hatch.uniform_int("u_image_size", (w, h))
            s_hatch.uniform_int("u_tile_grid", (tw, th))
            default_rad = math.radians((58.0 + style.hatch_turn) % 180.0)
            s_hatch.uniform_float(
                "u_hatch_params",
                (scale, 11.0 * scale, math.radians(style.hatch_turn), default_rad),
            )
            s_hatch.uniform_int("u_hatch_along", 1 if style.hatch_along else 0)
            gpu.compute.dispatch(s_hatch, gx, gy, 1)

        return RegionalShadingOutputs(w, h, fill_canvas, tile_dilated)

    def close(self) -> None:
        self._canvas_fb = None
        self._canvas_fb_key = None
