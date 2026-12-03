"""GPU contour extraction, prefix-sum compaction, wavefront ribbon rasterization, and ink composite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from ..rhi.device import DeviceCaps
from ..rhi.resource_pool import BufferDesc, PooledBuffer, PooledTexture, ResourcePool
from ..rhi.shader_lib import ShaderKey, ShaderLibrary, ShaderSpec
from ..scene.blas_pool import BlasEntry
from .glsl_common import (
    GLSL_PRNG_AND_NOISE,
    GLSL_STRUCT_BLAS_EDGE,
    GLSL_STRUCT_RAW_SEGMENT,
    GLSL_STRUCT_STROKE,
    GLSL_STRUCT_TLAS,
    INK_COLOR,
    LineStyleParams,
    create_ribbon_strip_batch,
)
from .hiz import HiZPyramid


@dataclass(frozen=True)
class ContourEdgeGroup:
    """Contiguous TLAS instance slice sharing one BLAS edge/vertex topology."""

    blas: BlasEntry
    base_instance: int
    instance_count: int
    edge_buffer: PooledBuffer | None = None


@dataclass(frozen=True)
class ContourOutputs:
    """GPU contour/stroke SSBOs, atomic counters, and ink coverage texture for one frame."""

    width: int
    height: int
    raw_segments: PooledBuffer
    tile_density: PooledBuffer
    seg_counters: PooledBuffer      # [0]=emitted, [1]=candidates, [2]=hiz_culled, [3]=dropped
    strokes: PooledBuffer
    stroke_counters: PooledBuffer   # [0]=emitted, [1]=outlines, [2]=double, [3]=construction
    ink_keep: PooledTexture
    draw_capacity: int


_GLSL_CONTOUR_UNIFORMS = """
struct ContourUniforms {
    mat4 vp_rev;
    vec4 cam_pos_persp;
    vec4 screen_params;
    vec4 bias_params;
};
"""


def _build_clear_buffers_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(64, 1, 1),
        storage_bufs=(
            (0, "uint", "tile_density[]", ("WRITE",)),
            (1, "uint", "seg_counters[]", ("WRITE",)),
            (2, "uint", "stroke_counters[]", ("WRITE",)),
        ),
        push_constants=(("INT", "u_tile_count"),),
        compute_source="""
            void main() {
                uint gid = gl_GlobalInvocationID.x;
                if (gid < uint(u_tile_count)) {
                    tile_density[gid] = 0u;
                }
                if (gid < 4u) {
                    seg_counters[gid] = 0u;
                    stroke_counters[gid] = 0u;
                }
            }
        """,
    )


def _build_edge_classify_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(64, 1, 1),
        typedefs=(
            GLSL_PRNG_AND_NOISE
            + GLSL_STRUCT_TLAS
            + GLSL_STRUCT_BLAS_EDGE
            + GLSL_STRUCT_RAW_SEGMENT
            + _GLSL_CONTOUR_UNIFORMS
            + "shared uint s_scan[64];\nshared uint s_base;\n",
        ),
        uniform_bufs=((0, "ContourUniforms", "u_contour"),),
        images=(
            (0, "R32F", "FLOAT_2D", "gbuf_depth", ("READ",)),
            (1, "RGBA32UI", "UINT_2D", "gbuf_packed", ("READ",)),
            (2, "RG32F", "FLOAT_2D", "hiz_fine", ("READ",)),
            (3, "RG32F", "FLOAT_2D", "hiz_coarse", ("READ",)),
        ),
        storage_bufs=(
            (0, "TlasInstanceGpu", "tlas_instances[]", ("READ",)),
            (1, "vec4", "blas_verts[]", ("READ",)),
            (2, "BlasEdgeGpu", "blas_edges[]", ("READ",)),
            (3, "RawSegmentGpu", "raw_segments[]", ("WRITE",)),
            (4, "uint", "tile_density[]", ("READ", "WRITE")),
            (5, "uint", "seg_counters[]", ("READ", "WRITE")),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("IVEC4", "u_dispatch_info"),   # x=base_inst, y=inst_cnt, z=edge_cnt, w=max_segments
            ("IVEC4", "u_hiz_sizes"),       # xy=fine_size, zw=coarse_size
            ("IVEC2", "u_hiz_shifts"),      # x=fine_shift, y=coarse_shift
        ),
        compute_source="""
            bool clip_rev_z_seg(inout vec4 ca, inout vec4 cb, inout bool clipped_a, inout bool clipped_b) {
                // Reversed-Z near plane: w - z >= 0 (z <= w); far plane: w + z >= 0 (z >= -w)
                for (int pl = 0; pl < 2; ++pl) {
                    float da = (pl == 0) ? (ca.w - ca.z) : (ca.w + ca.z);
                    float db = (pl == 0) ? (cb.w - cb.z) : (cb.w + cb.z);
                    if (da < 0.0 && db < 0.0) return false;
                    if (da < 0.0 || db < 0.0) {
                        float denom = da - db;
                        float t = (abs(denom) > 1e-12) ? clamp(da / denom, 0.0, 1.0) : 0.0;
                        vec4 cut = ca + t * (cb - ca);
                        if (da < 0.0) {
                            ca = cut;
                            clipped_a = true;
                        } else {
                            cb = cut;
                            clipped_b = true;
                        }
                    }
                }
                return ca.w > 1e-6 && cb.w > 1e-6;
            }

            bool clip_screen_2d(inout vec2 p0, inout vec2 p1, inout float d0, inout float d1,
                                inout bool ca_flag, inout bool cb_flag, vec2 wh) {
                vec2 dp = p1 - p0;
                float t0 = 0.0;
                float t1 = 1.0;
                const float margin = 1.0;
                for (int k = 0; k < 4; ++k) {
                    float p = 0.0;
                    float q = 0.0;
                    if (k == 0) { p = -dp.x; q = p0.x + margin; }
                    else if (k == 1) { p = dp.x; q = wh.x + margin - p0.x; }
                    else if (k == 2) { p = -dp.y; q = p0.y + margin; }
                    else { p = dp.y; q = wh.y + margin - p0.y; }
                    if (abs(p) < 1e-8) {
                        if (q < 0.0) return false;
                    } else {
                        float r = q / p;
                        if (p < 0.0) {
                            if (r > t1) return false;
                            if (r > t0) { t0 = r; }
                        } else {
                            if (r < t0) return false;
                            if (r < t1) { t1 = r; }
                        }
                    }
                }
                if (t0 > t1) return false;
                if (t0 > 1e-4) ca_flag = true;
                if (t1 < 1.0 - 1e-4) cb_flag = true;
                vec2 q0 = p0 + t0 * dp;
                vec2 q1 = p0 + t1 * dp;
                float nd0 = mix(d0, d1, t0);
                float nd1 = mix(d0, d1, t1);
                p0 = q0;
                p1 = q1;
                d0 = nd0;
                d1 = nd1;
                return true;
            }

            bool hiz_occluded(vec2 p0, vec2 p1, float seg_max_d) {
                vec2 bmin = clamp(min(p0, p1), vec2(0.0), vec2(u_image_size - 1));
                vec2 bmax = clamp(max(p0, p1), vec2(0.0), vec2(u_image_size - 1));
                float hiz_eps = max(5e-4, seg_max_d * 0.015);

                ivec2 f0 = clamp(ivec2(floor(bmin)) >> u_hiz_shifts.x, ivec2(0), u_hiz_sizes.xy - 1);
                ivec2 f1 = clamp(ivec2(floor(bmax)) >> u_hiz_shifts.x, ivec2(0), u_hiz_sizes.xy - 1);
                ivec2 span_f = f1 - f0 + 1;
                if (span_f.x <= 4 && span_f.y <= 4) {
                    float min_d = 1.0;
                    for (int ty = f0.y; ty <= f1.y; ++ty) {
                        for (int tx = f0.x; tx <= f1.x; ++tx) {
                            min_d = min(min_d, imageLoad(hiz_fine, ivec2(tx, ty)).x);
                        }
                    }
                    return min_d > seg_max_d + hiz_eps;
                }

                ivec2 c0 = clamp(ivec2(floor(bmin)) >> u_hiz_shifts.y, ivec2(0), u_hiz_sizes.zw - 1);
                ivec2 c1 = clamp(ivec2(floor(bmax)) >> u_hiz_shifts.y, ivec2(0), u_hiz_sizes.zw - 1);
                ivec2 span_c = c1 - c0 + 1;
                if (span_c.x <= 4 && span_c.y <= 4) {
                    float min_d = 1.0;
                    for (int ty = c0.y; ty <= c1.y; ++ty) {
                        for (int tx = c0.x; tx <= c1.x; ++tx) {
                            min_d = min(min_d, imageLoad(hiz_coarse, ivec2(tx, ty)).x);
                        }
                    }
                    return min_d > seg_max_d + hiz_eps;
                }
                return false;
            }

            void main() {
                uint lid = gl_LocalInvocationIndex;
                uint gid = gl_GlobalInvocationID.x;
                uint total_work = uint(u_dispatch_info.y) * uint(u_dispatch_info.z);

                RawSegmentGpu local_runs[4];
                uint emit_cnt = 0u;
                uint cand_inc = 0u;
                uint cull_inc = 0u;

                if (gid < total_work) {
                    uint edge_cnt = uint(u_dispatch_info.z);
                    uint local_inst = gid / edge_cnt;
                    uint edge_idx = gid % edge_cnt;
                    uint inst_slot = uint(u_dispatch_info.x) + local_inst;

                    TlasInstanceGpu inst = tlas_instances[inst_slot];
                    BlasEdgeGpu e = blas_edges[edge_idx];

                    if (inst.lod_fade > 0.01) {
                        vec3 lv0 = blas_verts[e.v0].xyz;
                        vec3 lv1 = blas_verts[e.v1].xyz;
                        vec4 wp0 = inst.model * vec4(lv0, 1.0);
                        vec4 wp1 = inst.model * vec4(lv1, 1.0);
                        vec3 mid_w = 0.5 * (wp0.xyz + wp1.xyz);

                        mat3 nrm_mat = transpose(inverse(mat3(inst.model)));
                        vec3 wn0 = normalize(nrm_mat * e.n0);
                        bool keep = (e.flags & 11u) != 0u; // boundary(1) | hard(2) | mat_seam(8)

                        if (!keep && (e.flags & 4u) == 0u && e.face1 != 0xFFFFFFFFu) {
                            vec3 wn1 = normalize(nrm_mat * e.n1);
                            vec3 view_dir = (u_contour.cam_pos_persp.w > 0.5)
                                ? (mid_w - u_contour.cam_pos_persp.xyz)
                                : u_contour.cam_pos_persp.xyz;
                            bool side0 = dot(wn0, view_dir) < 0.0;
                            bool side1 = dot(wn1, view_dir) < 0.0;
                            keep = (side0 != side1);
                        }

                        if (keep) {
                            cand_inc = 1u;
                            vec4 ca = u_contour.vp_rev * wp0;
                            vec4 cb = u_contour.vp_rev * wp1;
                            bool clipped_a = false;
                            bool clipped_b = false;

                            if (clip_rev_z_seg(ca, cb, clipped_a, clipped_b)) {
                                vec2 wh = vec2(float(u_image_size.x), float(u_image_size.y));
                                vec3 ndc0 = ca.xyz / ca.w;
                                vec3 ndc1 = cb.xyz / cb.w;
                                vec2 p0 = (ndc0.xy * 0.5 + 0.5) * wh;
                                vec2 p1 = (ndc1.xy * 0.5 + 0.5) * wh;
                                float d0 = ndc0.z * 0.5 + 0.5;
                                float d1 = ndc1.z * 0.5 + 0.5;

                                if (clip_screen_2d(p0, p1, d0, d1, clipped_a, clipped_b, wh)) {
                                    float seg_len = length(p1 - p0);
                                    if (seg_len >= 0.5) {
                                        if (hiz_occluded(p0, p1, max(d0, d1))) {
                                            cull_inc = 1u;
                                        } else {
                                            int n_samples = clamp(int(ceil(seg_len / 1.5)) + 1, 2, 96);
                                            vec2 tang = (p1 - p0) / seg_len;
                                            vec2 perp = vec2(-tang.y, tang.x);

                                            bool in_run = false;
                                            int run_start = 0;
                                            int vis_cnt = 0;
                                            int out_votes = 0;
                                            int run_id = 0;

                                            for (int s = 0; s <= n_samples; ++s) {
                                                bool vis = false;
                                                bool is_out = false;
                                                if (s < n_samples) {
                                                    float t = float(s) / float(n_samples - 1);
                                                    vec2 sp = mix(p0, p1, t);
                                                    float sd = mix(d0, d1, t);
                                                    ivec2 ip = clamp(ivec2(floor(sp)), ivec2(0), u_image_size - 1);

                                                    float min_d = imageLoad(gbuf_depth, ip).r;
                                                    min_d = min(min_d, imageLoad(gbuf_depth, clamp(ip + ivec2(-1, 0), ivec2(0), u_image_size - 1)).r);
                                                    min_d = min(min_d, imageLoad(gbuf_depth, clamp(ip + ivec2(1, 0), ivec2(0), u_image_size - 1)).r);
                                                    min_d = min(min_d, imageLoad(gbuf_depth, clamp(ip + ivec2(0, -1), ivec2(0), u_image_size - 1)).r);
                                                    min_d = min(min_d, imageLoad(gbuf_depth, clamp(ip + ivec2(0, 1), ivec2(0), u_image_size - 1)).r);

                                                    float tol = max(3e-4, sd * 0.012);
                                                    vis = (min_d <= sd + tol);
                                                    if (vis) {
                                                        ivec2 qa = clamp(ivec2(floor(sp + perp * 2.0)), ivec2(0), u_image_size - 1);
                                                        ivec2 qb = clamp(ivec2(floor(sp - perp * 2.0)), ivec2(0), u_image_size - 1);
                                                        float da = imageLoad(gbuf_depth, qa).r;
                                                        float db = imageLoad(gbuf_depth, qb).r;
                                                        float bg_thr = sd * 0.96 - 0.0015;
                                                        is_out = (da <= 0.0) || (db <= 0.0) || (da < bg_thr) || (db < bg_thr);
                                                    }
                                                }

                                                if (vis) {
                                                    if (!in_run) {
                                                        in_run = true;
                                                        run_start = s;
                                                        vis_cnt = 0;
                                                        out_votes = 0;
                                                    }
                                                    vis_cnt += 1;
                                                    if (is_out) out_votes += 1;
                                                } else if (in_run) {
                                                    int run_end = s - 1;
                                                    if (run_end > run_start && emit_cnt < 4u) {
                                                        float ta = float(run_start) / float(n_samples - 1);
                                                        float tb = float(run_end) / float(n_samples - 1);
                                                        vec2 ra = mix(p0, p1, ta);
                                                        vec2 rb = mix(p0, p1, tb);
                                                        float rlen = length(rb - ra);
                                                        if (rlen >= 1.0) {
                                                            bool c0 = (run_start == 0) && !clipped_a;
                                                            bool c1 = (run_end == (n_samples - 1)) && !clipped_b;
                                                            bool out_flag = (out_votes * 2 >= max(1, vis_cnt)) || ((e.flags & 1u) != 0u);
                                                            uint rflags = (out_flag ? 1u : 0u)
                                                                | (c0 ? 2u : 0u)
                                                                | (c1 ? 4u : 0u)
                                                                | ((e.flags & 15u) << 3u);
                                                            uint rseed = pcg_hash(inst.object_id ^ e.edge_seed ^ (uint(run_id) * 2654435761u));
                                                            if (rseed == 0u) rseed = 1u;

                                                            RawSegmentGpu rs;
                                                            rs.p0_p1 = vec4(ra, rb);
                                                            rs.flags = rflags;
                                                            rs.seed = rseed;
                                                            rs.lod_fade = inst.lod_fade;
                                                            rs.depth_mid = mix(d0, d1, 0.5 * (ta + tb));
                                                            rs.meta = vec4(rlen, float(inst.object_id), 0.0, 0.0);
                                                            local_runs[emit_cnt++] = rs;
                                                            run_id += 1;

                                                            // Scatter length into spatial tile density grid for simplification
                                                            ivec2 tid_m = clamp(ivec2(floor(0.5 * (ra + rb))) / 16, ivec2(0), u_tile_grid - 1);
                                                            uint q_len = uint(clamp(round(rlen * 16.0), 1.0, 65535.0));
                                                            atomicAdd(tile_density[tid_m.y * u_tile_grid.x + tid_m.x], q_len);
                                                        }
                                                    }
                                                    in_run = false;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (cand_inc != 0u) atomicAdd(seg_counters[1], cand_inc);
                if (cull_inc != 0u) atomicAdd(seg_counters[2], cull_inc);

                // Workgroup-wide prefix-sum stream compaction (all 64 lanes execute uniformly)
                s_scan[lid] = emit_cnt;
                barrier();
                for (uint off = 1u; off < 64u; off <<= 1u) {
                    uint add_val = (lid >= off) ? s_scan[lid - off] : 0u;
                    barrier();
                    s_scan[lid] += add_val;
                    barrier();
                }
                if (lid == 63u) {
                    uint wg_tot = s_scan[63u];
                    s_base = (wg_tot > 0u) ? atomicAdd(seg_counters[0], wg_tot) : 0u;
                }
                barrier();

                uint local_off = s_scan[lid] - emit_cnt;
                uint max_segs = uint(u_dispatch_info.w);
                for (uint r = 0u; r < emit_cnt; ++r) {
                    uint dst = s_base + local_off + r;
                    if (dst < max_segs) {
                        raw_segments[dst] = local_runs[r];
                    } else {
                        atomicAdd(seg_counters[3], 1u);
                    }
                }
            }
        """,
    )


def _build_ground_project_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(64, 1, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_STRUCT_RAW_SEGMENT + _GLSL_CONTOUR_UNIFORMS,),
        uniform_bufs=((0, "ContourUniforms", "u_contour"),),
        images=((0, "R32F", "FLOAT_2D", "gbuf_depth", ("READ",)),),
        storage_bufs=(
            (0, "vec4", "ground_pts[]", ("READ",)),   # 2 vec4s per segment: (a.xyz, 1), (b.xyz, 1)
            (1, "RawSegmentGpu", "raw_segments[]", ("WRITE",)),
            (2, "uint", "seg_counters[]", ("READ", "WRITE")),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("INT", "u_ground_count"),
            ("INT", "u_max_segments"),
        ),
        compute_source="""
            void main() {
                uint gid = gl_GlobalInvocationID.x;
                if (gid >= uint(u_ground_count)) return;

                vec4 ca = u_contour.vp_rev * vec4(ground_pts[gid * 2u].xyz, 1.0);
                vec4 cb = u_contour.vp_rev * vec4(ground_pts[gid * 2u + 1u].xyz, 1.0);
                for (int pl = 0; pl < 2; ++pl) {
                    float da = (pl == 0) ? (ca.w - ca.z) : (ca.w + ca.z);
                    float db = (pl == 0) ? (cb.w - cb.z) : (cb.w + cb.z);
                    if (da < 0.0 && db < 0.0) return;
                    if (da < 0.0 || db < 0.0) {
                        float denom = da - db;
                        float t = (abs(denom) > 1e-12) ? clamp(da / denom, 0.0, 1.0) : 0.0;
                        vec4 cut = ca + t * (cb - ca);
                        if (da < 0.0) ca = cut; else cb = cut;
                    }
                }
                if (ca.w <= 1e-6 || cb.w <= 1e-6) return;

                vec2 wh = vec2(float(u_image_size.x), float(u_image_size.y));
                vec2 p0 = (ca.xy / ca.w * 0.5 + 0.5) * wh;
                vec2 p1 = (cb.xy / cb.w * 0.5 + 0.5) * wh;
                float seg_len = length(p1 - p0);
                if (seg_len < 4.0) return;

                int n_samples = clamp(int(ceil(seg_len / 2.0)) + 1, 2, 128);
                bool in_run = false;
                int run_start = 0;
                int emitted = 0;
                for (int s = 0; s <= n_samples; ++s) {
                    bool free_px = false;
                    if (s < n_samples) {
                        vec2 sp = mix(p0, p1, float(s) / float(n_samples - 1));
                        if (sp.x >= 0.0 && sp.x < wh.x && sp.y >= 0.0 && sp.y < wh.y) {
                            ivec2 ip = ivec2(floor(sp));
                            free_px = (imageLoad(gbuf_depth, ip).r <= 0.0);
                        }
                    }
                    if (free_px) {
                        if (!in_run) {
                            in_run = true;
                            run_start = s;
                        }
                    } else if (in_run) {
                        int run_end = s - 1;
                        if (run_end - run_start >= 3) {
                            vec2 ra = mix(p0, p1, float(run_start) / float(n_samples - 1));
                            vec2 rb = mix(p0, p1, float(run_end) / float(n_samples - 1));
                            float rlen = length(rb - ra);
                            if (rlen >= 4.0) {
                                uint dst = atomicAdd(seg_counters[0], 1u);
                                if (dst < uint(u_max_segments)) {
                                    RawSegmentGpu rs;
                                    rs.p0_p1 = vec4(ra, rb);
                                    rs.flags = 64u;
                                    rs.seed = pcg_hash(gid * 4099u + uint(emitted) * 131u + 23u);
                                    if (rs.seed == 0u) rs.seed = 1u;
                                    rs.lod_fade = 1.0;
                                    rs.depth_mid = 0.0;
                                    rs.meta = vec4(rlen, 0.0, 0.0, 0.0);
                                    raw_segments[dst] = rs;
                                    emitted += 1;
                                }
                            }
                        }
                        in_run = false;
                    }
                }
            }
        """,
    )


def _build_stroke_expand_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(64, 1, 1),
        typedefs=(
            GLSL_PRNG_AND_NOISE
            + GLSL_STRUCT_RAW_SEGMENT
            + GLSL_STRUCT_STROKE
            + "shared uint s_scan[64];\nshared uint s_base;\n",
        ),
        images=((0, "R32F", "FLOAT_2D", "gbuf_depth", ("READ",)),),
        storage_bufs=(
            (0, "RawSegmentGpu", "raw_segments[]", ("READ",)),
            (1, "uint", "tile_density[]", ("READ",)),
            (2, "uint", "seg_counters[]", ("READ",)),
            (3, "StrokeGpu", "strokes[]", ("WRITE",)),
            (4, "uint", "stroke_counters[]", ("READ", "WRITE")),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("IVEC2", "u_tile_grid"),
            ("VEC4", "u_style_a"),         # hand, width, profile_scale, overshoot
            ("VEC4", "u_style_b"),         # opacity, scale, flags_mask, max_strokes
            ("INT", "u_max_raw_segments"),
        ),
        compute_source="""
            float seg_rand(uint seed, uint salt) {
                uint x = pcg_hash(seed ^ (salt * 16777619u));
                return float(x & 0x00FFFFFFu) / 16777215.0;
            }

            float free_reach_px(vec2 end_pt, vec2 dir, float reach, float s) {
                float step_px = max(1.0, 2.0 * s);
                float start_px = 8.0 * s;
                vec2 wh = vec2(float(u_image_size.x), float(u_image_size.y));
                for (float d = start_px; d < reach; d += step_px) {
                    vec2 q = end_pt + dir * d;
                    if (q.x < 0.0 || q.y < 0.0 || q.x >= wh.x || q.y >= wh.y) {
                        continue;
                    }
                    ivec2 iq = ivec2(floor(q));
                    if (imageLoad(gbuf_depth, iq).r > 0.0) {
                        return max(0.0, d - 4.0 * s);
                    }
                }
                return reach;
            }

            void main() {
                uint lid = gl_LocalInvocationIndex;
                uint gid = gl_GlobalInvocationID.x;
                uint total_segs = min(seg_counters[0], uint(u_max_raw_segments));

                StrokeGpu local_st[4];
                uint emit_cnt = 0u;
                uint outline_inc = 0u;
                uint double_inc = 0u;
                uint con_inc = 0u;

                if (gid < total_segs) {
                    RawSegmentGpu seg = raw_segments[gid];
                    vec2 a = seg.p0_p1.xy;
                    vec2 b = seg.p0_p1.zw;
                    float seg_len = length(b - a);
                    float scale = max(1e-4, u_style_b.y);
                    float hand = clamp(u_style_a.x, 0.0, 1.0);
                    float width = u_style_a.y;
                    float prof = u_style_a.z;
                    float overshoot_k = u_style_a.w;
                    float opacity = u_style_b.x;
                    uint fmask = uint(round(u_style_b.z));
                    bool dbl_on = (fmask & 1u) != 0u;
                    bool brk_on = (fmask & 2u) != 0u;
                    bool con_on = (fmask & 4u) != 0u;
                    bool out_on = (fmask & 8u) != 0u;

                    bool is_out = (seg.flags & 1u) != 0u;
                    bool is_ground = (seg.flags & 64u) != 0u;
                    bool c0 = (seg.flags & 2u) != 0u;
                    bool c1 = (seg.flags & 4u) != 0u;
                    float fade = clamp(seg.lod_fade, 0.0, 1.0);

                    // 3x3 spatial crowd metric around midpoint (matches strokes.py CROWDED_FROM=0.10, CROWDED_AT=0.30)
                    vec2 mid = 0.5 * (a + b);
                    ivec2 tid = clamp(ivec2(floor(mid)) / 16, ivec2(0), u_tile_grid - 1);
                    uint den_q = 0u;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            ivec2 nb = clamp(tid + ivec2(dx, dy), ivec2(0), u_tile_grid - 1);
                            den_q += tile_density[nb.y * u_tile_grid.x + nb.x];
                        }
                    }
                    float density = (float(den_q) / 16.0) / (9.0 * 256.0) * scale;
                    float crowd = clamp((density - 0.10) / 0.20, 0.0, 1.0);
                    float wt = is_out ? (1.0 - 0.25 * crowd) : (1.0 - 0.5 * crowd);

                    bool keep = (fade > 0.01) && (seg_len >= 0.5 * scale)
                        && (is_out || is_ground || (seg_len >= 24.0 * scale * crowd));

                    if (keep) {
                        bool heavy = out_on && is_out && !is_ground;
                        float w_px = is_ground ? (0.9 * scale) : (width * scale * (heavy ? prof : 1.0) * wt);
                        float op = is_ground ? (0.5 * fade) : (opacity * (0.6 + 0.4 * wt) * fade);

                        float reach = overshoot_k * hand * scale * mix(5.0, 14.0, seg_rand(seg.seed, 11u));
                        reach = min(reach, 0.5 * seg_len + 3.0 * scale);
                        float over_a = is_ground ? 0.0 : (c0 ? reach * mix(0.5, 1.0, seg_rand(seg.seed, 12u))
                                                              : (-mix(0.0, 1.5, seg_rand(seg.seed, 12u)) * scale * hand));
                        float over_b = is_ground ? 0.0 : (c1 ? reach * mix(0.5, 1.0, seg_rand(seg.seed, 13u))
                                                              : (-mix(0.0, 1.5, seg_rand(seg.seed, 13u)) * scale * hand));

                        float total_len = seg_len + over_a + over_b;
                        if (total_len >= 1.0 * scale && w_px > 0.0) {
                            float brk_u0 = 0.0;
                            float brk_u1 = 0.0;
                            if (brk_on && hand > 0.2 && seg_len > 140.0 * scale && seg_rand(seg.seed, 14u) < (is_ground ? 0.45 : (0.35 * hand))) {
                                float mid_u = mix(0.30, 0.70, seg_rand(seg.seed, 15u));
                                float gap_u = clamp((mix(3.0, 8.0, seg_rand(seg.seed, 16u)) * scale) / max(total_len, 1.0), 0.02, 0.14);
                                brk_u0 = max(0.08, mid_u - 0.5 * gap_u);
                                brk_u1 = min(0.92, mid_u + 0.5 * gap_u);
                            }

                            StrokeGpu st0;
                            st0.p0_p1 = vec4(a, b);
                            st0.style_a = vec4(w_px, op, over_a, over_b);
                            float hand_eff = is_ground ? min(1.0, hand * 0.8 + 0.2) : hand;
                            st0.style_b = vec4(hand_eff, brk_u0, brk_u1, scale);
                            st0.meta = uvec4(seg.seed, is_ground ? 8u : (heavy ? 1u : 0u), 0u, 0u);
                            local_st[emit_cnt++] = st0;
                            if (heavy) outline_inc += 1u;

                            // Second off-register hand pass
                            if (!is_ground && dbl_on && hand >= 0.35 && wt > 0.85 &&
                                seg_rand(seg.seed, 20u) < (0.25 + 0.6 * hand)) {
                                uint seed2 = pcg_hash(seg.seed ^ 0x9E3779B9u);
                                if (seed2 == 0u) seed2 = 2u;
                                vec2 dir = (b - a) / seg_len;
                                vec2 nrm = vec2(-dir.y, dir.x);
                                float shift = mix(-1.0, 1.0, seg_rand(seed2, 21u)) * hand * 1.6 * scale;
                                float trim_a = mix(0.0, 0.25, seg_rand(seed2, 22u)) * seg_len;
                                float trim_b = mix(0.0, 0.25, seg_rand(seed2, 23u)) * seg_len;
                                vec2 a2 = a + dir * trim_a + nrm * shift;
                                vec2 b2 = b - dir * trim_b + nrm * shift;
                                if (length(b2 - a2) > 2.0 * scale && emit_cnt < 4u) {
                                    float oa2 = (c0 && trim_a < 1.0) ? (over_a * 0.6) : 0.0;
                                    float ob2 = (c1 && trim_b < 1.0) ? (over_b * 0.6) : 0.0;
                                    StrokeGpu st1;
                                    st1.p0_p1 = vec4(a2, b2);
                                    st1.style_a = vec4(w_px * 0.7, op * 0.55, oa2, ob2);
                                    st1.style_b = vec4(hand, 0.0, 0.0, scale);
                                    st1.meta = uvec4(seed2, 2u, 0u, 0u);
                                    local_st[emit_cnt++] = st1;
                                    double_inc += 1u;
                                }
                            }

                            // Construction guide extensions along long lines over empty paper
                            if (!is_ground && con_on && seg_len > 0.10 * float(u_image_size.y) &&
                                seg_rand(seg.seed, 30u) < 0.28 && emit_cnt < 3u) {
                                vec2 dir = (b - a) / seg_len;
                                float con_hand = min(1.0, hand * 0.7 + 0.1);
                                for (int side = 0; side < 2; ++side) {
                                    if (emit_cnt >= 4u) break;
                                    bool corner_ok = (side == 0) ? c0 : c1;
                                    if (!corner_ok) continue;
                                    if (seg_rand(seg.seed, 31u + uint(side)) < 0.35) continue;
                                    vec2 end_pt = (side == 0) ? a : b;
                                    vec2 ext_dir = (side == 0) ? (-dir) : dir;
                                    float target_r = seg_len * mix(0.12, 0.45, seg_rand(seg.seed, 33u + uint(side))) + 20.0 * scale;
                                    float fr = free_reach_px(end_pt, ext_dir, target_r, scale);
                                    if (fr >= 18.0 * scale) {
                                        vec2 ca = end_pt + ext_dir * (6.0 * scale);
                                        vec2 cb = end_pt + ext_dir * fr;
                                        if (length(cb - ca) > 2.0 * scale) {
                                            uint cseed = pcg_hash(seg.seed ^ (0x517CC1B7u + uint(side) * 77u));
                                            if (cseed == 0u) cseed = 3u;
                                            StrokeGpu stc;
                                            stc.p0_p1 = vec4(ca, cb);
                                            stc.style_a = vec4(max(0.45, 0.7 * scale), 0.42 * fade, 0.0, 0.0);
                                            stc.style_b = vec4(con_hand, 0.0, 0.0, scale);
                                            stc.meta = uvec4(cseed, 4u, 0u, 0u);
                                            local_st[emit_cnt++] = stc;
                                            con_inc += 1u;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (outline_inc != 0u) atomicAdd(stroke_counters[1], outline_inc);
                if (double_inc != 0u) atomicAdd(stroke_counters[2], double_inc);
                if (con_inc != 0u) atomicAdd(stroke_counters[3], con_inc);

                s_scan[lid] = emit_cnt;
                barrier();
                for (uint off = 1u; off < 64u; off <<= 1u) {
                    uint add_val = (lid >= off) ? s_scan[lid - off] : 0u;
                    barrier();
                    s_scan[lid] += add_val;
                    barrier();
                }
                if (lid == 63u) {
                    uint wg_tot = s_scan[63u];
                    s_base = (wg_tot > 0u) ? atomicAdd(stroke_counters[0], wg_tot) : 0u;
                }
                barrier();

                uint local_off = s_scan[lid] - emit_cnt;
                uint max_strokes = uint(u_style_b.w);
                for (uint r = 0u; r < emit_cnt; ++r) {
                    uint dst = s_base + local_off + r;
                    if (dst < max_strokes) {
                        strokes[dst] = local_st[r];
                    }
                }
            }
        """,
    )


def _build_ribbon_draw_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="graphics",
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_STRUCT_STROKE,),
        storage_bufs=(
            (0, "StrokeGpu", "strokes[]", ("READ",)),
            (1, "uint", "stroke_counters[]", ("READ",)),
        ),
        vertex_ins=((0, "VEC2", "a_uv"),),
        interface_name="ribbon_iface",
        interface_vars=(
            ("smooth", "FLOAT", "v_u"),
            ("smooth", "FLOAT", "v_v_px"),
            ("flat", "FLOAT", "v_half_w"),
            ("flat", "FLOAT", "v_opacity"),
            ("flat", "VEC2", "v_break_u"),
            ("flat", "FLOAT", "v_len_px"),
        ),
        fragment_outs=((0, "FLOAT", "out_keep"),),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("INT", "u_base_stroke"),
        ),
        vertex_source="""
            float stroke_rand(uint s, uint salt) {
                uint x = pcg_hash(s ^ (salt * 747796405u));
                return float(x & 0x00FFFFFFu) / 16777215.0;
            }

            void main() {
                uint s_idx = uint(gpu_InstanceIndex) + uint(u_base_stroke);
                uint count = stroke_counters[0];
                if (s_idx >= count) {
                    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                    v_u = 0.0;
                    v_v_px = 0.0;
                    v_half_w = 0.0;
                    v_opacity = 0.0;
                    v_break_u = vec2(0.0);
                    v_len_px = 0.0;
                    return;
                }

                StrokeGpu st = strokes[s_idx];
                vec2 a = st.p0_p1.xy;
                vec2 b = st.p0_p1.zw;
                vec2 delta = b - a;
                float seg_len = length(delta);
                float opacity = st.style_a.y;
                if (seg_len < 1e-4 || opacity <= 1e-4) {
                    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                    v_u = 0.0;
                    v_v_px = 0.0;
                    v_half_w = 0.0;
                    v_opacity = 0.0;
                    v_break_u = vec2(0.0);
                    v_len_px = 0.0;
                    return;
                }

                vec2 t_hat = delta / seg_len;
                float width_px = st.style_a.x;
                float over_a = st.style_a.z;
                float over_b = st.style_a.w;
                float h = st.style_b.x;
                float scale = max(1e-4, st.style_b.w);
                uint s0 = st.meta.x;

                float turn = radians(mix(-0.7, 0.7, stroke_rand(s0, 1u)) * h);
                float cs = cos(turn);
                float sn = sin(turn);
                vec2 t_rot = vec2(t_hat.x * cs - t_hat.y * sn, t_hat.x * sn + t_hat.y * cs);
                vec2 n_rot = vec2(-t_rot.y, t_rot.x);
                vec2 p_start = a - t_rot * over_a;
                float total = max(1.0, seg_len + over_a + over_b);

                float bow = mix(-1.0, 1.0, stroke_rand(s0, 2u)) * h * (0.4 * scale + 0.006 * total);
                float wav = h * 0.55 * scale;
                float f1 = mix(1.2, 2.2, stroke_rand(s0, 3u));
                float f2 = mix(3.5, 6.0, stroke_rand(s0, 4u));
                float p1 = 6.2831853 * stroke_rand(s0, 5u);
                float p2 = 6.2831853 * stroke_rand(s0, 6u);

                float u = clamp(a_uv.x, 0.0, 1.0);
                float side = a_uv.y;
                float pi_u = 3.14159265 * u;
                float off = bow * sin(pi_u)
                          + wav * sin(6.2831853 * f1 * u + p1)
                          + 0.5 * wav * sin(6.2831853 * f2 * u + p2);
                float doff = bow * 3.14159265 * cos(pi_u)
                           + wav * 6.2831853 * f1 * cos(6.2831853 * f1 * u + p1)
                           + 0.5 * wav * 6.2831853 * f2 * cos(6.2831853 * f2 * u + p2);

                vec2 tang = t_rot * total + n_rot * doff;
                float t_len = length(tang);
                vec2 t_dir = (t_len > 1e-5) ? (tang / t_len) : t_rot;
                vec2 n_dir = vec2(-t_dir.y, t_dir.x);

                float swell = 0.55 + 0.45 * pow(max(sin(pi_u), 0.0), 0.6);
                float gf = mix(2.0, 5.0, stroke_rand(s0, 7u));
                float gp = 6.2831853 * stroke_rand(s0, 8u);
                float grain = 1.0 + 0.12 * sin(6.2831853 * gf * u + gp);
                float half_w = 0.5 * width_px * swell * grain;

                const float aa_pad = 0.85;
                float v_off = side * (half_w + aa_pad);
                float u_ext = (a_uv.x < 0.01) ? -aa_pad : ((a_uv.x > 0.99) ? aa_pad : 0.0);

                vec2 pos_px = p_start + t_rot * (u * total) + n_rot * off + t_dir * u_ext + n_dir * v_off;
                vec2 wh = vec2(float(u_image_size.x), float(u_image_size.y));
                vec2 ndc = (pos_px / wh) * 2.0 - 1.0;
                gl_Position = vec4(ndc, 0.0, 1.0);

                v_u = u + u_ext / total;
                v_v_px = v_off;
                v_half_w = half_w;
                v_opacity = opacity;
                v_break_u = st.style_b.yz;
                v_len_px = total;
            }
        """,
        fragment_source="""
            void main() {
                if (v_opacity <= 1e-4) discard;
                float v_along = v_u * v_len_px;
                float cov_x = max(0.0, min(v_len_px, v_along + 0.5) - max(0.0, v_along - 0.5));
                float cov_y = max(0.0, min(v_half_w, v_v_px + 0.5) - max(-v_half_w, v_v_px - 0.5));
                float cov = clamp(cov_x * cov_y, 0.0, 1.0);

                if (v_break_u.y > v_break_u.x) {
                    float d_in = (v_u - v_break_u.x) * v_len_px;
                    float d_out = (v_break_u.y - v_u) * v_len_px;
                    float in_gap = smoothstep(-0.75, 0.75, min(d_in, d_out));
                    cov *= (1.0 - in_gap);
                }

                float a = clamp(cov * v_opacity, 0.0, 1.0);
                if (a <= 1e-4) discard;
                out_keep = 1.0 - a;
            }
        """,
    )


def _build_ink_composite_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        images=(
            (0, "RGBA16F", "FLOAT_2D", "fill_canvas", ("READ",)),
            (1, "R32F", "FLOAT_2D", "ink_keep", ("READ",)),
            (2, "RGBA16F", "FLOAT_2D", "out_canvas", ("WRITE",)),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("VEC4", "u_ink_params"),   # rgb=INK_COLOR, w=ink_enabled
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= u_image_size.x || p.y >= u_image_size.y) return;
                vec3 fill = imageLoad(fill_canvas, p).rgb;
                vec3 rgb = fill;
                if (u_ink_params.w > 0.5) {
                    float keep = clamp(imageLoad(ink_keep, p).r, 0.0, 1.0);
                    rgb = mix(u_ink_params.rgb, fill, keep);
                }
                imageStore(out_canvas, p, vec4(rgb, 1.0));
            }
        """,
    )


class ContourExtractPass:
    """Extracts, Hi-Z culls, compacts, and expands ink contours cleanly on GPU."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._ubo: Any = None
        self._ground_buf: Any = None
        self._ground_cap: int = 0
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p3_clear_buffers", _build_clear_buffers_spec)
        shaders.register("p3_edge_classify", _build_edge_classify_spec)
        shaders.register("p3_ground_project", _build_ground_project_spec)
        shaders.register("p3_stroke_expand", _build_stroke_expand_spec)

    def _upload_uniforms(
        self,
        gpu: Any,
        *,
        vp_rev: np.ndarray,
        cam_pos_or_fwd: tuple[float, float, float],
        perspective: bool,
        w: int,
        h: int,
    ) -> None:
        arr = np.empty(28, dtype=np.float32)
        arr[0:16] = np.asarray(vp_rev, dtype=np.float32).reshape(4, 4).flatten(order="F")
        arr[16:20] = (
            float(cam_pos_or_fwd[0]),
            float(cam_pos_or_fwd[1]),
            float(cam_pos_or_fwd[2]),
            1.0 if perspective else 0.0,
        )
        arr[20:24] = (float(w), float(h), 1.0 / max(1.0, float(w)), 1.0 / max(1.0, float(h)))
        arr[24:28] = (0.012, 0.04, 3e-4, 0.0)
        ubo_buf = gpu.types.Buffer("FLOAT", [28], arr)
        if self._ubo is not None and hasattr(self._ubo, "update"):
            self._ubo.update(ubo_buf)
        else:
            self._ubo = gpu.types.GPUUniformBuf(ubo_buf)

    def execute(
        self,
        *,
        gbuf_depth: PooledTexture,
        gbuf_packed: PooledTexture,
        hiz: HiZPyramid,
        tlas_buffer: PooledBuffer | None,
        edge_groups: Sequence[ContourEdgeGroup],
        raw_segments: PooledBuffer,
        tile_density: PooledBuffer,
        seg_counters: PooledBuffer,
        strokes: PooledBuffer,
        stroke_counters: PooledBuffer,
        vp_rev: np.ndarray,
        cam_pos_or_fwd: tuple[float, float, float],
        perspective: bool,
        line_style: LineStyleParams,
        ground_segments: np.ndarray | None,
        max_segments: int,
        max_strokes: int,
    ) -> int:
        if not self._caps.has_gpu:
            return 0

        import gpu  # type: ignore

        w, h = gbuf_depth.desc.width, gbuf_depth.desc.height
        tw = max(1, (w + 15) // 16)
        th = max(1, (h + 15) // 16)
        tile_count = tw * th
        dispatches = 0

        s_clr = self._shaders.get(ShaderKey.make("p3_clear_buffers", backend=self._caps.backend))
        s_clr.bind()
        s_clr.storage_block("tile_density", tile_density.handle)
        s_clr.storage_block("seg_counters", seg_counters.handle)
        s_clr.storage_block("stroke_counters", stroke_counters.handle)
        s_clr.uniform_int("u_tile_count", tile_count)
        gpu.compute.dispatch(s_clr, (max(4, tile_count) + 63) // 64, 1, 1)
        dispatches += 1

        self._upload_uniforms(
            gpu,
            vp_rev=vp_rev,
            cam_pos_or_fwd=cam_pos_or_fwd,
            perspective=perspective,
            w=w,
            h=h,
        )

        # Pick fine (~8x8 px block) & coarse (~32x32 px block) Hi-Z mip levels within bounds
        n_mips = max(1, len(hiz.mips))
        fine_idx = min(2, n_mips - 1)
        coarse_idx = min(4, n_mips - 1)
        hiz_fine = hiz.mips[fine_idx]
        hiz_coarse = hiz.mips[coarse_idx]

        if edge_groups and tlas_buffer is not None:
            s_cls = self._shaders.get(ShaderKey.make("p3_edge_classify", backend=self._caps.backend))
            for grp in edge_groups:
                edge_buf = grp.edge_buffer if grp.edge_buffer is not None else grp.blas.edge_buffer
                vert_buf = grp.blas.vertex_buffer
                edge_count = int(grp.blas.edge_count)
                if grp.instance_count <= 0 or edge_count <= 0 or edge_buf is None or vert_buf is None:
                    continue

                s_cls.bind()
                s_cls.uniform_block("u_contour", self._ubo)
                s_cls.image("gbuf_depth", gbuf_depth.handle)
                s_cls.image("gbuf_packed", gbuf_packed.handle)
                s_cls.image("hiz_fine", hiz_fine.handle)
                s_cls.image("hiz_coarse", hiz_coarse.handle)
                s_cls.storage_block("tlas_instances", tlas_buffer.handle)
                s_cls.storage_block("blas_verts", vert_buf.handle)
                s_cls.storage_block("blas_edges", edge_buf.handle)
                s_cls.storage_block("raw_segments", raw_segments.handle)
                s_cls.storage_block("tile_density", tile_density.handle)
                s_cls.storage_block("seg_counters", seg_counters.handle)
                s_cls.uniform_int("u_image_size", (w, h))
                s_cls.uniform_int("u_tile_grid", (tw, th))
                s_cls.uniform_int(
                    "u_dispatch_info",
                    (int(grp.base_instance), int(grp.instance_count), edge_count, int(max_segments)),
                )
                s_cls.uniform_int(
                    "u_hiz_sizes",
                    (
                        hiz_fine.desc.width,
                        hiz_fine.desc.height,
                        hiz_coarse.desc.width,
                        hiz_coarse.desc.height,
                    ),
                )
                s_cls.uniform_int("u_hiz_shifts", (fine_idx + 1, coarse_idx + 1))
                total_work = int(grp.instance_count) * edge_count
                gpu.compute.dispatch(s_cls, (total_work + 63) // 64, 1, 1)
                dispatches += 1

        if line_style.ground and ground_segments is not None and len(ground_segments) > 0:
            g_cnt = int(len(ground_segments))
            g_vec4 = np.ones((g_cnt * 2, 4), dtype=np.float32)
            g_vec4[:, :3] = np.asarray(ground_segments, dtype=np.float32).reshape(g_cnt * 2, 3)
            g_flat = np.ascontiguousarray(g_vec4.reshape(-1))
            if self._ground_buf is None or self._ground_cap < g_flat.size:
                self._ground_buf = gpu.types.GPUStorageBuf(g_flat)
                self._ground_cap = int(g_flat.size)
            else:
                self._ground_buf.update(g_flat)

            s_gnd = self._shaders.get(ShaderKey.make("p3_ground_project", backend=self._caps.backend))
            s_gnd.bind()
            s_gnd.uniform_block("u_contour", self._ubo)
            s_gnd.image("gbuf_depth", gbuf_depth.handle)
            s_gnd.storage_block("ground_pts", self._ground_buf)
            s_gnd.storage_block("raw_segments", raw_segments.handle)
            s_gnd.storage_block("seg_counters", seg_counters.handle)
            s_gnd.uniform_int("u_image_size", (w, h))
            s_gnd.uniform_int("u_ground_count", g_cnt)
            s_gnd.uniform_int("u_max_segments", int(max_segments))
            gpu.compute.dispatch(s_gnd, (g_cnt + 63) // 64, 1, 1)
            dispatches += 1

        scale = float(h) / 1000.0
        fmask = (
            (1 if line_style.double_stroke else 0)
            | (2 if line_style.breaks else 0)
            | (4 if line_style.construction else 0)
            | (8 if line_style.outlines else 0)
        )
        s_exp = self._shaders.get(ShaderKey.make("p3_stroke_expand", backend=self._caps.backend))
        s_exp.bind()
        s_exp.image("gbuf_depth", gbuf_depth.handle)
        s_exp.storage_block("raw_segments", raw_segments.handle)
        s_exp.storage_block("tile_density", tile_density.handle)
        s_exp.storage_block("seg_counters", seg_counters.handle)
        s_exp.storage_block("strokes", strokes.handle)
        s_exp.storage_block("stroke_counters", stroke_counters.handle)
        s_exp.uniform_int("u_image_size", (w, h))
        s_exp.uniform_int("u_tile_grid", (tw, th))
        s_exp.uniform_float(
            "u_style_a",
            (
                float(line_style.hand),
                float(line_style.width),
                float(line_style.profile_scale),
                float(line_style.overshoot),
            ),
        )
        s_exp.uniform_float(
            "u_style_b",
            (float(line_style.opacity), scale, float(fmask), float(max_strokes)),
        )
        s_exp.uniform_int("u_max_raw_segments", int(max_segments))
        gpu.compute.dispatch(s_exp, (int(max_segments) + 63) // 64, 1, 1)
        dispatches += 1
        return dispatches

    def close(self) -> None:
        self._ubo = None
        self._ground_buf = None
        self._ground_cap = 0


class WavefrontRibbonPass:
    """Instanced hardware-MULTIPLY brush-ribbon rasterizer writing coverage into R32F ink_keep."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps, segments: int = 16) -> None:
        self._shaders = shaders
        self._caps = caps
        self._segments = max(1, int(segments))
        self._strip_batch: Any = None
        self._strip_vbo: Any = None
        self._fb: Any = None
        self._fb_key: int | None = None
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p3_ribbon_draw", _build_ribbon_draw_spec)

    def _ensure_framebuffer(self, ink_keep: PooledTexture) -> Any:
        key = id(ink_keep.handle)
        if self._fb is None or self._fb_key != key:
            import gpu  # type: ignore

            self._fb = gpu.types.GPUFrameBuffer(color_slots=[ink_keep.handle])
            self._fb_key = key
        return self._fb

    def execute(
        self,
        *,
        strokes: PooledBuffer,
        stroke_counters: PooledBuffer,
        ink_keep: PooledTexture,
        draw_capacity: int,
        hand: float,
    ) -> int:
        if not self._caps.has_gpu:
            return 0

        import gpu  # type: ignore

        if self._strip_batch is None:
            self._strip_batch, self._strip_vbo = create_ribbon_strip_batch(self._segments)

        fb = self._ensure_framebuffer(ink_keep)
        shader = self._shaders.get(ShaderKey.make("p3_ribbon_draw", backend=self._caps.backend))
        w, h = ink_keep.desc.width, ink_keep.desc.height

        with fb.bind():
            gpu.state.blend_set("NONE")
            fb.clear(color=(1.0, 1.0, 1.0, 1.0))
            if draw_capacity > 0 and self._strip_batch is not None:
                gpu.state.depth_test_set("NONE")
                gpu.state.depth_mask_set(False)
                gpu.state.face_culling_set("NONE")
                gpu.state.blend_set("MULTIPLY")
                shader.bind()
                shader.storage_block("strokes", strokes.handle)
                shader.storage_block("stroke_counters", stroke_counters.handle)
                shader.uniform_int("u_image_size", (w, h))
                shader.uniform_int("u_base_stroke", 0)
                self._strip_batch.draw_instanced(shader, instance_count=int(draw_capacity))

        gpu.state.blend_set("NONE")
        return 1 if draw_capacity > 0 else 0

    def close(self) -> None:
        self._fb = None
        self._fb_key = None
        self._strip_batch = None
        self._strip_vbo = None


class InkCompositePass:
    """Blends INK_COLOR onto fill_canvas modulated by hardware-multiplied R32F ink_keep."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p3_ink_composite", _build_ink_composite_spec)

    def execute(
        self,
        *,
        fill_canvas: PooledTexture,
        ink_keep: PooledTexture,
        out_canvas: PooledTexture,
        ink_enabled: bool,
    ) -> None:
        if not self._caps.has_gpu:
            return

        import gpu  # type: ignore

        w, h = out_canvas.desc.width, out_canvas.desc.height
        cs = self._shaders.get(ShaderKey.make("p3_ink_composite", backend=self._caps.backend))
        cs.bind()
        cs.image("fill_canvas", fill_canvas.handle)
        cs.image("ink_keep", ink_keep.handle)
        cs.image("out_canvas", out_canvas.handle)
        cs.uniform_int("u_image_size", (w, h))
        cs.uniform_float(
            "u_ink_params",
            (
                INK_COLOR[0] / 255.0,
                INK_COLOR[1] / 255.0,
                INK_COLOR[2] / 255.0,
                1.0 if ink_enabled else 0.0,
            ),
        )
        gpu.compute.dispatch(cs, (w + 7) // 8, (h + 7) // 8, 1)

    def close(self) -> None:
        return None
