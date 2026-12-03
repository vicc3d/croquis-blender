# Croquis Next-Gen Phase 3 Plan: GPU Contour Extraction, Compaction & Wavefront Brush-Ribbon Rasterization

Date: 2026-11-29
Parent Architecture: [docs/plans/croquis-nextgen-architecture-2026-11-29.md](croquis-nextgen-architecture-2026-11-29.md)
Status: Completed

## Verified Blender 5.3 RHI Contracts (Inherited from Phases 0 & 2)
- **Zero Multi-Sampler Compute Shaders:** In Blender 5.3's OpenGL backend, binding `>= 2` compute `uniform_sampler` textures overwrites sampler slot `0` with the last-bound texture. Every multi-texture compute shader in Phase 3 binds all read-only texture inputs via `image(..., ("READ",))` + `imageLoad(img, coord)` (2 arguments, `<= 8` total images per shader).
- **Uniform Barriers in Workgroup Compaction:** Declare `shared` arrays inside `ShaderSpec.typedefs` (`typedef_source`) and keep all workgroup threads executing past every `barrier()` without early `return` before scan reduction (`p3_edge_classify`, `p3_stroke_expand`).
- **Vertex Instancing Builtin:** Use `gpu_InstanceIndex` in instanced graphics shaders (`p3_ribbon_draw`).
- **Hardware `MULTIPLY` Blend on `R32F`:** Clear `ink_keep` (`R32F`) to `1.0`, set `gpu.state.blend_set("MULTIPLY")`, draw instanced brush ribbons outputting `out_keep = 1.0 - cov * opacity`, and restore `gpu.state.blend_set("NONE")`.
- **Push Constants & Uniforms:** Keep push constants `<= 128B`; keep float transform/bias parameters in 16B-aligned `GPUUniformBuf` (`ContourUniforms`).

## Unified 8-Pass Phase 3 RenderGraph DAG

```text
TLAS + BLAS (Edges) + Materials
   │
   ▼
[1. gbuffer] (Graphics MRT Reversed-Z)
   ├─ gbuf_depth_r32f (R32F)
   └─ gbuf_packed (RGBA32UI)
   │
   ├──────────────────────────┬─────────────────────────┐
   ▼                          ▼                         │
[2. hiz] (Compute)     [3. shadow_map] (Optional)       │
   RG32F mip pyramid      (culled if !shadows)          │
   │                          │                         │
   └────────────┬─────────────┘                         │
                ▼                                       │
         [4. shade_eval] (Compute 8x8)                  │
                │                                       │
                ▼                                       ▼
      [5. regional_shading]                   [6. contour_extract] (Compute 64-wide)
         fill_canvas (RGBA16F)                   ├─ p3_clear_buffers (tile_density, counters)
                │                                ├─ p3_edge_classify (Hi-Z + depth walk + scan compact)
                │                                ├─ p3_ground_project (optional ground guide lines)
                │                                └─ p3_stroke_expand (crowd simplify + double + construction)
                │                                -> strokes SSBO + stroke_counters[0]
                │                                       │
                │                                       ▼
                │                             [7. wavefront_ribbon] (Graphics Instanced MULTIPLY)
                │                                Draws 16-segment ribbons (turn, bow, waver, swell, breaks)
                │                                -> ink_keep (R32F)  [passes 6 & 7 culled if width <= 0]
                │                                       │
                └───────────────────┬───────────────────┘
                                    ▼
                           [8. ink_composite] (Compute 8x8)
                              Blends INK_COLOR over fill_canvas using ink_keep
                              -> composite_canvas (RGBA16F)
```

## std430 GPU Buffer Layouts
- `BlasEdgeGpu` (**48B**, matches `EDGE_RECORD_DTYPE` / `CroquisEdgeRecord`): `v0, v1, face0, face1` (`uvec4`), `n0.xyz + flags` (16B), `n1.xyz + edge_seed` (16B).
- `RawSegmentGpu` (**48B**): `p0_p1` (`vec4`), `flags, seed, lod_fade, depth_mid` (16B), `meta` (`vec4`).
- `StrokeGpu` (**64B**): `p0_p1` (`vec4`), `style_a` (`vec4`: width_px, opacity, over_a, over_b), `style_b` (`vec4`: bow_seed_norm, break_u0, break_u1, scale), `meta` (`uvec4`: seed, flags, seg_len_bits, spare).

## Conservative Hi-Z Occlusion Culling
- Compute Hi-Z pyramid uses exact ceil-half levels (`compute_hiz_mip_sizes`). Pixel `(x, y)` in level `0` maps to `ivec2(floor(coord)) >> (k + 1)` in `hiz_mips[k]`, which holds `(min_depth, max_depth)` over that conservative footprint.
- In Reversed-Z (`depth in [0, 1]`, larger = nearer), an edge with endpoint depths `(d0, d1)` has `seg_max_d = max(d0, d1)`. If the queried Hi-Z tile footprint reports `hiz_min > seg_max_d + eps`, every surface pixel covering that footprint is strictly nearer than the entire edge -> culled early without per-pixel walking.

## Verification Gates & Results (2026-11-29)
- **Core (`nextgen-phase3-core-v3` & host CPython pytest):** `49/49` pytest tests passed (`tests/test_nextgen_phase3.py`, `tests/test_nextgen_phase2.py`, `tests/test_nextgen_core.py`, and all existing core suites) + `tests/check_contracts.py` (`renderer contracts: ok`).
- **GPU Smoke Vulkan (`nextgen-phase3-vulkan-v3`):** `passed` on NVIDIA GeForce RTX 3060 (Blender 5.3.0):
  - `contour_hiz_and_visibility`: `candidate_edges=98`, `hiz_culled_edges=32`, `emitted_segments=57`, `dropped_segments=0`, `emitted_strokes=92` (`outline_strokes=47`, `double_strokes=33`, `construction_strokes=2`), `ink_dark_pixels=1852`, `ruler_hash_distinct=true`, `width_zero_culled=["contour_extract", "wavefront_ribbon"]`.
  - `all_6_presets_full_composite`: `6/6` distinct outputs (`ink`, `grey_marker`, `colour_marker`, `watercolour`, `hatched`, `contrast`).
  - `perf_1080p_full_phase3` (12-instance multi-object scene, 8 passes): `ink = 1.92 ms/frame`, `colour_marker = 2.49 ms/frame`, `watercolour = 3.43 ms/frame`.
- **GPU Smoke OpenGL (`nextgen-phase3-opengl-v2`):** `passed` on NVIDIA GeForce RTX 3060 (Blender 5.3.0):
  - Exact parity with Vulkan (`candidate_edges=98`, `hiz_culled_edges=32`, `emitted_segments=57`, `emitted_strokes=92`, `outline_strokes=47`, `double_strokes=33`, `construction_strokes=2`, `ink_dark_pixels=1852`).
  - `all_6_presets_full_composite`: `6/6` distinct outputs matching Vulkan statistics.
  - `perf_1080p_full_phase3` (12 instances, 8 passes): `ink = 1.36 ms/frame`, `colour_marker = 1.88 ms/frame`, `watercolour = 3.30 ms/frame`.
- **Phase 2 Regression (`nextgen-phase3-p2reg-vulkan-v1`):** `nextgen_phase2_smoke` `passed` on Vulkan (`1910` valid model px, `6/6` presets, no regressions).
