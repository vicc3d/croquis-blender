# Croquis Next-Gen Phase 2 Plan: G-Buffer MRT Reversed-Z, Hi-Z, GPU Shadows & Regional Shading

Date: 2026-11-29
Parent Architecture: [docs/plans/croquis-nextgen-architecture-2026-11-29.md](croquis-nextgen-architecture-2026-11-29.md)
Status: Completed

## Verified Blender 5.3 RHI Contracts (from Phase 0 & Phase 2)
- **Vertex Instancing Builtin:** `gpu_InstanceIndex` (verified on both Vulkan and OpenGL).
- **Compute `shared` Memory:** Declare workgroup arrays in `GPUShaderCreateInfo.typedef_source(...)` (`ShaderSpec.typedefs`), never in `compute_source(...)`.
- **Integer MRT Clear:** Always clear `[R32F, R32UI, RGBA32UI]` + `DEPTH_COMPONENT32F` via fullscreen clear shader pass (`depth_write("ANY")`, `gl_FragDepth = 0.0`), never relying solely on `GPUFrameBuffer.clear`.
- **Integer MRT Readback:** Never call `.read()` on `RGBA32UI` on CPU; consume on GPU via `texelFetch(UINT_2D, ...)` / `imageLoad` (`fb.read_color` only for test diagnostics when supported).
- **Multi-Texture Compute Reads (OpenGL & Vulkan Parity):** In Blender 5.3's OpenGL backend, binding `>= 2` compute `uniform_sampler` textures overwrites sampler slot `0` with the last-bound texture. Any compute pass reading `>= 2` textures must bind inputs via `image(..., ("READ",))` + `imageLoad` (keeping total images `<= 8` per shader). Single-sampler compute shaders (`<= 1` sampler) are unaffected.
- **Reversed-Z Mapping:** Blender 5.3 `gpu` RHI maps `gl_Position.z` in `[-1, 1]` -> `[0, 1]` on both Vulkan and OpenGL (`depth = z_ndc * 0.5 + 0.5`). Reversed-Z negates row 2 of the projection matrix (`near -> +1 -> depth=1.0`, `far -> -1 -> depth=0.0`, test `GREATER`, clear `0.0`). Unproject uses `z_ndc = depth * 2.0 - 1.0`.
- **Uniform Matrix Order & SSBO Binding:** `MAT4` push constants expect column-major `.flatten(order="F")`; SSBOs bind via `shader.storage_block(name, ssbo)`. Keep `GPUUniformBuf` to pure float fields (`16B`-aligned) and keep small integer dimensions/flags in `<= 16B` push constants.

## Phase 2 RenderGraph Passes

```text
TLAS + BLAS + Materials
   │
   ▼
[1. GBufferPass] (Graphics, MRT Reversed-Z)
   ├─ depth_hw (DEPTH_COMPONENT32F, GREATER, clear 0.0)
   ├─ depth_r32f (R32F: depth in [0, 1])
   ├─ face_id (R32UI: global/packed triangle ID + 1, 0 = sky)
   └─ packed (RGBA32UI: .x = obj_id, .y = oct_normal, .z = plane_hash, .w = marker+1 | (tone_u8 << 8) | (mat_id << 16))
   │
   ├──────────────────────────┐
   ▼                          ▼
[2. HiZPass] (Compute)    [3. ShadowMapPass] (Optional Graphics, 1024x1024 Reversed-Z Ortho)
   RG32F pyramid (min, max)   shadow_depth (R32F) + shadow_hw (DEPTH_COMPONENT32F)
   ceil(W/2) x ceil(H/2)      (culled when shadows == False)
   │                          │
   └────────────┬─────────────┘
                ▼
         [4. ShadeEvalPass] (Compute 8x8)
            ├─ Unprojects world P using inv_view_proj_rev
            ├─ 3-band lighting (>0.45 -> 0, >-0.05 -> 1, else 2)
            ├─ 4-sample cast shadow + virtual ground_z shadow (-> value = 3)
            └─ Wall/floor angle + PCG32 per-plane jitter
            -> shade_id (R32UI) + shade_aux (RG32UI)
                │
                ▼
         [5. RegionalShadingPass] (Compute 16x16 Tile Classify + Halo Dilate + Technique Fills)
            ├─ Tile classification (shared uint s_mask): 20 marker bits + shade/tone class bits
            ├─ Ink / Contrast mass (solid or dry brush)
            ├─ Marker: shifted separable blur + parallel nib strokes + PCG32 streak (MULTIPLY)
            ├─ Watercolour: organic bleed, blotch, paper grain, drying rim (MULTIPLY)
            └─ Hatching overlay: plane-aligned 4°-binned / 58° ink lines over values 2 & 3
            -> fill_canvas (RGBA16F)
```

## Verification Gates & Results (2026-11-29)
- **Core (`nextgen-phase2-core-v3` & host CPython pytest):** `45/45` pytest tests passed (`tests/test_nextgen_phase2.py`, `tests/test_nextgen_core.py`, and all existing core suites) + `tests/check_contracts.py` (`renderer contracts: ok`).
- **GPU Smoke Vulkan (`nextgen-phase2-vulkan-v4`):** `passed` on NVIDIA GeForce RTX 3060 (Blender 5.3.0).
  - NPOT `137x91` G-Buffer/Hi-Z/Shadows: `model_valid_pixels=1910`, `model_cast_shadow_pixels=488`, `cast_shadow_pixels=1367`, `ground_shadow_pixels=879`, `hiz_levels=8` exact `[0.0, 0.059249]`, `shadow_map` culled when `shadows=False`.
  - All 6 presets (`ink`, `grey_marker`, `colour_marker`, `watercolour`, `hatched`, `contrast`): `6/6` distinct outputs, zero warnings.
  - 1080p warm 10-frame mean: `colour_marker = 4.54 ms`, `watercolour = 4.02 ms`.
- **GPU Smoke OpenGL (`nextgen-phase2-opengl-v6`):** `passed` on NVIDIA GeForce RTX 3060 (Blender 5.3.0).
  - NPOT `137x91`: exact parity (`model_valid_pixels=1910`, `model_cast_shadow_pixels=488`, `cast_shadow_pixels=1367`, `ground_shadow_pixels=879`, `val_hist=[440, 912, 70, 1367]`).
  - All 6 presets: `6/6` distinct outputs matching Vulkan statistics (`min`, `mean`, `max_rb_chroma`) and zero warnings.
  - 1080p warm 10-frame mean: `colour_marker = 3.66 ms`, `watercolour = 3.70 ms`.
