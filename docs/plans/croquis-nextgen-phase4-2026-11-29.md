# Croquis Next-Gen Phase 4: Composite, Paper Grain, Color Management & Live VIEW_3D Integration

Date: 2026-11-30
Status: Completed
Target Blender: 5.3.0+ (`VULKAN` & `OPENGL`)
Verified Source SHA-256: `1aed3e8243442d221d600519628085f03b73a885539624a628b0fdf6a6a07e2f` (`82` files)
Verified Validation SHA-256: `9c464636dda7a037251774417a003cefb96604429b9ba398e447c2f3655827cb` (`62` files)

---

## 1. Scope & Goals

Phase 4 completes the end-to-end GPU illustration pipeline inside `croquis_blender/renderer/` and wires an opt-in, zero-regression integration into `CROQUIS_GPU` (`props.py`, `ui.py`, `engine.py`):

1. **`PaperSheetPass` (`croquis_blender/renderer/passes/paper_composite.py`):**
   - Procedural GPU paper synthesis for all 7 Croquis paper presets (`cream`, `white`, `kraft` with directional fibres, `grey`, `tracing` with dual-frequency cloud grain, `grid` ruled lines, `dots` dotted grid).
   - Custom paper image support (`custom`): tiled when width `< 1000 px`, center-cropped aspect-fill bilinear resample otherwise, uploaded cleanly and read via `imageLoad` (avoiding the Blender 5.3 OpenGL multi-sampler bug).
   - Resident paper cache keyed by `(texture_handle_id, w, h, kind, seed, custom_token)` so camera orbit incurs `0` GPU dispatches.
2. **`SubjectFadePass` (`croquis_blender/renderer/passes/paper_composite.py`):**
   - 100% GPU-resident subject bounding-box & ground-plane exclusion (`p4_subject_clear`, `p4_subject_reduce` with `shared` workgroup atomics, `p4_subject_finalize`) computing the 16-byte `fade_ellipse` SSBO with zero CPU readbacks.
3. **`PaperFinishCompositePass` (`croquis_blender/renderer/passes/paper_composite.py`):**
   - Pigment edge darkening / watercolour backrun rim boost & paper-tooth highlight preservation.
   - Ragged unfinished-edge fade driven by GPU `fade_ellipse` + `smooth_value_noise`.
   - Exact opaque paper and transparent-film (`film_rgba` + `rgba`) compositing with model `opacity`.
   - Scene-linear conversion (`srgb_to_linear`) so Blender's `GPUViewport` OCIO display transform produces accurate output across `Standard`, `AgX`, looks, exposure, gamma, and curve mapping without double gamma.
4. **`PresentPass` (`croquis_blender/renderer/passes/paper_composite.py`):**
   - Fullscreen textured quad presentation using `ALPHA_PREMULT`, aspect-fit letterboxing / `image_rect`, and full GPU state save/restore.
5. **Unified 10-Pass `Phase4Pipeline` (`croquis_blender/renderer/passes/phase4_pipeline.py`):**
   - Declarative RenderGraph orchestrating `gbuffer -> hiz + shadow_map -> shade_eval -> regional_shading + contour_extract + subject_fade -> wavefront_ribbon + paper_sheet -> paper_finish_composite` with dead-pass culling (`shadows=False`, `weight=0`, `unfinished=False`).
   - Supports independent `shadow_tlas_buffer` / `shadow_draw_groups` so frustum-culled cameras still receive shadows from off-screen casters.
6. **Incremental Scene Bridge & Viewport Session (`croquis_blender/renderer/pipelines/`):**
   - `BlenderSceneBridge`: incremental depsgraph dirty tracking (`ignore Camera/Scene/World`, `Light` sun-only, `Material/ShaderNodeTree` material-only, transform-only `Object` instances-only), persistent `BlasPool` / `FlatMeshBatch` reuse with `sharp_edge` + material seam flags, and native `cull_and_pack_tlas` camera frustum culling.
   - `NextGenViewportSession`: manages pooled GPU resources cleanly across live `VIEW_3D` redraws with zero mid-frame CPU readbacks.
7. **Opt-In `CROQUIS_GPU` Integration (`props.py`, `ui.py`, `engine.py`):**
   - Independent `Scene.croquis.renderer_backend` (`legacy` default / `nextgen`) plus `CROQUIS_NEXTGEN_ENGINE` env override, preserving 100% of legacy baseline contracts (`check_feature_contract.py`, `viewport_smoke.py`).

---

## 2. Blender 5.3 RHI Contracts Enforced

- **Compute textures (`>= 2` inputs):** Use `image(..., ("READ",))` + `imageLoad` (max 8 images/shader); never bind `>= 2` compute `uniform_sampler` textures on OpenGL.
- **Instancing builtin:** `gpu_InstanceIndex` in all vertex shaders.
- **Compute `shared` + `barrier()`:** Declare `shared` arrays in `ShaderSpec.typedefs`; ensure all workgroup threads reach every `barrier()` uniformly with no early `return`.
- **Push constants:** Keep `<= 128B`; never declare unused push constants; keep float matrices in `GPUUniformBuf`.
- **Reserved GLSL identifiers:** Avoid `packed`, `sample`, `input`, `output`, `filter`, `active`, `patch`, `common`.

---

## 3. Verification Checklist & Measured Results

- [x] **Headless CPython Unit Tests:** `pytest -q tests/test_nextgen_core.py tests/test_nextgen_phase2.py tests/test_nextgen_phase3.py tests/test_nextgen_phase4.py` -> `23 passed in 1.33s`
- [x] **Core Suite (`tools/check.py --suite core`):** Passed (`54 passed in 3.13s` + `check_contracts.py` ok) -> `build/checks/nextgen-phase4-core-v2/manifest.json`
- [x] **Feature Contract Regression (`check_feature_contract`):** Passed (`FEATURE_CONTRACT_FAILURES: 0`) -> `build/checks/nextgen-phase4-contract-v2/manifest.json`
- [x] **Phase 4 GPU Smoke (`nextgen_phase4_smoke`) on Vulkan & OpenGL:**
  - Vulkan: `build/checks/nextgen-phase4-vulkan-v5/manifest.json` — All 8 cases passed:
    - Procedural papers (`cream`, `white`, `kraft`, `grey`, `tracing`, `grid`, `dots`) + repeat cache hit (`paper_cache_hit=True`), `min_pair_diff=0.02915`, `cpu_ref_mean_err <= 0.00263`.
    - Custom paper (`< 1000 px` tiling & `>= 1000 px` center-crop bilinear) verified.
    - Pure-GPU `SubjectFadePass` ground slab exclusion: `fade_ellipse=[74.5, 99.5, 107.78, 131.57]`, `max_fade_delta=0.440`, `unfinished=False` culls `subject_fade`.
    - Pigment backrun polish: `max_delta=0.120` over `2522` wash pixels (sky corners unchanged `< 1e-4`).
    - Transparent film (`opacity` `0 / 50 / 100%`): sky corner `0.0`, model min alpha `0.0 / 0.5 / 1.0`.
    - Color management & `PresentPass`: `srgb_to_linear_max_err=9.94e-4`, `present_scene_linear_err=5.96e-8`, `agx_display_err=2.68e-6`, `gpu_state_restored=True`.
    - 6/6 distinct presets (`min_pairwise_mean_diff=0.02360`).
    - **1080p 12-instance 10-pass warm 10-frame benchmark (`readback_pixel_sync`, target `<= 16.7 ms`):**
      - Vulkan: `ink=3.391 ms` (`8` passes), `colour_marker=4.979 ms` (`10` passes), `watercolour=6.343 ms` (`10` passes).
  - OpenGL: `build/checks/nextgen-phase4-opengl-v1/manifest.json` — Exact cross-backend output parity (`fade_ellipse=[74.5, 99.5, 107.78, 131.57]`, backrun `2522` px, `present_scene_linear_err=5.96e-8`, `agx_display_err=2.68e-6`):
    - **1080p warm 10-frame mean:** `ink=5.381 ms`, `colour_marker=7.561 ms`, `watercolour=8.846 ms`.
- [x] **Live Windowed `VIEW_3D` Smoke (`nextgen_viewport_smoke`) on Vulkan & OpenGL:**
  - Vulkan (`build/checks/nextgen-phase4-vp-vulkan-v1/manifest.json`): Passed (`12/12` orbit frames published, `blas_misses: 1 -> 1` zero rebuilds, `fast_path_syncs=13`, `cleanup_ok=True`).
  - OpenGL (`build/checks/nextgen-phase4-vp-opengl-v1/manifest.json`): Passed (`12/12` orbit frames published, `blas_misses: 1 -> 1` zero rebuilds, `fast_path_syncs=13`, `cleanup_ok=True`).
- [x] **Regressions on Final Source SHA:**
  - Legacy `viewport_smoke` (Vulkan): `build/checks/nextgen-phase4-legvp-vulkan-v1/manifest.json` — Passed (`cleanup_ok=True`).
  - Phase 3 `nextgen_phase3_smoke` (Vulkan): `build/checks/nextgen-phase4-p3reg-vulkan-v1/manifest.json` — Passed.
