# Croquis Next-Gen Architecture Plan (EEVEE + Cycles Principles)

Date: 2026-11-29
Status: Phases 0–4 Completed (Phase 5 Pending)
Target Blender: 5.3.0+ (Vulkan & OpenGL via `gpu` RHI)
Optional Native Accelerator: C++20 `croquis_native.dll` (`ctypes` ABI v1 + pure Python/NumPy parity fallback)

---

## 1. Architectural Vision & Artistic Contract

Croquis Next-Gen recreates the Croquis architectural/illustration renderer from scratch in parallel modules (`croquis_blender/renderer/` and `croquis_blender/native/`) using modern real-time and offline renderer design principles inspired by Blender EEVEE and Cycles, without breaking legacy `core/*` or `rendering/*` code paths until cutover in Phases 4–5.

### Artistic Fidelity & Parity Contract
- **All 6 Artistic Presets Preserved:** `ink`, `grey_marker`, `colour_marker`, `watercolour`, `hatched`, `contrast`.
- **Full Interactive Quality:** No quality downgrade during viewport camera motion.
- **Exports Preserved:** PNG (render & color-managed), SVG (vector + hybrid raster), and PDF.
- **Legacy Bottlenecks Replaced with 100% GPU-Native Algorithms:**
  - Replace per-stroke CPU MT19937 RNG with stateless GPU deterministic PRNG (`PCG32` keyed by object/edge/stroke/layer seed).
  - Replace CPU/FP64 global tie-breaking and CPU `O(V^2)` even-odd polygon scanlines with Reversed-Z MRT G-Buffer, integer object/material/face IDs, and GPU `MULTIPLY`/coverage blending + tile classification.
  - Replace 47 fixed unculled full-screen marker layers with GPU tile classification, compacted tile/stroke lists, and wavefront Compute + instanced Graphics dispatch.
  - Eliminate mid-frame synchronous CPU/GPU readbacks (`GPUTexture.read()` / `GPUStorageBuf.read()` during interactive rendering).
- **Performance Targets (1080p on RTX 3060):**
  - Saved reference scenes: `<= 16.7 ms` per frame (`60+ FPS`).
  - Heavy multi-instance scenes: `<= 33.3 ms` per frame (`30+ FPS`).

---

## 2. Parallel Module Layout

```text
croquis_blender/
├── renderer/                   # Next-Gen pure GPU/RHI + Render Graph + Scene
│   ├── __init__.py
│   ├── rhi/
│   │   ├── __init__.py
│   │   ├── device.py           # DeviceCaps, backend detection (Vulkan/OpenGL), limits & feature flags
│   │   ├── telemetry.py        # GpuTelemetry: pass timings, memory counters, frame budgets
│   │   ├── resource_pool.py    # Pooled GPUTexture & GPUStorageBuf allocation keyed by descriptor + alias tracking
│   │   └── shader_lib.py       # ShaderKey, GPUShaderCreateInfo builder, cached compiled shader library
│   ├── render_graph/
│   │   ├── __init__.py
│   │   ├── graph.py            # Declarative RenderGraph, PassNode, ResourceHandle, read/write hazard DAG & culling
│   │   └── executor.py         # Compiles & executes RenderGraph via ResourcePool & RHI without mid-frame stalls
│   ├── scene/
│   │   ├── __init__.py
│   │   ├── blas_pool.py        # Bottom-Level Asset Storage (per-mesh cached edge/tri topology & GPU buffers)
│   │   └── tlas.py             # Top-Level Acceleration Structure (instances, AABB culling, distance fade, SSBO pack)
│   ├── passes/                 # (Phases 2–4) G-Buffer, Hi-Z, Shadows, Marker/Watercolour/Hatch, Contour, Composite
│   └── pipelines/              # (Phases 4–5) Viewport, F12 RenderEngine, SVG/PDF Exporter
└── native/                     # Optional C++20 native accelerator (MSVC 2022 / CMake) + Python/NumPy fallback
    ├── __init__.py
    ├── loader.py               # ctypes ABI v1 loader, search order, exact NumPy fallback parity
    ├── CMakeLists.txt
    ├── include/
    │   └── croquis_native.h    # Stable extern "C" ABI v1 declarations
    ├── src/
    │   └── croquis_native.cpp  # Mesh topology/edge extraction, frustum culling/TLAS pack, (Phase 5 SVG/PDF)
    └── bin/                    # (Phase 5) Packaged croquis_native.dll for distribution
```

---

## 3. Core Subsystems Design

### 3.1 RHI & Telemetry (`croquis_blender/renderer/rhi/`)
- **`DeviceCaps` (`device.py`):** Probes active Blender `gpu.platform` (`VULKAN`, `OPENGL`, `METAL`, `NONE`), instance-index builtin variant (`gpu_InstanceIndex` vs `gl_InstanceID`), supported render target formats (`R32F`, `RGBA16F`, `R32UI`, `RGBA32UI`, `DEPTH_COMPONENT32F`), and compute subgroup/workgroup limits. Ensures `gpu.init()` in background runs.
- **`ResourcePool` (`resource_pool.py`):** Tracks persistent and transient `GPUTexture` / `GPUStorageBuf` allocations. Implements frame-lifetime pooling, reference-counted release, explicit `.free()` cleanup on shutdown (avoiding Blender 5.3 Vulkan destruction crashes), and allocation statistics.
- **`ShaderLibrary` (`shader_lib.py`):** Hashable `ShaderKey` (pass name, permutation defines, format tags, backend overrides) -> compiles `gpu.types.GPUShaderCreateInfo` once per key and exposes `.clear()` for safe teardown.
- **`GpuTelemetry` (`telemetry.py`):** Lightweight per-pass CPU dispatch timing and GPU resource footprint reporting without forcing `glFinish` / synchronous readbacks in hot interactive loops (explicit sync allowed only in diagnostic/benchmark modes).

### 3.2 Declarative Render Graph (`croquis_blender/renderer/render_graph/`)
- **`RenderGraph` & `PassNode` (`graph.py`):**
  - Resources (`TextureDesc`, `BufferDesc`) imported as external targets or declared as transient virtual resources (`ResourceHandle`).
  - Passes declare typed `reads` and `writes` (`UsageKind`: `SAMPLED`, `COLOR_ATTACHMENT`, `DEPTH_ATTACHMENT`, `STORAGE_READ`, `STORAGE_WRITE`, `INDIRECT`).
  - Topological compilation computes pass execution order, culls unreferenced dead passes whose outputs neither reach external targets nor are marked `side_effect=True`, and computes transient resource lifetimes (`first_use`, `last_use`) for memory aliasing in `ResourcePool`.
- **`GraphExecutor` (`executor.py`):** Allocates transient resources just-in-time from `ResourcePool`, invokes pass callbacks with resolved physical RHI handles and barriers, recycles resources at `last_use`, and records telemetry.

### 3.3 BLAS / TLAS Scene Representation (`croquis_blender/renderer/scene/`)
- **`BlasPool` (`blas_pool.py`):**
  - Caches static mesh geometry per asset identity + revision token (`mesh_key`, `version`).
  - Extracts indexed triangles, vertex positions/normals, sharp/crease/silhouette edge pairs and adjacent face normals using `croquis_native` (or Python/NumPy parity fallback), classifying edges consistently with `HARD_ANGLE = 30.0` deg and `FLAT_ANGLE = 0.5` deg.
  - Lazily uploads static vertex/index/edge SSBOs to GPU once and reuses them across all instances and camera frames.
- **`TlasScene` (`tlas.py`):**
  - Holds dynamic per-frame instances (`model_matrix`, `blas_key`, `material_id`, `object_id`, `local_aabb`).
  - Computes world-space AABBs, performs 6-plane view-frustum culling, distance computation / LOD fade factor, and packs tightly aligned std430 `TlasInstanceGpu` structs (`ctypes`/NumPy buffer -> single SSBO upload per frame).

### 3.4 Native C++20 Accelerator (`croquis_blender/native/`)
- **Design Rule:** Strictly optional accelerator with `ctypes` ABI v1 (`CROQUIS_ABI_VERSION = 1`).
- **Search Order in `loader.py`:**
  1. `croquis_blender/native/bin/<platform>/croquis_native.dll` (Phase 5 packaged location)
  2. `<repo_root>/build/native/croquis_native.dll` (Phase 1–4 development build)
  3. Optional `CROQUIS_NATIVE_LIB` env var
  4. Pure Python + NumPy fallback implementing identical math, structs, and deterministic outputs.
- **ABI v1 Functions:**
  - `uint32_t croquis_abi_version(void)`
  - `int32_t croquis_extract_mesh_topology(...)` — builds deduplicated undirected edges, computes face normals & dihedral angles (`cos(30°)`, `cos(0.5°)`), classifies boundary/hard/smooth edges (`FLAG_BOUNDARY=1`, `FLAG_HARD=2`, `FLAG_FLAT=4`), outputs packed edge records and local AABB.
  - `int32_t croquis_cull_and_pack_tlas(...)` — transforms local AABBs by `model_matrix[16]`, tests 6 frustum planes, writes visible count & compacted `TlasInstanceGpu` records.
  - `uint64_t croquis_hash_u64(uint64_t key, uint64_t seed)` — SplitMix64/PCG-compatible deterministic hash for asset/stroke seeds.

---

## 4. Phased Roadmap

### Phase 0: Blender 5.3 RHI Empirical Probe (`tests/nextgen_api_probe.py`)
Validate real Blender 5.3 Vulkan & OpenGL capabilities via `tools/check.py`:
1. `compute_to_instanced_vertex`: Compute SSBO write -> `GPUBatch.draw_instanced` (`gpu_InstanceIndex` vs `gl_InstanceID`).
2. `multiply_blend_coverage`: `gpu.state.blend_set("MULTIPLY")` on `R32F` and `RGBA16F`.
3. `reversed_z_mrt_gbuffer`: MRT `[R32F, R32UI, RGBA32UI]` + `DEPTH_COMPONENT32F`, `GREATER` / `GREATER_EQUAL`, float/uint clear behavior.
4. `compute_image2d_and_shared_mem`: `imageLoad`/`imageStore` + workgroup `shared` memory + `barrier()`.
5. `hiz_pyramid_compute`: Hierarchical depth mip pyramid generation via compute.
6. `croquis_native` DLL load inside Blender's Python 3.13.

### Phase 1: RHI, Render Graph, BLAS/TLAS & Native Core (Current)
- Implement `croquis_blender/renderer/{rhi,render_graph,scene}/` and `croquis_blender/native/`.
- Compile `build/native/croquis_native.dll` with MSVC 2022 + CMake + Ninja.
- Implement `tests/test_nextgen_core.py` (RenderGraph DAG/culling/aliasing, ResourcePool, ShaderKey, BlasPool/TlasScene, C++20 vs NumPy bit/value parity, 20k-triangle benchmark).
- Integrate into `tools/check.py` and pass CPython pytest + Blender Vulkan & OpenGL probes.

### Phase 2: G-Buffer MRT Reversed-Z, Hi-Z, GPU Shadows & Regional Shading
- GPU G-Buffer pass (linear/reversed-Z depth, face/object/material/edge IDs, octahedral normals).
- Compute Hi-Z pyramid (min/max depth across mip chain).
- G-Buffer / shadow-map ground shadow pass & screen-space hatching/marker/watercolour GPU region shading with `MULTIPLY` blend & PCG32 grain.

### Phase 3: GPU Contour Extraction, Tile Compaction & Wavefront Brush Rasterization
- Compute edge classification (silhouette via sign flip of `dot(view, n0)` vs `dot(view, n1)`, crease, boundary, material seam) + Hi-Z occlusion & analytic thickness fade.
- 16×16 (or 8×8) Tile Classification & Prefix-Sum Compaction + Indirect Dispatch.
- Wavefront GPU spline/brush-stamp rasterization for `ink`, `contrast`, `hatched`, `grey_marker`, `colour_marker`, `watercolour`.

### Phase 4: Composite, Paper Grain, Color Management & Viewport Integration
- Paper grain, pigment edge darkening / backrun bleed, highlight preservation, color-managed `present` pass.
- `CroquisRenderEngine` integration (feature flag / clean switch) + live `VIEW_3D` zero-stall camera motion.

### Phase 5: High-Res F12, Vector/PDF Export (Native), Packaging & Perf Sign-off
- Native C++20 SVG/PDF stream serializer + high-res tiled F12 render path.
- Package `croquis_native.dll` in `croquis_blender/native/bin/` via `tools/build.py`.
- Full preset parity check, `<= 16.7 ms` 1080p RTX 3060 verification, and cleanup of deprecated paths.

---

## 5. Phase 0 Empirical Probe Results (RTX 3060, Blender 5.3.0)

Verified via `tests/nextgen_api_probe.py` on both Vulkan (`build/checks/nextgen-probe-vulkan-v3`) and OpenGL (`build/checks/nextgen-probe-opengl-v1`):

| Probe | Vulkan Result | OpenGL Result | Architectural Contract / Action |
|---|---|---|---|
| `compute_to_instanced_vertex` | Passed (`gpu_InstanceIndex`, `gl_InstanceIndex`, `gl_InstanceID`; bottom-up) | Passed (`gpu_InstanceIndex`, `gl_InstanceID`; `gl_InstanceIndex` rejected) | Standardize vertex SSBO indexing on **`gpu_InstanceIndex`**. |
| `multiply_blend_coverage` | Passed (`R32F`: `0.2`, `RGBA16F`: `0.2`) | Passed (`R32F`: `0.2`, `RGBA16F`: `0.2`) | Hardware `MULTIPLY` blend works cleanly on both float formats. |
| `reversed_z_mrt_gbuffer` | Passed (`R32F`, `R32UI`, `RGBA32UI` + `DEPTH_COMPONENT32F`, `GREATER` / `GREATER_EQUAL`; `rgba32ui_cpu_read_quirk=true`) | Passed (`R32F`, `R32UI`, `RGBA32UI` + `DEPTH_COMPONENT32F`, `GREATER` / `GREATER_EQUAL`; `rgba32ui_cpu_read_quirk=true`) | Use fullscreen clear shader for integer MRT (`GPUFrameBuffer.clear` leaves `RGBA32UI` uncleared); Blender RHI maps `gl_Position.z` `[-1, 1]` -> `[0, 1]` on both Vulkan & OpenGL (`clip_z_zero_to_one=False`); never read `RGBA32UI` back to CPU via `tex.read()` (use GPU `texelFetch` in compute). |
| `compute_image2d_and_shared_mem` | Passed (`imageLoad`/`imageStore` + SSBO `atomicAdd` + `shared` via `typedef_source_shared`) | Passed (`imageLoad`/`imageStore` + SSBO `atomicAdd` + `shared` via `typedef_source_shared`) | Declare compute `shared` workgroup arrays inside `GPUShaderCreateInfo.typedef_source(...)`; `compute_source` strips/fails top-level `shared`. |
| `hiz_pyramid_compute` | Passed (6 per-mip `RG32F` levels -> `[0.05, 0.95]`) | Passed (6 per-mip `RG32F` levels -> `[0.05, 0.95]`) | Compute Hi-Z min/max pyramid validated across 6 mip levels. |
| `croquis_native` | Passed (Blender Python `3.13.13`, `abi_version == 1`) | Passed (Blender Python `3.13.13`, `abi_version == 1`) | `build/native/croquis_native.dll` loads cleanly via `ctypes` in Blender 5.3 runtime. |
