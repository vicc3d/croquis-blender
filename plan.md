# Croquis Next-Gen Renderer Plan

Plano arquitetural completo salvo em:
[docs/plans/croquis-nextgen-architecture-2026-11-29.md](docs/plans/croquis-nextgen-architecture-2026-11-29.md)

## Objetivo
Recriar a arquitetura do renderizador Croquis do zero em módulos paralelos (`croquis_blender/renderer/` e `croquis_blender/native/`) seguindo princípios de EEVEE e Cycles (Blender 5.3 GPU RHI em Vulkan/OpenGL, Render Graph, Resource Pool, BLAS/TLAS, Hi-Z, Tile Compaction e Wavefront Graphics+Compute + acelerador nativo opcional em C++20 via `ctypes` com fallback Python/NumPy em paridade), preservando integralmente os 6 presets (`ink`, `grey_marker`, `colour_marker`, `watercolour`, `hatched`, `contrast`), qualidade total durante movimento de câmera e exportação PNG/SVG/PDF, atingindo `<= 16.7 ms` (60+ FPS em 1080p na RTX 3060) na cena salva e `<= 33.3 ms` em cenas pesadas.

## Fases

- **Fase 0 — Probe Empírico da API Blender 5.3 (`tests/nextgen_api_probe.py`)** *(em execução)*
  Validar em Vulkan e OpenGL reais: Compute->SSBO->`draw_instanced` (`gpu_InstanceIndex`/`gl_InstanceID`), `MULTIPLY` blend em `R32F` e `RGBA16F`, MRT Reversed-Z (`[R32F, R32UI, RGBA32UI]` + `DEPTH_COMPONENT32F`), `imageLoad`/`imageStore` + `shared` memory, geração de Hi-Z via Compute e carregamento da `croquis_native.dll` no Python 3.13 do Blender.

- **Fase 1 — Infraestrutura Base: RHI, RenderGraph, BLAS/TLAS e Núcleo C++20** *(em execução)*
  Implementar `croquis_blender/renderer/{rhi,render_graph,scene}/` e `croquis_blender/native/` (`croquis_native.h`, `croquis_native.cpp`, `CMakeLists.txt`, `loader.py` com fallback NumPy), compilar `build/native/croquis_native.dll` (MSVC 2022 + CMake + Ninja) e validar em `tests/test_nextgen_core.py` + `tools/check.py`.

- **Fase 2 — G-Buffer MRT Reversed-Z, Hi-Z, Sombras GPU e Preenchimento Regional**
  G-Buffer em passo único, pirâmide Hi-Z Min/Max por Compute, sombras e passes GPU determinísticos (`PCG32`) para `grey_marker`, `colour_marker`, `watercolour` e `hatched` com `MULTIPLY`/coverage blending.

- **Fase 3 — Extração de Contornos GPU, Tile Compaction e Wavefront Rasterizer**
  Detecção de silhuetas, vincos e bordas na GPU com oclusão Hi-Z, classificação e compactação por tiles (prefix-sum + indirect dispatch) e rasterização wavefront dos traços e carimbos de pincel.

- **Fase 4 — Composição, Papel, Color Management e Integração Viewport / F12**
  Granulação de papel, bleed de pigmento, apresentação linear/sRGB color-managed, integração com `RenderEngine` e viewport 3D em tempo real sem readbacks síncronos no loop interativo.

- **Fase 5 — Exportação Vetorial/PDF Nativa, Empacotamento e Aceitação de Performance**
  Serialização SVG/PDF acelerada em C++20, empacotamento de `croquis_native.dll` na extensão (`tools/build.py`), auditoria de paridade dos 6 presets e validação de performance (`<= 16.7 ms` / `<= 33.3 ms`).
