# Pesquisa: API GPU disponível para Croquis no Blender 5.3

Data: 14 de novembro de 2026. Esta nota apoia o planejamento; nenhum renderizador foi implementado ou benchmark executado nesta pesquisa.

## Ambiente observado

O agente principal consultou a sessão aberta somente para leitura e informou: Blender 5.3.0, build `02f0899d78e3` de 2026-11-10, Python 3.13.13, NumPy 2.3.4, backend Vulkan, NVIDIA GeForce RTX 3060 e driver 621.24. A sessão expõe `gpu.compute.dispatch`, `gpu.init()` e `gpu.types.GPUStorageBuf`. Esses dados identificam a primeira máquina de referência, sem provar velocidade ou correção dos shaders.

As docstrings locais confirmam `storage_buf(slot, type_name, name, *, qualifiers={'READ', 'WRITE'})`, os métodos `GPUStorageBuf.clear_to_zero/read/update` e o bloqueio de `read()` até finalizar operações GPU. A inspeção não encontrou `GPUBatch.draw_indirect` nem funções com nomes de barrier/sync/fence/finish em `gpu` e `gpu.state`; `gpu.compute` expõe apenas `dispatch`. `draw_instanced` está disponível, com referência a `gpu_InstanceIndex` no build atual. Também estão presentes `gpu.shader.create_from_info`, `GPUShader.storage_block(name, ssbo)` e `GPUFrameBuffer(*, depth_slot=None, color_slots=None)`, cuja docstring aceita múltiplos color slots; as consultas de capacidade de compute e image load/store retornaram verdadeiro. Essas observações são do ambiente instalado, fornecidas pelo agente principal; não houve despacho GPU durante a consulta.

## Recursos confirmados e consequências

| Recurso | Evidência | Consequência para o plano |
| --- | --- | --- |
| `RenderEngine`, viewport e render final | A API 5.3 define `view_update`, `view_draw`, `render` e `bl_use_gpu_context`. | Fazer um adaptador fino para o motor e manter o pipeline de desenho independente dos callbacks. Importar/inicializar recursos GPU no contexto apropriado. |
| Escrita de profundidade na viewport | `bl_write_viewport_depth` é novidade documentada em 5.3. | Reutilizar o depth do próprio motor quando validado, evitando um passe interno adicional do Blender para overlays. |
| Storage buffers em Python | As notas 5.3 anunciam `GPUStorageBuf`. | Arrays de triângulos, metadados e resultados de compute podem permanecer na GPU. Checar layout/alinhamento e assinatura no build fixado antes de escrever shaders. |
| Inicialização GPU em background | `gpu.init()` foi acrescentado em 5.2 para `--background`. | Testes de passes podem inicializar o backend em processos isolados; não tratar `--background` como impossibilidade automática de GPU. |
| Vulkan no Windows | As notas 5.3 indicam Vulkan como padrão no Windows não ARM e Linux. | Vulkan deve ser a primeira configuração de validação aqui, com OpenGL como segunda configuração de comparação. |

Fontes: [RenderEngine 5.3](https://docs.blender.org/api/5.3/bpy.types.RenderEngine.html), [mudanças Python 5.3](https://developer.blender.org/docs/release_notes/5.3/python_api/), [mudanças Python 5.2](https://developer.blender.org/docs/release_notes/5.2/python_api/), [EEVEE e viewport 5.3](https://developer.blender.org/docs/release_notes/5.3/eevee/).

O construtor de `RenderEngine` no exemplo 5.3 chama `super().__init__(*args, **kwargs)`. O adaptador deve acompanhar esse contrato. A documentação também distingue atualização dos dados da cena de desenho rápido na viewport. Ler dados Blender no callback adequado e submeter trabalho GPU com contexto ativo; não acessar `bpy` ou recursos GPU a partir de workers Python arbitrários. [RenderEngine 5.3](https://docs.blender.org/api/5.3/bpy.types.RenderEngine.html).

## Shaders, buffers e sincronização

Usar `GPUShaderCreateInfo` e `gpu.shader.create_from_info()`: a criação pelo construtor antigo de `GPUShader` foi removida em 5.0, assim como BGL. As mesmas notas alertam para conversão de cor ao exibir texturas originadas de imagens. Portanto, testar explicitamente transformação sRGB/linear e não reaplicar o display transform duas vezes. [Mudanças Python 5.0](https://developer.blender.org/docs/release_notes/5.0/python_api/).

Compute shader é uma opção real: `compute_source` já aparece na API anterior, e `dispatch` foi confirmado na sessão 5.3. O uso deve passar por um smoke test no build fixado, incluindo write → dispatch seguinte → leitura e compute → leitura no vertex shader. [GPUShaderCreateInfo 5.2](https://docs.blender.org/api/5.2/gpu.types.html).

O commit que introduziu SSBO informa que `dispatch` recebe a barreira `GPU_BARRIER_SHADER_STORAGE`, mas que isso não resolve escrita em storage buffers por vertex/fragment shaders; uma função independente seria trabalho posterior. Ele também documenta `GPUStorageBuf.read()` como operação que espera a conclusão GPU. A arquitetura inicial deve escrever SSBO em compute, consumir como leitura nos demais estágios e evitar readbacks integrais por quadro. Confirmar a API de barreiras no build instalado antes de depender de caminhos adicionais. Evidência: commit `fae3d71db8`, apontado nas [notas oficiais 5.3](https://developer.blender.org/docs/release_notes/5.3/python_api/); o [espelho desse commit em Blender Projects](https://projects.blender.org/leroimax/blender/commit/fae3d71db804a569b5ee9bfab7650bd51f57172b) foi a cópia de código acessível durante a pesquisa.

As APIs de framebuffer documentam múltiplos `color_slots`, depth attachment, `read_color` e `read_depth`; isso suporta o desenho de um G-buffer e extração de resultados de teste. Usar documentação do build local como autoridade para formatos e assinaturas. A página indexada encontrada para esses detalhes é [GPU Types 5.4](https://docs.blender.org/api/5.4/gpu.types.html), portanto ela **não é evidência suficiente da assinatura exata em 5.3**. As notas 5.1 já confirmam existência de `read_color`/`read_depth` e exceção para leituras fora dos limites. [Mudanças Python 5.1](https://developer.blender.org/docs/release_notes/5.1/python_api/).

## Limites que o plano deve tornar explícitos

- A inspeção do build não encontrou indirect draw ou fences na interface Python consultada. Não depender de contagem de desenho produzida pela GPU ou readbacks assíncronos. Usar buffers com capacidade explícita e contadores/overflow verificados; desenhar capacidade limitada com descarte de slots inativos, ou uma contagem conhecida pela CPU, conforme o passe.
- A consulta `ray_query_support_get()` documentada em 5.3 informa suporte do hardware/backend; isso não demonstra uma interface Python pública para construir aceleração e executar os passes internos de EEVEE. O plano deve se apoiar em rasterização e compute acessíveis à extensão. [EEVEE e viewport 5.3](https://developer.blender.org/docs/release_notes/5.3/eevee/).
- Metal requer uma máquina Apple para validação real. Não declarar portabilidade Metal por shaders compilarem em Vulkan. A camada `gpu` é o caminho de portabilidade; qualquer recurso específico deve passar pelo mesmo contrato de passes.
- Contexto GPU disponível em background e execução real correta são critérios distintos. O primeiro teste automatizado precisa alocar, compilar, executar e verificar resultado na GPU física; importação de `gpu` ou `hasattr` não substitui isso.

## Planejamento dos testes de viabilidade

1. Em processo Blender 5.3 isolado, salvar manifesto de ambiente: versão, hash do build, Python, GPU, driver, backend, capacidades/limites e assinaturas usadas. Inicializar via `gpu.init()` quando executado em background.
2. Compilar shader raster e compute mínimos; alocar depth e attachments inteiros/float; conferir valores e origem dos pixels. Detectar claramente falha de inicialização e formato não suportado.
3. Verificar ida e volta de SSBO, layout `std430`, tamanhos, dispatch encadeado e consumo em vertex shader. Repetir para detectar ausência de sincronização. Não usar temporização de submissão CPU como tempo de execução GPU.
4. Verificar `RenderEngine.render()` publicando Combined pelo F12 e em background, respeitando canal alpha e conversão de cor. Usar outro processo com janela para testes reais de viewport, overlays, resize e liberação de contexto.
5. Executar os testes GPU obrigatórios em runner Windows com GPU real/Vulkan; repetir a suíte visual em OpenGL. Guardar saída esperada, obtida, mapa de diferenças, métricas por passe e logs. Em runner sem GPU, marcar a suíte como não executada; não dar resultado verde em seu lugar.

Esses testes são propostas de engenharia derivadas dos recursos acima. Nenhum foi executado nesta pesquisa e nenhum tempo de quadro foi medido.
