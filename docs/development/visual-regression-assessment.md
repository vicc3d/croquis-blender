# Croquis: investigação e plano de regressão visual

Data: 16/11/2026. Escopo: investigação e planejamento; nenhuma implementação do renderizador ou dos testes foi alterada por esta investigação.

Estado examinado: working tree sobre `3d779d8162cf74ba64d1174c6a7d9336e08694d9`, com alterações locais e arquivos ainda não rastreados. Não confundir este diagnóstico com uma análise apenas desse commit. Fingerprint dos 48 arquivos de `croquis_blender`, calculado como `source_fingerprint()` de `tools/check.py`, excluindo bytecode, durante a análise: `5a60ca6e7c4421393278167e1fcc8a36aa26fa03121dddc62720ebd96a6e7a6c`. Na conferência final, o fingerprint foi `61d1fc094dd8e8caa833c807662e47f77a7ca5203d7da677d390992fccb574d0`: houve edição externa concorrente. Reli os trechos afetados em `core/drawing.py`, `core/shadow.py` e `rendering/cpu.py`, incluindo o novo provider/cache de hull de casters do chão; isso reforça os casos de invalidação de cache e não muda a recomendação. Este relatório não certifica um snapshot imutável: antes de calibrar ou capturar referências, é necessário fixar uma revisão.

Método: leitura do código e testes, consulta a fontes primárias externas e verificação dos SHA-256 das três referências PNG. Os três hashes coincidem com o manifesto. Não executei novos renders, benchmarks, testes de hardware ou a CI nesta investigação. Aprovações e tempos históricos na documentação são relatos anteriores, não medições desta avaliação. Recomendações e tolerâncias futuras estão identificadas como propostas.

## 1. Diagnóstico técnico

### Arquitetura e integração

Croquis 0.7.6 é um renderizador estilizado de croquis, com núcleo Python/NumPy e integração Blender. O manifesto declara Blender mínimo 5.3.0. Há dois caminhos de produção:

* Desenho/exportação CPU: `ops.draw()` captura a cena, chama `CpuRenderer` e gera camadas para PNG, SVG e PDF.
* Motor experimental `CROQUIS_GPU`, derivado de `bpy.types.RenderEngine`: oferece F12 e viewport Rendered. Usa rasterização/compute GPU e várias técnicas CPU compartilhadas. Material Preview é delegado ao EEVEE pelo host; isso não torna EEVEE referência visual do Croquis.

Evidências: [manifesto](../../croquis_blender/blender_manifest.toml), [registro do addon](../../croquis_blender/__init__.py), [desenho e exportação](../../croquis_blender/ops.py#L67), [RenderEngine](../../croquis_blender/engine.py#L108), [CPU](../../croquis_blender/rendering/cpu.py), [GPU](../../croquis_blender/rendering/gpu/renderer.py).

`SceneSnapshot` possui arrays imutáveis de triângulos/arestas world-space, materiais simplificados, assets locais deduplicados e instâncias com matrizes/offsets. `RenderRequest` e `RenderFrame` formam contratos pequenos; não representam um render graph genérico. A renderização real ainda recebe um `BlenderView`, que também expõe o snapshot. Não há hoje uma API pública capaz de exportar automaticamente todos os intermediários. [Contratos](../../croquis_blender/rendering/contracts.py), [captura](../../croquis_blender/scene_view.py#L179).

### Pipeline implementado

| Etapa | Implementação observada | Consequência para testes |
|---|---|---|
| Captura | Depsgraph, geometria avaliada e instâncias; tipos MESH/CURVE/SURFACE/META/FONT; classificação de arestas e materiais | Fixtures pequenas devem testar captura, modificadores e exclusões, além do render final |
| Câmera/projeção | Matrizes do Blender; perspectiva e ortográfica; aspect incluindo pixel aspect | Testar matrizes, clipping e dimensões; não presumir suporte panorâmico |
| Profundidade/identificação | CPU NumPy ou GPU raster; coeficientes de profundidade preparados com FP64 quando possível | Comparar cobertura, IDs e profundidade com critérios próprios |
| Visibilidade de linhas | Amostragem GPU e operações CPU de recorte, união, contorno e simplificação | Erros podem mudar segmentos e sementes, amplificando diferenças posteriores |
| Preparação de shading | Normais, planos, valores discretos, cores/tom, ângulos e jitter | Arrays intermediários oferecem diagnóstico mais direto que SSIM da imagem final |
| Sombras | Projeção de profundidade da luz, amostras de sombra no modelo/chão e classificação/settling | Testar mapas/máscaras e imagem final separadamente |
| Preenchimento | Marcador, contraste/nanquim e aquarela; execução GPU com dados/técnicas CPU compartilhados | Preservar testes por técnica e verificar caminho executado |
| Traços | Construção, chão, hachura e linhas gerados no núcleo CPU | Testar polígonos, ordem, sementes e rasterização |
| Composição | Papel, preenchimento, cobertura/alpha e tinta; raster de polígonos GPU compute | Comparar camadas, cobertura e RGBA final |
| Publicação | F12 publica `Combined` scene-linear com RGB premultiplicado; viewport compõe em scene-linear | Salvar/reler a saída real; não validar apenas um array anterior ao callback |

Evidências: [captura](../../croquis_blender/scene_view.py#L207), [View e shading](../../croquis_blender/core/drawing.py#L56), [render_steps](../../croquis_blender/core/drawing.py#L309), [mapa de passes efetivos](../../croquis_blender/rendering/gpu/renderer.py#L286), [projeção](../../croquis_blender/rendering/gpu/project.py), [publicação F12](../../croquis_blender/engine.py#L199).

O mapa `passes`/as métricas do GPU distinguem operações CPU de GPU. Materiais coincidentes/quase coincidentes podem acionar `cpu_reference_material_ids`. A preparação de projeção pode retornar ao CPU quando FP64 GPU não compila, mantendo a rasterização GPU. O caminho de malha local depende de elegibilidade e orçamento; curvas e instâncias mais complexas podem usar world-space. Visibilidade também possui fallback de formação de runs. Portanto `cpu_image_fallback=false` não significa ausência de trabalho/fallbacks CPU. A infraestrutura deve registrar e, nos testes dedicados, exigir o caminho esperado. [Renderer](../../croquis_blender/rendering/gpu/renderer.py), [depth](../../croquis_blender/rendering/gpu/depth.py#L75), [visibility](../../croquis_blender/rendering/gpu/visibility.py).

### Tecnologias e limites gráficos

Há shaders escritos em GLSL através de `GPUShaderCreateInfo`, `GPUTexture`, framebuffer, buffers e `gpu.compute.dispatch`; o addon usa a abstração `gpu` do Blender, sem evidência de backend próprio CUDA/OptiX/Vulkan nativo. Runner e workflow selecionam Vulkan/OpenGL; não existe seleção Metal no CLI atual, nem validação Metal comprovada nesta avaliação. Projeção utiliza FP64 em parte da preparação, mas raster/saída GPU permanecem float32, com attachments como RG32F e RGBA32F. IDs codificados em float têm limite explícito em `2**24` no projetor. [Projetor](../../croquis_blender/rendering/gpu/project.py), [depth](../../croquis_blender/rendering/gpu/depth.py), [runner](../../tools/check.py#L406).

Funcionalidades efetivas:

* Geometria avaliada, arestas duras, sharp/bordas, silhuetas, transformações e simplificação de detalhes.
* Seis presets: ink, grey_marker, colour_marker, watercolour, hatched e contrast, com controles combináveis.
* Material resumido a cor/tom/paleta: leitura de Base Color ou média da imagem diretamente conectada; fallback para diffuse_color. Não há execução geral do grafo BSDF. Não foi encontrada implementação de resposta física a roughness, metalness, refração, emissão, normal/bump ou UV texturing espacial.
* Luz direcional clássica dependente da câmera ou direção do primeiro Sun visível, com fallback clássico. Classificação em faixas de iluminação. Não se observou integração geral de várias luzes, energia/cor do Sun ou iluminação de World/HDRI.
* Sombras no modelo, piso e chão virtual; papel procedural/custom, texturas artísticas de marcador/aquarela/nanquim.
* Film Transparent e opacidade do modelo na composição. Alpha de imagem em poucos polígonos coplanares pode excluir faces; cartões voltados à câmera por constraints também são excluídos. Isso não implementa transparência física ou recorte por texel.
* Antialiasing próprio da cobertura de polígonos: quatro cortes por linha, cobertura horizontal fracionária e redimensionamento bilinear. Não se deve descrever o motor como TAA/path tracing/MSAA sem implementação correspondente.
* Camadas internas e SVG em camadas. O motor publica somente `Combined`; profundidade/IDs internos não são passes Z/Normal/Albedo/Cryptomatte expostos ao Blender.

Evidências: [presets](../../croquis_blender/core/presets.py#L55), [materiais](../../croquis_blender/scene_materials.py#L104), [luz e valores](../../croquis_blender/core/marker.py#L76), [Sun](../../croquis_blender/scene_view.py#L313), [exclusões](../../croquis_blender/scene_view.py#L135), [cobertura](../../croquis_blender/core/raster.py#L5), [Combined](../../croquis_blender/engine.py#L210).

Composição interna de camadas está implementada. Integração geral com nós do compositor, múltiplos view layers e passes personalizados não está demonstrada pelo código/testes examinados. Deve ser uma investigação de integração posterior, não requisito já suportado. Câmeras panorâmicas, DOF, motion blur e efeitos físicos não entram na matriz de suporte atual. `camera_from_object()` trata tipos diferentes de ORTHO como perspectiva: isso não comprova suporte correto a PANO. Pixel aspect merece fixture específica, pois a altura derivada de `drawing_size()` e o guard de dimensões F12 podem revelar incompatibilidade.

### Infraestrutura existente e headless

O projeto já tem:

* `tools/check.py`: suites core, blender, visual, gpu, viewport, package, performance e project; processos factory-startup, perfis privados, timeout, lock GPU, relatórios JSON/JUnit/HTML, fingerprints de fonte/validação e verificação de alterações no `.blend` de entrada.
* Três PNGs CPU congelados em `tests/baselines/e4169f5`, manifesto de origem/ambiente/SHA-256. `compare_baselines.py` exige zero pixels RGBA diferentes. MAE/SSIM são diagnósticos, não critérios de aprovação.
* Testes GPU de depth/IDs, visibilidade/runs, sombras, fill/face maps, aquarela, raster, cache e apresentação/cor; testes de publicação viewport e instalação real do pacote.
* `engine_f12_smoke.py`: seis presets × opaco/transparente, EXR32 gravado e relido; referência CPU calculada na mesma execução. Gates atuais: MAE RGB ≤2/255, SSIM ≥0,99, distância de borda p95 ≤1 px; ROIs de objeto/sombra/detalhe e alpha fora de faixa de borda.
* Workflow CPU em Windows hospedado e GPU física self-hosted, Vulkan/OpenGL; GPU restrita a main/master e execução manual. Dependências de desenvolvimento já separadas e fixadas.

Evidências: [runner](../../tools/check.py), [comparador](../../tests/compare_baselines.py), [manifesto golden](../../tests/baselines/e4169f5/manifest.json), [F12](../../tests/engine_f12_smoke.py), [workflow](../../.github/workflows/croquis-checks.yml), [requirements](../../requirements/dev.txt).

Lacunas concretas:

1. A referência CPU calculada com o código atual pode mudar junto com a GPU. Isso detecta divergência CPU/GPU, mas não garante preservação temporal do renderizador completo. Faltam goldens congeladas do F12 GPU.
2. `changed_pixels > 2/255` e RGB máximo no teste F12 são apenas registrados; médias/SSIM/p95 podem aprovar detalhes pequenos ausentes. Uma exceção de alpha na faixa de borda também precisa de gate próprio, não de exclusão irrestrita.
3. O heatmap do comparador CPU salva delta RGBA: quando só RGB muda e o delta alpha é zero, a diferença pode ficar invisível em um visualizador que respeite alpha. A proposta é gerar diagnóstico RGB opaco e alpha separado.
4. Os hashes de PNG constam no manifesto, mas o comparador não valida esse manifesto nem seu hash antes da leitura; isso deve entrar no preflight futuro.
5. Existem novos arquivos `test_visibility_depth_buffer.py`, `test_raster_composite.py` e `test_ground_shadow_batch.py`; a lista explícita de `run_python_core()` contém apenas `test_core_contracts.py` e `test_plane_keys.py`. Presença de arquivo não implica execução pela suite core atual.
6. `docs/development/gpu-renderer.md` ainda descreve transformação OCIO por LUT própria. O `present.py` atual só amostra/compõe scene-linear e delega a transformação ao Blender. O smoke de cor atual simula a etapa final do host com OCIO após a composição; não é captura ponta a ponta do display real. Tratar o código como evidência de implementação e atualizar essa documentação numa etapa futura.

Headless: CPU a partir da câmera já é executável com `--background`. GPU/F12 também tem caminho background explícito com `gpu.init()` e testes correspondentes. Isso exige contexto GPU/driver funcional; não prova operação em servidor Linux sem display, EGL/surfaceless, container ou serviço Windows sem desktop. A documentação local requer sessão desktop para o runner GPU. Viewport e origem `source='view'` dependem de contexto de janela; devem ser suites separadas. Não usar a cena de trabalho aberta para testes. [Contexto](../../croquis_blender/rendering/gpu/context.py), [lançamento](../../tools/check.py#L235), [escolha de vista](../../croquis_blender/ops.py#L41).

## 2. Comparação das técnicas de image diff

### SynHax

Inspeção de `diff.ts`, revisão `ff2726d60aaedd4ff8acfb3c32c46b039fd4f88a`: defaults efetivos euclidean, tolerância 30 e remoção de fundo por canto superior ligada. Há modos exact, euclidean e weighted. O euclidean calcula distância RGB e penaliza somente o excesso de tolerância; ignora diferenças entre alphas positivos. Weighted usa `0,299|ΔR|+0,587|ΔG|+0,114|ΔB|+0,3|ΔA|`, dividido por `255×1,3`; score ignora valores abaixo de 0,005, heatmap abaixo de 0,01. As escalas divergem. O score global dilui defeitos locais; fundo automático pode apagar papel e áreas claras. Helpers reamostram imagens; dimensões diferentes recebem extensão transparente na comparação. Comentários não correspondem integralmente à execução. Inspiração útil: mapa de erro e tolerância explícita. Não portar DOM/canvas, masking automático, score ou defaults. Alpha, HDR e limites locais exigem outro contrato. Licença de reutilização não foi confirmada; preferir implementação independente de operações matemáticas. [Código primário](https://github.com/syntaxfm/synhax/blob/ff2726d60aaedd4ff8acfb3c32c46b039fd4f88a/src/utils/diff.ts).

### Alternativas

| Técnica/ferramenta | O que oferece | Limites | Adequação ao Croquis |
|---|---|---|---|
| Igualdade de pixels | Detecta qualquer alteração do array | Sensível a diferenças de plataforma; igualdade de arquivo inclui metadados/encoding irrelevantes | Manter no CPU canônico e em contratos discretos determinísticos |
| Distância euclidiana RGB | Escalar simples por pixel; vetorizável | Não é uniforme perceptualmente; mistura canais e não resolve alpha/HDR | Pode ser diagnóstico, sem vantagem clara sobre máximo por canal como gate |
| Diferença ponderada RGB | Aproxima importância dos canais | Pesos de luminância aplicados a diferenças não formam modelo perceptual completo; podem enfraquecer falhas azuis | Diagnóstico opcional, não gate principal |
| NumPy | Infraestrutura para arrays, máscaras, limites, estatísticas e heatmaps | Não é uma métrica; contratos de cor/alpha/I/O precisam ser definidos | Melhor base inicial: já é dependência do projeto |
| MAE | Média de `abs(A-B)` | Dilui erros raros e detalhes pequenos | Resumo e gate complementar por imagem/ROI |
| RMSE | Raiz da média dos erros ao quadrado | Valor global ainda dilui região pequena | Diagnóstico útil, mais sensível a erros grandes |
| PSNR | `20 log10(L/RMSE)` para pico L definido | Redundante com RMSE; depende da escala; L não é universal em HDR; infinito quando imagens iguais | Registrar se útil; não acrescenta critério essencial |
| SSIM | Estrutura local, contraste e luminância | Média pode esconder falha local; depende de janela, canais, constantes e data_range | Complementar; fixar parâmetros e separar alpha |
| OpenImageIO/idiff | I/O float/EXR, erros absolutos/relativos, fração de pixels, hardfail e imagem diff | Distribuição binária e versões extras; cor/alpha devem ser normalizados; ferramenta não substitui política por ROI | Excelente opção futura para corpus EXR grande; não obrigatório na PoC |
| FLIP | Métrica perceptual orientada a imagens renderizadas, variantes LDR/HDR e mapas de erro | Parâmetros de observação/exposição, dependência/custo adicionais; não verifica IDs, alpha ou contrato numérico | Avaliar offline se pixel diff/SSIM forem insuficientes; não gate inicial |

Fontes primárias: [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html), [scikit-image: MSE, PSNR e SSIM](https://scikit-image.org/docs/stable/api/skimage.metrics.html), [artigo original SSIM](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf), [OpenImageIO/idiff](https://openimageio.readthedocs.io/en/latest/idiff.html), [NVIDIA FLIP](https://github.com/NVlabs/flip), [publicação FLIP](https://research.nvidia.com/publication/flip).

`idiff` falha imediatamente em dimensões/número de canais distintos; disponibiliza limites absolutos/relativos, percentual permitido e hardfail, além de diff amplificado. É software compilado adequado a imagens float; não foi medido contra NumPy neste projeto. Seu modo `-p` é Hector Yee, não FLIP nem SSIM. Para multilayer/subimages, é necessário selecionar/comparar explicitamente o conjunto desejado; `-a` compara todas as subimages. Metadados de cor não substituem conversão explícita para o mesmo domínio. [Documentação idiff](https://openimageio.readthedocs.io/en/latest/idiff.html).

Os kernels NumPy de diferenças, MAE/RMSE e contagens são O(HWC), com várias passagens/temporários conforme implementação. SSIM envolve vizinhanças; FLIP envolve filtros/modelagem perceptual e, em HDR, avaliação de exposições. Essas são diferenças algorítmicas, não benchmarks medidos aqui. Começar em CPU vetorizado e processar casos sequencialmente; só otimizar memória por tiles quando o corpus exigir.

### Referência oficial Blender

O handbook usa cenas `.blend`, referência PNG no frame 1, relatório HTML com referência/resultado/diferença e atualização explícita por `BLENDER_TEST_UPDATE=1`. Para EEVEE define uma plataforma canônica NVIDIA/OpenGL e critérios por plataforma; orienta priorizar ajuste de percentual de pixels e tratar testes não determinísticos separadamente. Também permite batching para amortizar startup. [Handbook oficial](https://developer.blender.org/docs/handbook/testing/render/).

O código oficial `tests/python/modules/render_report.py` usa `oiiotool` com `--fail`, `--failpercent` e `--diff`, gera diagnósticos RGB/alpha e relatórios; não é simplesmente uma chamada a `idiff`. Aproveitar essas práticas, sem importar os limiares ou o framework CMake inteiro. Para Croquis, a plataforma canônica deve ser a efetivamente disponível/validada, não necessariamente a plataforma histórica do EEVEE. [Código oficial](https://github.com/blender/blender/blob/b9d456b7d38c146fd28e347dc43507d8b471106c/tests/python/modules/render_report.py).

Cycles/EEVEE demonstram infraestrutura de teste; suas imagens não são oráculos de aparência para Croquis. Mesmo a CPU Croquis é um oráculo de compatibilidade, não prova absoluta de correção geométrica. Complementar goldens revisadas com invariantes e fixtures analíticas.

Outro contraste útil é o Mitsuba 3: seus testes de render usam referências EXR e variância para testar resultados de integração Monte Carlo com teste Z/correção de múltiplas hipóteses, além de sementes e geração de referência separada. É uma solução para uma fonte de variação diferente da observada no Croquis. Não há justificativa para acrescentar esse modelo estatístico à primeira implementação do Croquis. [Teste oficial Mitsuba](https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/render/tests/test_renders.py).

## 3. Recomendação do algoritmo

Recomendo evoluir o comparador Python existente com NumPy/Pillow para PNG, arrays float para EXR e SSIM já disponível em desenvolvimento. Três níveis:

1. **Contratos rígidos:** existência, hash/proveniência, dimensões, canais, frame, interpretação de cor/alpha e valores finitos no resultado RGBA. Qualquer violação falha antes das métricas. Não reescalar, registrar imagens por alinhamento, suavizar ou normalizar exposição automaticamente.
2. **Comparação numérica:** igualdade exata onde comprovadamente estável; nos demais casos, limite por canal, contagem/fração de pixels excedentes, máximo absoluto e limites por ROI. Aprovar somente se todos os limites obrigatórios passarem. RGB e alpha têm políticas separadas.
3. **Diagnóstico/percepção:** MAE/RMSE, percentis, SSIM fixado, mapa de erro, máscara binária, bbox e crops dos piores locais. FLIP opcional em avaliação offline; nenhuma métrica perceptual pode aprovar um contrato numérico reprovado.

Para RGB no mesmo domínio, definir por canal:

`D[p,c] = abs(A[p,c] - B[p,c])`

`T[p,c] = atol[c] + rtol[c] * max(abs(A[p,c]), abs(B[p,c]))`

`bad[p] = any(D[p,c] > T[p,c])`

MAE é `mean(D)` e RMSE é `sqrt(mean((A-B)**2))`; converter para tipo assinado/float antes da subtração para evitar underflow de uint8. Acumular estatísticas em float64. PSNR usa pico L declarado e a RMSE, sem informação espacial adicional. Validar shape antes de qualquer operação para impedir broadcasting acidental.

O termo relativo simétrico é proposta de política, não alegação de equivalência ao `idiff` ou `np.allclose`. Para PNG nominal [0,1], começar com rtol=0. Para float, calibrar atol+rtol; perto de zero prevalece atol. Gate inclui `bad_count`, `bad_fraction`, `max_abs` e os mesmos critérios nas ROIs críticas. Usar limite inteiro de pixels em fixtures pequenas para evitar que uma porcentagem permita um detalhe inteiro desaparecer. Não somar tolerância duas vezes ao MAE.

ROIs vêm da fixture, geometria ou referência aprovada; nunca do diff candidato. Avaliar sujeito, sombras e detalhes finos, além da imagem completa. Manter limites locais também em tiles fixos se ROIs ainda deixarem regiões amplas. Componentes conexos podem ser acrescentados quando a calibração mostrar necessidade; não são requisito da PoC. Uma faixa de borda pode ter tolerância específica, mas continua com orçamento e máximo próprios. Não aceitar deslocamento de 1 px indiscriminadamente: no Croquis ele pode remover uma linha inteira.

Para regressão temporal GPU, os thresholds CPU/GPU atuais (2/255, SSIM 0,99, p95 1 px) não são defaults universais. Quantificam uma relação diferente. Se repetições no ambiente canônico forem idênticas, usar igualdade exata também para a golden GPU desse ambiente. Só introduzir tolerância onde a medição a justificar.

## 4. Arquitetura proposta

Estender `tools/check.py`, reaproveitando isolamento, locks, manifestos, subprocessos e publicação de artefatos:

`catálogo de casos → preflight → Blender isolado → saída publicada + metadados → comparador externo → JSON/JUnit/HTML`

Estrutura futura sugerida, não criada nesta etapa:

```text
tests/visual/cases.json                 # fixture, settings completos, frame, paths, ROIs, perfil
tests/visual/fixtures/                  # geradores Python; .blend pequeno quando necessário
tests/baselines/<conjunto-aprovado>/    # PNG CPU, EXR32 GPU e manifesto
tests/visual/render_case.py             # execução Blender e extração de pixels
tests/visual/compare.py                 # comparação NumPy compartilhada
tests/visual/update_baselines.py        # comando explícito, separado do teste
build/checks/<run>/                     # resultados, logs, imagens e relatório
```

Evitar um novo framework genérico. Preservar as três referências antigas e o comparador estrito durante a migração. Consolidar as duas implementações de SSIM atuais apenas com teste de equivalência e parâmetros documentados; a implementação manual do F12 e `skimage` não são automaticamente intercambiáveis.

Runner Blender registra o motor/backend solicitado e efetivo, GPU/vendor/driver, build hash do Blender, Python/NumPy, código/fixtures/assets, configurações completas e mapa de passes/fallbacks. Executa F12 real com `write_still=True`, verifica arquivo e relê-o. Para evitar nova dependência EXR no início, o próprio Blender extrai float32 via `pixels.foreach_get` para `.npy` mais metadados de teste; o comparador NumPy externo lê o sidecar. O EXR original é preservado. Esse caminho já tem precedente no smoke F12; `.npy` é artefato interno, não API do addon. Não derivar a referência usando o mesmo helper de conversão sendo validado. Adicionar fixture sintética conhecida para testar I/O, inversão vertical e associação de alpha; avaliar leitor independente OIIO posteriormente.

Relatório por caso: baseline/resultado lado a lado, diff RGB opaco com escala fixa e legenda, diff alpha separado, máscara dos limites excedidos, ROI/crop crítico, estatísticas e limiares, origem das referências e ambiente. Preservar valores float sem clipping nos dados; PNG de preview é apenas apresentação. Campo de status distingue regressão visual, contrato inválido, falha de execução e ambiente incompatível. Ausência de golden, GPU ou artefato obrigatório não pode virar aprovação silenciosa. Continuar outros casos após falha sempre que for seguro para maximizar diagnóstico.

Separar dependências: addon continua com seus recursos atuais do Blender/NumPy; pytest, Pillow, scikit-image, eventualmente OpenImageIO/FLIP, pertencem ao ambiente de teste. Não distribuir essas bibliotecas dentro do ZIP do renderizador por causa da regressão visual. ABI Python do Blender precisa corresponder às dependências carregadas no subprocesso. [Separação já declarada](../../requirements/dev.txt).

## 5. Matriz de cenários

“Existente” indica teste encontrado, não execução nova ou cobertura total. Todos os novos goldens devem ser renders Croquis revisados.

| Família suportada | Fixture/casos propostos | Sinais/critério | Base existente / prioridade |
|---|---|---|---|
| Geometria e oclusão | Cubo sobre piso, cilindro smooth, objeto atrás, arestas sharp/bordas | Combined + silhueta/IDs/cobertura; ROI do objeto oculto | check_draw, gpu_smoke; rápida |
| Precisão e empates | Faces coincidentes/quase, coordenadas distantes e escalas pequenas | IDs discretos e depth no interior; caminho material-ID explícito | gpu_material_ties_smoke; completa |
| Captura/instâncias | Malha linked, transformações negativas/não uniformes, modificador; curva com caminho world-space | Render incremental = reconstrução, assets/offsets e imagem aprovada | cache_regression, gpu_cache_smoke, performance_edit_matrix; completa |
| Materiais | Slots múltiplos, Base Color, diffuse fallback, cores perto da fronteira da paleta | Cor/tone/paleta e Combined; ROI por material | check_draw e caches; rápida/completa |
| Imagens de material | Imagens com médias conhecidas, packed/file, byte/float, reload preservando nome/mtime/tamanho | Média/cor esperada; render antes/depois de alteração | cache_regression; completa; sem assumir UV espacial |
| Iluminação | Classic, Sun rotacionado, ausência de Sun; normais perto de 0,45 e -0,05 | Classes de valor e Combined; mudança apenas onde prevista | gpu_shadow_smoke e marker; rápida/completa |
| Sombras | Modelo/piso e chão virtual, PERSP/ORTHO, luz classic/Sun, detalhes finos | Máscaras não vazias, contagem/IoU/ROI e golden | gpu_shadow_smoke; rápida e completa |
| Técnicas | Seis presets, parâmetros completos; aquarela com hachura, contraste com textura | Golden por técnica, mapas e estatísticas por sujeito | engine_f12_smoke cobre 12 variantes por paridade; ampliar goldens |
| Linhas/AA | Diagonais, subpixel, polígonos côncavos/autointerseção, overlaps, peso 0/fino/grosso | Cobertura e composição ordenada; ROI de traços; máximo local | gpu_raster_smoke, test_raster_composite; rápida/completa |
| Resolução | Pequena, retrato, ímpar e largura >2000 que ativa escala interna | Dimensões/orientação; bordas e reamostragem | MAX_BUFFER_WIDTH, drawing_size; completa |
| Transparência | Film opaco/transparente; opacidade 0/50/100; borda parcial | Alpha separado, RGB premult e sobre fundo preto/branco/colorido | F12 e apresentação; rápida |
| Exclusões intencionais | Cartão facing-camera, slot coplanar com Alpha conectado, geometria vizinha preservada | Ausência só da geometria excluída; não tratar como alpha texture renderizada | check_draw e gpu_cache_smoke; completa |
| Papel/texturas artísticas | Branco/cream/kraft/grey/tracing/grid/dots/custom, imagem assimétrica pequena | Papel/ruído isolados, orientação, conteúdo e Combined | paper, marker_grid_smoke; completa |
| Composição | Papel × fill × strokes; unfinished/fade, construção e chão | Camadas isoladas + final; peso 0 remove tinta | drawing, raster_composite_smoke; rápida/completa |
| Câmeras | PERSP/ORTHO, shift, near, clip distante e aspect; pixel aspect não quadrado como investigação | Matrizes/cobertura/dimensões; golden só após definir comportamento | gpu_smoke, camera_from_object; rápida/completa |
| Pass publicado | Combined scene-linear EXR32, opaco e parcial | Arquivo relido, canais/dimensões/valores/alpha; não só array pré-publicação | engine_f12_smoke; rápida |
| Apresentação | Standard, AgX, look, exposição/gamma, curva RGB; fundo e letterbox | Composição scene-linear; aparência com transformação fixada | gpu_color_management_smoke simula host; ponta a ponta completa |
| Estado/caches | Cold/warm, A→B→A, material/imagem/transformação, undo/redo/load quando aplicável | Resultado incremental vs fresh e golden; geração publicada correta | gpu_cache_smoke, viewport_smoke; completa |
| Pacote | Instalar ZIP isolado e renderizar um caso | Fonte empacotada identificada, golden e ciclo register/unregister | package_smoke; completa/release |

Não adicionar testes que pressuponham PBR, texturas UV, refração, volumetria, GI, motion blur ou passes não expostos. Quando um desses recursos for implementado, exigir contrato e fixture próprios. Um teste analítico de profundidade ou exclusão pode indicar um defeito existente; golden não deve transformar acidentalmente um bug em requisito permanente.

Intermediários: usar diretamente funções e classes já testáveis (`depth_buffer`, `shade_maps`, `GpuDepthPass`, `GpuFaceMapPass`, `GpuShadowPass`, `GpuPaintPass`, `GpuStrokePass`), com `.npy/.npz` em falhas. Comparar IDs/classes exatamente quando semanticamente alinhados; não comparar cores de visualização desses IDs. Para plano/triângulo com numeração dependente de captura, fixar ordem e/ou mapear para identidade estável antes da comparação. Profundidade deve usar mesma definição de q/espaço, máscara de validade e unidades; fundo/sentinelas não entram no erro numérico. Guardar todas as imagens intermediárias em toda execução não é necessário.

## 6. Determinismo e calibração

A aparência manual não implica aleatoriedade temporal: `strokes._seed()` usa hash inteiro estável de coordenadas arredondadas do segmento; papel, hachura, composição e jitter usam sementes explícitas. [Traços](../../croquis_blender/core/strokes.py#L55), [papel](../../croquis_blender/core/paper.py), [shading](../../croquis_blender/core/drawing.py#L158), [composição](../../croquis_blender/core/compose.py).

Fontes plausíveis de variação, derivadas do código:

* float64 CPU versus float32 GPU, compilação FP64 disponível/indisponível, rasterização nas bordas, arredondamento/FMA/implementação de operações por driver;
* depth e desempate de superfícies quase coincidentes; amostragem/precisão em origens distantes e pequenas escalas;
* ordem de objetos/triângulos/planos: altera IDs, classificação e associação do ruído; a ordenação `np.unique` e arredondamento fazem parte do resultado;
* coordenadas subpixel que cruzam arredondamento da semente de traço: pequenas diferenças geométricas podem mudar uma forma inteira de traço;
* versões Blender/NumPy/Python, avaliação depsgraph/modificadores, imagens externas/dirty/reload;
* cache inválido ou estado residual GPU, trabalho por gerações e timing de publicação na viewport. Não há prova nesta leitura de uma race específica; isso é uma categoria a testar.

Fixar ambiente canônico: build hash exato do Blender (não só “5.3”), versões de desenvolvimento, GPU/backend/driver, SO, frame, resolução, aspect, câmera, visibilidade, settings completos e assets. Registrar `PYTHONHASHSEED` fixo é higiene adicional, sem substituir as sementes locais; não há evidência de que o hash aleatório Python seja fonte da textura atual. Usar cenas estáticas; simulações, se futuras, precisam cache/bake versionado. Evitar ordem implícita para escolha de Sun em fixtures.

Protocolo empírico proposto:

1. Selecionar o pequeno corpus canônico e gerar uma saída candidata revisada por caso. Verificar que objeto/sombra/detalhe esperados existem; uma referência vazia não valida o recurso.
2. Fazer pelo menos 10 renders em processos frios e 10 em sessão aquecida por caso; separar custo de compilação do custo de render. Repetir A→B→A para os caches. Comparar todos a uma referência única, sem escolher a posteriori a imagem mais conveniente.
3. Medir por pixel/ROI/borda: máximo, MAE/RMSE, contagem/fração excedente e variação espacial. Se diferença for zero, perfil exato. Se não, investigar primeiro estado não inicializado, cache e caminho diferente.
4. Para variação inevitável, propor o menor atol/orçamento que cubra o envelope observado com margem documentada. Usar pelo menos cinco novas execuções reservadas como validação; repetir em outro dia/reinício. Não usar p99 sozinho para descartar pixels raros críticos. As quantidades são início de experimento, não garantia estatística universal.
5. Introduzir defeitos controlados em cópias descartáveis do teste/entradas: deslocar aresta 1 px, remover segmento curto, variar cor levemente, desligar sombra, alterar alpha, trocar material-ID, invalidar cache incorretamente. Ao avaliar uma futura mutação de código, fazê-la em branch/cópia isolada. Esta etapa atual não realiza mutações.
6. Exigir separação entre variação normal e cada defeito que a suite promete detectar. Onde se sobrepõem, redesenhar fixture/ROI ou criar contrato de intermediário; não elevar indefinidamente a tolerância.
7. Experimentar outras GPUs/backends como validação de portabilidade, em perfis identificados. Manter o canônico estrito. Criar exceção por plataforma apenas com evidência reproduzível; não um mapa de tolerância permissivo por pixel aprendido do candidato.

Não repetir automaticamente até passar, promediar renders para ocultar flicker, ou regenerar goldens quando há flake. Repetição pode classificar a falha e preservar todos os artefatos, sem apagar a reprovação original. Quarentena de caso instável deve ser explícita, temporária e deixar cobertura pendente visível.

## 7. Cor, alpha, HDR e goldens

Manter dois contratos de imagem:

* **Saída do motor:** Combined scene-linear float32 em EXR, com alpha associado/premultiplicado. Comparar RGB premult e alpha diretamente. Isso evita instabilidade de divisão por alpha quase zero.
* **Aparência:** PNG/preview com transformação de exibição fixada e registrada (display/view/look, OCIO config, exposição, gamma, curvas, white balance e demais ajustes relevantes do host). Uma mudança intencional de OCIO/Blender exige revisão própria. As goldens PNG CPU antigas continuam no domínio exato em que foram produzidas; não aplicar uma transformação retroativamente.

Para transparência, comparar alpha, RGB premult e composições lineares sobre preto/branco, opcionalmente fundo colorido conhecido. Alpha não recebe correção gamma. RGB não associado onde alpha=0 pode ser irrelevante; mascarar somente segundo contrato explícito e sem esconder diferenças de alpha ou de contribuição premultiplicada. Não desassociar alpha pequeno como gate principal. Se precisar de visualização straight, usar epsilon documentado apenas no diagnóstico.

EXR preserva float32 e eventual faixa HDR/valores negativos; não fazer clipping, PNG8, autoexposição ou normalização pelo máximo antes do gate numérico. Registrar canais/data window/origem quando usar leitor externo. EXR disponível não prova um pipeline de transporte de luz HDR: o Croquis estiliza cores/tintas majoritariamente no domínio nominal de desenho antes da conversão scene-linear. Testar round-trip float, sem assumir suporte de iluminação HDRI. Criar casos sintéticos >1 para validar o comparador/I/O, não apresentá-los como funcionalidade de iluminação Croquis.

FLIP-HDR pode complementar o diagnóstico com exposições/parâmetros de observação fixos quando existir corpus HDR significativo; não substituir comparação linear. Para SSIM float, declarar `data_range` e o espaço; não inferir do min/max de cada imagem. Fixar também janela, sigma, pesos gaussianos e convenção de covariância. Para previews perceptuais, aplicar a mesma transformação aos dois lados.

Gestão das referências:

1. Preservar `e4169f5` como conjunto CPU histórico. Acrescentar conjunto GPU aprovado, com identificador estável, manifesto e perfil canônico; não gerar uma golden por commit.
2. Manifesto liga case ID ao hash da cena/gerador/assets/settings, imagem, domínio de cor, alpha, resolução/frame, versão do comparador/perfil, código, Blender build, GPU/backend/driver, autor/revisor e justificativa da aprovação. Registro de ambiente é obrigatório mesmo se a baseline for compartilhada entre plataformas.
3. Baseline ausente ou corrompida falha; ambiente não coberto produz resultado explicitamente inconclusivo/não qualificado. Não copiar a imagem atual silenciosamente como referência.
4. Atualização é comando separado com seleção de casos. Gera propostas em staging e relatório antes/depois; revisão humana decide mudança intencional. Commit/PR inclui imagem e metadados, com motivo e origem. CI normal tem leitura, nunca promove referências automaticamente.
5. Começar com binários pequenos no Git, como os três PNGs existentes. Migrar para Git LFS quando volume/histórico justificar; se usar armazenamento externo, objetos imutáveis por hash e manifesto versionado, com disponibilidade garantida. Não exigir serviço/banco para a PoC.

Goldens são um contrato de compatibilidade revisado. Não comprovam verdade física e podem registrar defeitos aceitos. Corrigir um defeito conhecido exige resultado esperado/justificativa explícitos e atualização seletiva.

## 8. CI, custo e localização de regressões

| Nível proposto | Execução | Conteúdo |
|---|---|---|
| Rápido CPU | Cada PR | Contratos/unitários selecionados e três goldens CPU existentes |
| Rápido GPU canônico | Mudanças confiáveis e runner disponível | 4–8 resultados pequenos, Combined/alpha, linhas/sombra/fill e caminhos GPU exigidos |
| Completo | Agendado e antes de release | Seis presets, câmeras/papéis/caches, Vulkan/OpenGL, pacote e viewport real |
| Portabilidade/performance | Jobs separados periódicos | Outras GPUs/drivers/SO, alta resolução e modelos grandes; sem misturar aprovação visual com orçamento de tempo |

A configuração atual de self-hosted evita executar PRs de forks automaticamente. Preservar isso e oferecer execução manual confiável de GPU antes da aprovação; quando a GPU só roda após merge, uma falha identifica a regressão, mas não a previne na integração. Acrescentar agendamento é proposta: o workflow atual não tem cron.

Começar com 480×300 ou 512×320 para cenários simples e manter um caso maior de detalhe/escala na suite completa. Resolução pequena é insuficiente para certificar todos os traços de 1600/2400/3600 px. Priorizar combinações representativas e casos de fronteira; não produto cartesiano de todos os controles. Um preset aquarela ativa vários subsistemas, logo precisa também de cenários isolados.

Startup/compilação GPU e captura podem dominar. Primeiro manter isolamento por processo/fixture como no runner atual. Se necessário, agrupar variantes da mesma cena em um processo com reset explícito, mantendo ao menos uma execução fria e testes de vazamento/cache. Serializar uso do dispositivo; paralelizar CPU e GPUs independentes. Artefatos completos de falha devem ter retenção suficiente para review; outputs aprovados podem guardar apenas resumo/thumbnails e hashes conforme orçamento.

Metas de duração são definidas após medir a PoC, não prometidas com base em tempos históricos de outra cena. A calibração repetida é job específico, não vinte renders por caso a cada PR. FLIP e leitura independente OIIO podem ficar em jobs opcionais.

Para encontrar commit causador: mesmo comando local/CI, checkout fixo e manifesto completo; `git bisect run` só após verificar estabilidade e compatibilidade do harness com revisões antigas. Harness/comparador e referências de teste precisam permanecer fixos durante a bisseção. Commits incompatíveis/que não compilam são classificados separadamente, não como “imagem mudou”. Sem GPU disponível, não simular aprovação por imagem CPU.

## 9. Riscos e limites

* Regressões compartilhadas CPU/GPU escapam à comparação diferencial atual: acrescentar goldens temporais independentes.
* Golden errada congela defeito: revisão e invariantes geométricos são necessários.
* Tolerância global permissiva esconde linhas/sombras pequenas: limites locais e ROIs críticas são centrais.
* Float/driver podem variar: ambiente canônico estrito e perfis experimentais documentados, sem promessa de igualdade universal.
* Código/documentação local divergem e working tree está suja: fixar snapshot antes de coletar referências novas.
* Leitor Blender e escritor Blender podem compartilhar um defeito: fixture analítica e, posteriormente, amostra com leitor EXR independente.
* EXR32 custa espaço e intermediários custam I/O: salvar artefatos completos seletivamente; não reduzir a precisão para caber no Git sem medir.
* CI configurada não equivale a CI remota comprovada. GPU background não equivale a servidor sem contexto gráfico validado.
* Callbacks de viewport são assíncronos por gerações: comparar quadro completo da revisão esperada, não screenshot por atraso arbitrário.
* Testes existentes usam tolerâncias diferentes e SSIM de duas implementações: consolidar com cuidado e evidência.
* Reutilizar código SynHax exige licença confirmada; nada no plano depende de copiar seu código.

## 10. Plano incremental e prova de conceito

| Etapa | Trabalho futuro | Critério de conclusão |
|---|---|---|
| 0 — Fixar a situação atual | Snapshot/commit dos arquivos a validar; inventário de testes; alinhar documentação de cor; registrar execução das suites atuais | Ambiente reprodutível e cobertura efetivamente executada conhecida |
| 1 — Confiar no comparador | Extrair contrato comum; validar shape/canais/finitude; gates por pixel/alpha/ROI; heatmaps opacos; testes sintéticos do comparador | Detecta erro de 1 pixel, alpha e NaN; respeita limite e não altera imagens |
| 2 — Golden GPU mínima | Capturar e revisar quatro casos F12, EXR32 + extração float; manifesto e staging de atualização | Dois runs independentes com mesmo comando/artefatos; baseline ausente reprova |
| 3 — Calibrar | Renders frios/quentes, holdout e defeitos controlados; perfis mínimos por caso | Variação normal passa, defeitos prometidos falham, evidência arquivada |
| 4 — Integrar CI | Estender runner/workflow/relatório; comandos locais; qualificar GPU canônica | CI e execução local concordam e falhas têm diagnóstico suficiente |
| 5 — Ampliar sem inflar | Matriz por recurso, intermediários, estado/caches, pacote/viewport e portabilidade | Cobertura e custo publicados; avaliar OIIO/FLIP só diante de necessidade medida |

PoC mínima proposta:

* Um gerador de cena pequeno, reaproveitando cubo, piso, câmera e Sun de F12, com cilindro/aresta fina se necessário para cobertura real de linhas; settings completamente fixados.
* Quatro resultados: colour_marker opaco, colour_marker transparente com opacidade 50%, watercolour opaco e hatched opaco. Reutilizar as três goldens CPU atuais sem sobrescrevê-las. Suporte completo a seis estilos vem na etapa seguinte.
* Uma GPU canônica com um backend inicialmente (por exemplo, Vulkan na máquina já documentada), build Blender/Python/driver registrados. Não atribuir suporte às outras máquinas pela existência deste teste.
* Quatro EXR32 revisados e respectivos metadados; PNG de preview; comparador NumPy fora do Blender. Igualdade exata se comprovada estável, senão apenas tolerância empiricamente justificada.
* Gates de estrutura, RGB premult, alpha, orçamento de pixels, máximo e ROIs de sujeito/sombra/traço; MAE/RMSE/SSIM como complemento. Reusar pelo menos um teste de depth/IDs/sombra para diagnóstico de etapa, sem desenvolver API pública de passes.
* Relatório JSON/JUnit/HTML contendo referência, atual e diff RGB/alpha, limites e ambiente. Comando local único integrado ao runner atual; atualização de referência explicitamente separada.
* Experimento cold/warm e defeitos sintéticos de cor, alpha, linha ausente, sombra desligada e dimensões/NaN. A PoC só termina se detectar esses defeitos e falhar corretamente quando não renderiza ou não encontra a golden.

Ficam fora da PoC: novo backend, API geral de intermediários, FLIP obrigatório, serviço de aprovação, banco de imagens, LFS compulsório, equivalência Cycles/EEVEE e certificação multiplataforma. O objetivo é demonstrar preservação temporal do Croquis completo com o mínimo de infraestrutura nova.

## Fontes e rastreabilidade

Os links relativos acima apontam aos arquivos efetivamente examinados; linhas e conteúdo podem mudar após esta working tree. As referências externas e detalhes de versionamento estão também em [nota da pesquisa externa](visual-regression-external-research.md).

* [SynHax diff.ts na revisão examinada](https://github.com/syntaxfm/synhax/blob/ff2726d60aaedd4ff8acfb3c32c46b039fd4f88a/src/utils/diff.ts).
* [Blender Render Tests](https://developer.blender.org/docs/handbook/testing/render/).
* [Blender render_report.py na revisão examinada](https://github.com/blender/blender/blob/b9d456b7d38c146fd28e347dc43507d8b471106c/tests/python/modules/render_report.py).
* [OpenImageIO idiff](https://openimageio.readthedocs.io/en/latest/idiff.html).
* [NumPy allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html).
* [scikit-image metrics](https://scikit-image.org/docs/stable/api/skimage.metrics.html).
* [SSIM, publicação original](https://ece.uwaterloo.ca/~z70wang/publications/ssim.pdf).
* [NVIDIA FLIP, implementação e documentação](https://github.com/NVlabs/flip).
