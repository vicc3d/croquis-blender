# Croquis: plano revisado a partir do código atual

Data: 16/11/2026. Última atualização em 28/11/2026. **R0 e R1 concluídos. R2–R7 parciais.** Este documento substitui a ordem de trabalho do [plano anterior](croquis-realtime-gpu.md), mantendo o histórico daquele documento.

## TODO — acompanhamento da execução

- [x] **R0 — baseline:** métricas fixadas para os cenários e backends registrados.
- [x] **R1 — modos e interface:** CPU e CPU + GPU roteados; GPU-only continua sinalizado como indisponível até completar os passes.
- [ ] **R2 — agendamento e custos:** core 31/31, ciclo de vida com 30 redimensionamentos/fechamentos e A/B de callback/GC em 3 × 30 s por condição nos dois backends concluídos. Ainda falta a matriz completa de presets/cenas/resoluções; as latências continuam acima das metas.
- [ ] **R3 — IDs GPU corretos:** o raster FP64 por tiles resolve os IDs em `R32UI` sem raster CPU nas fixtures elegíveis e na cena salva, em dois backends e resoluções. A visibilidade ainda usa a proximidade do primeiro raster. Cenas fora do orçamento usam o fallback CPU. Falta fechar a autoridade de ID/proximidade e validar os limites de contagem e os dispositivos adicionais.
- [ ] **R4 — mapas residentes:** mapas de face, sombras e desvanecimento do preenchimento usam texturas residentes nos estilos sem hachuras. Profundidade e IDs ficam na GPU até um consumidor CPU solicitar leitura. Hachuras, linhas de construção, chão e opacidade ainda podem materializar os IDs.
- [ ] **R5 — linhas e hachuras residentes:** amostras por aresta, compactação de runs e classificação de contornos consultam depth/IDs residentes. A CPU recebe endpoints e flags, recorta e une os segmentos. Falta migrar essas etapas restantes, geração e expansão de `Stroke`, hachuras e demais efeitos.
- [ ] **R6 — geometria e CPU + GPU:** assets locais cobrem instâncias de coleção e Geometry Nodes. A cena mista tem comparação de captura, depth/IDs e RGBA final contra o caminho world-space. Falta fechar a partição CPU + GPU e a matriz de edições.
- [ ] **R7 — WYSIWYG e distribuição:** o ZIP 0.7.9 desta revisão foi instalado em perfil privado. Faltam a comparação da janela real com F12, a matriz dos modos/backends e a validação do pacote sobre a implementação final.

Meta permanece **ativa** até que todos os itens pendentes sejam implementados ou tenham seus limites de aceite explicitamente resolvidos e registrados.

Base examinada: manifesto 0.7.9, working tree sobre `3d779d8162cf74ba64d1174c6a7d9336e08694d9`, incluindo alterações locais e arquivos não rastreados. Fingerprint dos 48 arquivos da extensão, pelo algoritmo de `tools/check.py`: `8f062b854d3208568db0dd1acacbaf2b26e1ae4f6c4c575d9399276b135d772e`. Esse fingerprint identifica o código lido, não certifica testes aprovados nessa revisão.

Conferência final do planejamento: durante a elaboração houve atualização externa do repositório para `859943bb0553c50c66302e7950768e1185b52fed`, com fingerprint da extensão `85d77f11ebcabeb9e0e1ced80099434264b32c9e7878040cce4cf09c7c56ca88` (48 arquivos). Os detalhes da base examinada acima são históricos; a baseline executada nesta revisão está registrada a seguir.

## Registro da execução

### R0 — baseline atual fixada

Execução em Blender 5.3.0 / Python 3.13.13 no RTX 3060 12 GB, com Vulkan e OpenGL disponíveis. Fingerprint atual da extensão (`tools/check.py`): `c3264b0a57ff27eadb569cd9df1ea0d1bb9d03c638f011411b91075bf81d0a1e` (48 arquivos). Fingerprint de validação vigente: `38d9e32dbd6804b23cf6d44b8ec77348da75c0a842e34b5e4e37aa7c592a5f7d` (56 arquivos). Os manifests preservam os fingerprints exatos por execução.

Suites de integridade aprovadas: core 31/31; Blender 8/8; GPU 12/12 em Vulkan e 12/12 em OpenGL; viewport 5/5; visual CPU e comparação de imagens; pacote ZIP instalado em perfil privado; projeto salvo em CPU/GPU nos dois backends. O `.blend` usado nos diagnósticos permaneceu inalterado. Os artefatos estão sob `build/checks/r0-*`.

#### Câmera aquecida, cena de 1.700.168 triângulos, 1920×1080, 30 estados por preset

| Preset | Vulkan p95 (ms) | OpenGL p95 (ms) |
| --- | ---: | ---: |
| Ink | 285 | 267 |
| Grey Marker | 723 | 686 |
| Colour Marker | 705 | 708 |
| Watercolour | 851 | 766 |
| Hatched | 865 | 858 |
| Contrast | 648 | 623 |

Os seis presets atingiram 30 câmeras únicas por backend. Os resultados incluem render completo e readback; não são FPS da viewport. Todos excedem a meta intermediária de 100 ms p95.

#### Edições aquecidas, 30 estados por categoria, 1920×1080

| Edição | Vulkan p95 (ms) | OpenGL p95 (ms) |
| --- | ---: | ---: |
| Transformação de instância | 2.868 | 2.834 |
| Modificador geométrico | 3.197 | 3.161 |
| Material | 671 | 674 |
| Luz | 713 | 706 |
| Estilo | 635 | 685 |

Todas as categorias preservaram estados únicos e render equivalente ao renderer novo. As duas primeiras excedem até o gate diagnóstico atual de 1 s; as demais passam esse gate, mas continuam acima da meta de 100 ms.

#### Cena salva, Colour marker, 1280×1280, 30 câmeras

| Caminho | Vulkan p50 / p95 / p99 (ms) | OpenGL p50 / p95 / p99 (ms) |
| --- | ---: | ---: |
| GPU híbrido | 560 / 587 / 593 | 529 / 562 / 579 |
| CPU | 1.087 / 1.150 / 1.153 | 1.090 / 1.126 / 1.136 |

O diferencial GPU/CPU passou nos dois backends: SSIM ~0,999997, MAE ~1,8e-6 e erro máximo de 36 níveis de byte. O CPU teve custo de câmera aquecida explícito e caches de sombra/casca/chão/papel com 30/30 hits.

#### Caminhadas reais de viewport, 3 × 30 s por preset, 1558×876

Valores abaixo são a média das três caminhadas. Cada uma fez centenas de estados únicos de câmera; a imagem final foi validada em resolução/aspecto completos após a janela cronometrada. Nenhum quadro completo foi descartado.

| Preset | Vulkan: fps / p95 evento→publicação / callback p95 (ms) | OpenGL: fps / p95 evento→publicação / callback p95 (ms) |
| --- | ---: | ---: |
| Ink | 9,53 / 114 / 26 | 10,19 / 111 / 19 |
| Grey Marker | 4,03 / 276 / 54 | 3,76 / 294 / 57 |
| Colour Marker | 4,04 / 268 / 54 | 3,56 / 302 / 57 |
| Watercolour | 3,24 / 329 / 51 | 2,67 / 394 / 56 |
| Hatched | 3,88 / 256 / 56 | 3,49 / 292 / 56 |
| Contrast | 5,24 / 206 / 55 | 4,73 / 239 / 59 |
| Colour Marker CPU | 1,68 / 607 / 590 | — |

As medições não atendem à meta intermediária de 100 ms p95 entre quadros, 66,7 ms evento→publicação ou 4 ms p95 por callback. O CPU manteve qualidade e publicou o estado final, com custo significativamente maior. OpenGL não é universalmente mais rápido: variou por preset e etapa.

#### Limites medidos de R0

- Foram executadas 30 edições por categoria e 3 caminhadas de 30 s por preset para o caminho CPU + GPU em Vulkan e OpenGL. O cenário CPU equivalente foi medido em 30 câmeras da cena salva e em 3 caminhadas Colour Marker; não foi repetido para os seis presets CPU.
- As caminhadas usam o preset e a geometria inicial do arquivo de startup em viewport 1558×876; os benchmarks de câmera e edição usam a fixture de 1,7 M de triângulos ou a cena salva em 1280². As metas de 1920×1080 na cena salva permanecem pendentes.
- A linha de base registra custo completo sincronizado e readback, além de callback e publicação reais; não há perfil de GPU externo confiável no harness atual. Ainda faltam memória em 30 ciclos resize/fechamento e um A/B controlado isolando cada otimização de R2.

### R1 a R6 — andamento após a baseline

- R1 roteia CPU e CPU + GPU, persiste a seleção de processamento, deixa GPU-only indisponível até seus passes estarem completos e apresenta os painéis em Scene Properties. Os contratos core/Blender, CPU viewport, pacote instalado, render F12 e Scene Properties passaram. O smoke de Scene Properties também salva e reabre um `.blend` descartável com modo CPU e estilo próprio selecionado, recarrega o registro de estilos do arquivo persistido e confirma que o estilo não muda o modo de processamento: `build/checks/r1-roundtrip-verified-20261116/run/manifest.json`.
- R2 remove coletas de GC por passe, agrupa avanços do job dentro do callback, atualiza tabelas de face alteradas e evita zeragens substituídas por escritas completas. O smoke de viewport fez 30 ciclos reais de dividir/redimensionar/fechar uma segunda área; todos os recursos conhecidos e timers foram liberados. A memória privada do processo variou +11 MiB entre os ciclos 10 e 30 (tolerância do smoke: 128 MiB); houve +269 MiB entre o primeiro quadro aquecido e o fim, concentrados no aquecimento inicial e sem recursos Croquis ativos ao final: `build/checks/r2-lifecycle-final-20261116/run/`.
- A/B de agendamento, uma caminhada de 10 s por condição, preservou o mesmo hash RGBA da câmera fixa. Agrupar dentro de 4 ms publicou 4,0 fps, evento→publicação p95 269,5 ms e callback p95 54,0 ms; limitar a um estágio por callback publicou 3,3 fps, p95 316,5 ms e callback p95 53,6 ms. A amostra favorece o agrupamento em vazão/latência, sem evidência de cumprir 4 ms por callback: `build/checks/r2-ab-optimized-20261116/run/` e `build/checks/r2-ab-one-stage-20261116/run/`.
- A/B de GC, também uma caminhada de 10 s por condição, forçou 42 coletas após os passes de visibilidade/traços, totalizando 571 ms de `gc.collect()`. Com e sem essas coletas, o hash RGBA da câmera fixa coincidiu; callback p95 foi 53,1 ms com GC forçado e 54,0 ms sem, enquanto fps foi 3,8 e 4,0, respectivamente. Essa única caminhada não sustenta uma conclusão estável de FPS: `build/checks/r2-ab-per-pass-final-20261116/run/` e `build/checks/r2-ab-optimized-20261116/run/`.
- Novo A/B de agendamento: 3 × 30 s por condição em Colour marker, 1558×876, sem leitura de imagem durante o movimento. Com orçamento de 4 ms, encadear etapas em vez de executar apenas uma por callback elevou a taxa. Vulkan: 5,87–5,90 vs 4,43–4,50 fps, evento→publicação p95 175–179 vs 231–241 ms e callback p95 28,7–28,9 vs 26,1–26,4 ms. OpenGL: 5,43–5,50 vs 3,97–4,03 fps, evento p95 212–215 vs 264–266 ms e callback p95 27,7–27,9 vs 26,8–27,1 ms. Nenhum quadro completo foi descartado; todas as caminhadas publicaram o estado mais recente e o hash da câmera fixa coincidiu entre as duas condições dentro de cada backend. Evidências: `build/checks/r2-ab-3x30-optimized-vulkan-20261116/run/manifest.json`, `build/checks/r2-ab-3x30-one-stage-vulkan-20261116/run/manifest.json`, `build/checks/r2-ab-3x30-optimized-opengl-20261116/run/manifest.json` e `build/checks/r2-ab-3x30-one-stage-opengl-20261116/run/manifest.json`.
- Novo A/B de GC, 3 × 30 s por condição com orçamento de callback de 4 ms. A condição com coleta após cada passe fez 482 coletas/7,33 s em Vulkan (5,00–5,37 fps; evento p95 195–215 ms; callback p95 30,8–37,1 ms) e 449 coletas/6,90 s em OpenGL (4,87–4,90 fps; 220–223 ms; callback p95 32,1–32,8 ms). Sem essas coletas, os intervalos foram 5,87–5,90 fps, 175–179 ms e 28,7–28,9 ms em Vulkan; 5,43–5,50 fps, 212–215 ms e 27,7–27,9 ms em OpenGL. Os hashes fixos coincidiram em cada backend e nenhum quadro foi descartado. Manifests com GC por passe: `build/checks/r2-ab-3x30-per-pass-gc-vulkan-20261116/run/manifest.json` e `build/checks/r2-ab-3x30-per-pass-gc-opengl-20261116/run/manifest.json`.
- Tabelas de face: o segundo passe alterou 2 de 4 tabelas, enviando 32 bytes, e o passe seguinte inalterado enviou 0 bytes. A referência que volta a zerar os buffers de pintura produziu RGBA exatamente igual em ink e dois casos de marcador, em Vulkan e OpenGL: `build/checks/r2-pass-ab-vulkan-20261116/run/` e `build/checks/r2-pass-ab-opengl-20261116/run/`.
- R2 continua parcial: mesmo na condição mais rápida, evento→publicação p95 ficou em 175–179 ms em Vulkan e 212–215 ms em OpenGL; callback p95 ficou em 27–29 ms, acima das metas de 66,7 ms e 4 ms. Os A/B repetidos cobrem Colour marker em viewport 1558×876; os outros presets e a cena salva em 1920×1080 permanecem pendentes.
- R3 agora rasteriza IDs em attachment `R32UI`, lê o attachment em vez de reconstruir índices a partir de float e o fornece diretamente aos mapas residentes e à ocupação das sombras. Quando o modo híbrido resolve um empate pela referência CPU, regrava os IDs corretos no attachment via compute; o smoke provou que 1.062 pixels divergentes antes da correção passam a produzir mapas de face idênticos, com upload de 27.648 bytes. O renderer real também usou esses mapas para objetos coplanares com materiais distintos. Os checks de raster/cache, mapas, empates e sombras passaram em Vulkan e OpenGL: `build/checks/r3-r32ui-smoke-vulkan-20261116/run/`, `build/checks/r3-r32ui-opengl-20261116/run/`, `build/checks/r3-r32ui-shadow-vulkan-20261116/run/`, `build/checks/r3-id-repair-vulkan-final-20261116/run/`, `build/checks/r3-id-repair-opengl-20261116/run/`, `build/checks/r3-renderer-repair-vulkan-final-20261116/run/` e `build/checks/r3-renderer-repair-opengl-20261116/run/`.
- R3 permanece parcial: a matriz cobre perspectiva, sobreposição parcial, ordem invertida e três materiais coplanares. A GPU ainda diverge da referência CPU em 1.932 pixels nos planos quase coincidentes, 19 na sobreposição parcial, 82 na perspectiva e 235 no caso coplanar com três materiais, antes do reparo híbrido. Esses casos ainda exigem resolução CPU; `R32UI` e o reenvio tornam os consumidores consistentes, mas não eliminam esse cálculo. A validação conserva o limite de menos de `2**24` faces até executar casos de contagem maior.
- Uma nova fatia R3 classifica grupos conservadores de faces em planos coplanares e acrescenta reparo esparso dos IDs `R32UI`; se a máscara deixar qualquer divergência fora dos candidatos, usa upload integral. Os 10 casos passaram em Vulkan e OpenGL, sem divergências fora da máscara e com todas as texturas reparadas iguais à referência. Nos seis casos divergentes, o teste enviou 49.056 bytes contra 165.888 bytes em uploads integrais equivalentes (−70,43%); numa fixture com 11 faces, 2 foram candidatas. Ao zerar a máscara deliberadamente, os seis casos acionaram o fallback integral e mantiveram a equivalência. O reparo foi então integrado ao renderer híbrido: a fixture integrada encontrou 1.222 pixels a corrigir e enviou 9.776 bytes, contra 27.648 bytes para upload integral; uma máscara incompleta forçada disparou o fallback integral com a razão esperada. Os quatro smokes finais (empates e `gpu_face_maps_smoke` nos dois backends) passaram: `build/checks/r3-integrated-final-ties-vulkan-20261116/manifest.json`, `build/checks/r3-integrated-final-ties-opengl-20261116/manifest.json`, `build/checks/r3-integrated-final-face-vulkan-20261116/manifest.json` e `build/checks/r3-integrated-final-face-opengl-20261116/manifest.json`. O renderer atualiza a textura residente in-place para preservar aliases do projetor. A referência CPU ainda resolve a imagem inteira; os ganhos medidos são de transferência de IDs, não de raster CPU, então R3 permanece parcial. Contorno temporário: uma primeira integração recriou a textura e deixou um alias em cache obsoleto; o upload integral passou a atualizar a textura existente. Uma execução marcou os artifacts como passados mas caiu no encerramento; liberar `_fallback_layers` e `_fallback_passes` antes de fechar os passes permitiu concluir as rodadas finais. Esses ajustes são específicos desta execução.
- R4 começou com a fatia de marcador elegível: `GpuPaintPass` monta descritores e reduz bounds das camadas a partir do mapa residente por compute, sem leitura de mapas por pixel. O renderer omite a criação CPU dos mapas completos de valor, cor, tom e, agora, do mapa separado de planos. A primeira redução de orientação lia IDs de face na CPU; ela foi migrada à GPU na fatia registrada abaixo. A equivalência visual passou numa fixture alongada e no smoke integrado nos dois backends: `build/checks/r4-face-id-angles-vulkan-verified-20261116/run/` e `build/checks/r4-face-id-angles-opengl-verified-20261116/run/`. As imagens ficaram dentro do gate existente: erro máximo 2,62e-7 em Vulkan e 3,21e-7 em OpenGL; um dispatch de bounds, 1.128 bytes de metadados/buffers iniciais e zero bytes de readback. O caminho real com materiais ambíguos também adiou os mapas CPU depois do reparo R3. As validações anteriores da pintura residente seguem em `build/checks/r4-deferred-final-vulkan-20261116/run/` e `build/checks/r4-deferred-final-opengl-20261116/run/`.
- A fatia de contraste sem sombras lê valor e tom da textura residente e executa a cobertura de tinta no compute, sem enviar mapas de pixel pela CPU. Em Vulkan e OpenGL, o erro máximo contra `ink.paint` foi 6,57e-8, o upload de mapas de pixel foi zero, e a integração adiou os mapas CPU: `build/checks/r4-contrast-resident-vulkan-retry-20261116/run/` e `build/checks/r4-contrast-resident-opengl-20261116/run/`.
- A integração seguinte habilitou mapas e pintura residentes com sombras. O primeiro gate ponta a ponta falhou com erro máximo de 0,481 e 417 pixels acima da tolerância; a comparação dos mapas e dos IDs mostrou que as flags de sombra tinham origem vertical diferente do attachment `R32UI`. O ajuste inverte as linhas somente na textura de flags residente, preservando a orientação do retorno NumPy compatível. Depois dele, `gpu_face_maps_smoke` passou em Vulkan e OpenGL: erro máximo de 1,28e-7/1,43e-7 no marcador e 6,46e-8/7,74e-8 no contraste; sem upload de mapas nem readback de flags/profundidade. O smoke dedicado de sombras também passou nos dois backends, 16 casos cada, com flags residentes exatas: `build/checks/r4-shadow-final-vulkan-20261116/run/` e `build/checks/r4-shadow-final-opengl-20261116/run/`. Um crash no encerramento de uma tentativa anterior foi rastreado a uma referência de textura (`contrast_fill`) retida pelo teste; o `finally` agora solta os aliases antes de fechar os passes. A integração do passe de sombras também passou a amostrar diretamente os IDs `R32UI` da câmera: zero bytes de upload do índice por pixel e 6.912 IDs evitados por quadro, sem readback de flags/depth e com paridade preservada. Os checks atualizados passaram nos dois backends: `build/checks/r4-resident-ids-final-vulkan-v3-20261116/run/` e `build/checks/r4-resident-ids-final-opengl-20261116/run/`.
- A redução de eixo longo agora consome o attachment residente `R32UI`: `GpuFaceMomentsPass` agrega contagem, `x`, `y`, `x²`, `y²` e `xy` por plano com acumuladores inteiros de 64 bits, e devolve somente a tabela compacta. A fixture sintética confirmou totais exatos, ângulos dentro de `1e-12` da referência CPU e carry acima de `2³²`; em 4 planos, o readback foi 192 bytes para uma imagem de IDs de 35.200 bytes. No renderer (96×72, 7 planos), leu 336 bytes e não enviou IDs por pixel nem fez varredura CPU. `gpu_face_maps_smoke` passou em Vulkan e OpenGL, com erro de preenchimento sombreado de 1,28e-7/1,43e-7 para marcador e 6,46e-8/7,74e-8 para contraste: `build/checks/r4-face-moments-vulkan-v5-20261116/run/` e `build/checks/r4-face-moments-opengl-v2-20261116/run/`. A amostra integrada levou 3,16 ms em Vulkan e 0,76 ms em OpenGL, incluindo inicialização de buffers; esses tempos ainda não são uma comparação A/B nem representam buffers aquecidos.
- R4 permanece parcial: `drawing.View` ainda materializa profundidade/IDs para consumidores CPU legados, e hachura e aquarela seguem pendentes.
- Ajustes desta validação, mantidos aqui como histórico temporário: `BOOL` do shader não pode ser comparado a `0` (usar `!view_ids_native`); Blender 5.3 não aceita `Buffer(UINT)` como dado inicial de `GPUTexture(R32UI)`, então a fixture escreve os IDs por compute; `gpu.compute.dispatch` recebe `x, y, z` separados; a referência NumPy converte as coordenadas a `uint64` antes de elevar ao quadrado. O `finally` solta shader/textura antes de fechar os passes, evitando manter recursos Vulkan vivos após uma falha. No bootstrap da instalação Store, o primeiro acesso recebeu WinError 1920 e a tentativa seguinte encontrou um perfil parcial; relançar pelo launcher autorizado em um diretório de saída novo concluiu os checks. Os manifests das tentativas com falha estão em `build/checks/r4-resident-ids-final-vulkan-v2-20261116/run/`, `build/checks/r4-face-moments-vulkan-20261116/run/`, `build/checks/r4-face-moments-vulkan-v2-20261116/run/` e `build/checks/r4-face-moments-vulkan-v3-20261116/run/`. Esses casos são histórico temporário, não instruções permanentes do agente.
- R5 acrescentou geração GPU dos samples por aresta e consulta às texturas residentes de depth/IDs; somente endpoints compactos voltam à CPU, que reconstrói os segmentos/pontos médios. Os quatro casos ortográficos/perspectivos passaram exatamente em Vulkan e OpenGL. Em 2.336 amostras, o caminho residente enviou 1.040 bytes em vez dos 41.624 bytes do upload completo de amostras, não enviou depth e leu 432 bytes compactados em vez de 9.344 bytes não compactados. No `GpuRenderer` real, o cenário sombreado produziu 16 registros compactos a partir de 488 amostras, com 1.248 bytes de upload, zero upload de depth, 68 bytes de readback (contra 1.952) e nenhum fallback. Os smokes de geração e `gpu_face_maps_smoke` passaram nos dois backends: `build/checks/r5-edge-generation-vulkan-v4-20261116/run/manifest.json`, `build/checks/r5-edge-generation-opengl-v1-20261116/run/manifest.json`, `build/checks/r5-renderer-integration-vulkan-v1-20261116/run/manifest.json` e `build/checks/r5-renderer-integration-opengl-v1-20261116/run/manifest.json`. Um primeiro smoke contou como fallback a chamada de arestas feita antes de haver texturas residentes; o método passou a tratar isso como rota não aplicável, e as execuções finais registram zero fallback.
- R5 segue parcial: clipping anterior, cálculo de profundidade de view, classificação/união de contornos, geração/expansão dos traços, hachuras e efeitos ainda não foram migrados; a fronteira CPU recebe os endpoints compactos e permanece parte do algoritmo híbrido. Não há aceite de GPU-only nem de leitura zero de segmentos durante a câmera aquecida.
- R6 agora mantém instâncias de coleção e Geometry Nodes em assets locais. Na cena mista, uma curva inelegível recebe um asset world-space próprio sem expulsar os assets dos meshes elegíveis. `cache_regression` passou com captura byte a byte igual ao rebuild frio, três instâncias Geometry Nodes, ordem de IDs preservada e reuso do core ao mover a instância: `build/checks/r6-gn-mixed-final-20261116/run/manifest.json` (`FAILURES: 0`). O smoke valida captura/contrato de geometria, não renderização GPU ponta a ponta; buffers compartilhados e a partição/otimização CPU + GPU ainda faltam. A primeira inicialização do runner Store falhou com `WinError 1920`; a rodada final usou o launcher autorizado e encerrou normalmente.
- R7 segue pendente; os smokes desta etapa não comprovam a comparação WYSIWYG na janela real nem fecham distribuição e matriz de modos.
- A falha histórica do pytest core veio do CPython host sem NumPy e do Python empacotado no Blender sem pytest; `check_contracts.py` passou separadamente. Para fechar a lacuna, CPython 3.13.13 e `requirements/dev.txt` foram preparados em venv temporário fora do repositório e `tools/check.py --suite core --python-exe ...` passou com 31/31 testes após a integração R3: `build/checks/r2-core-cpython313-v3-20261116/run/manifest.json`. A primeira tentativa pela Store não recebeu o argumento do launcher; a tentativa seguinte deixou um perfil parcial após `WinError 1920`, então o smoke foi relançado em diretório novo com `--store-launcher` e concluiu. O histórico da coleta anterior permanece em `build/checks/r4-core-regression-blenderpython-20261116/run/manifest.json`.

### Avanços em 27/11/2026

- **R2.** Uma caminhada de 30 s em Colour Marker, Vulkan e 1558×876 publicou 5,23 quadros/s. O p95 evento→publicação foi 207,9 ms e o p95 do callback foi 29,8 ms. A amostra passou no smoke de publicação e ficou acima das metas de latência. Evidência em `build/checks/realtime-final-walk-vulkan/manifest.json`.
- **R3.** Em Vulkan e OpenGL, a fixture com 11 faces usou o raster CPU em apenas 2 faces ambíguas e produziu os mesmos IDs da referência integral. O oclusor aciona o raster integral. Uma edição só de material recompõe os IDs nativos quando elimina a ambiguidade. Fora da região isolada, valem os IDs do raster GPU. Na cena salva de 6.452 faces, os 30 quadros aquecidos ainda usaram o raster CPU integral. Em Vulkan, a 1280×1280, o p95 com readback foi 686,7 ms. A versão da cena salva difere da usada em R0. Evidência em `build/checks/realtime-final-project-vulkan/artifacts/project-1/saved-project-diagnostic.json`.
- **R4.** A aquarela com sombras e sem hachuras usa o mapa de faces residente. A lista de lavagens usa as cores presentes nas faces e mantém a ordem do desenho. O erro máximo de preenchimento contra CPU foi 5,06e-7 em Vulkan e 5,66e-7 em OpenGL, com zero bytes de upload e readback dos mapas de pixels. O preset Aquarela ativa hachuras e ainda depende de mapas CPU.
- **R5.** O reaproveitamento da textura compacta devolvia endpoints de quadros anteriores na última linha de leitura. O smoke passou de 4.800 para 4.400 endpoints com a mesma textura e confirmou os índices exatos nos dois backends, tanto com amostras CPU quanto com geração residente.
- **R6.** A captura incluiu a curva legada, a entrada mesh convertida entregue pelo depsgraph, os meshes diretos e as instâncias de coleção e Geometry Nodes. O RGBA final de Colour Marker com sombras foi idêntico ao render da captura fria em world-space em ambos os backends.
- **R7.** O ZIP 0.7.9 foi instalado em perfil privado e o smoke passou em Vulkan. Na cena salva, o diferencial CPU/GPU passou em Vulkan e OpenGL após liberar a textura retida pelo teste. O SSIM foi 0,999995/0,999996, com erro localizado de até 88 níveis de byte e 1.214 traços CPU contra 1.213 no híbrido. Esse teste compara renders da cena salva. A comparação do display da janela com F12 segue pendente. Evidências em `build/checks/realtime-final-package/manifest.json`, `build/checks/realtime-saved-parity-vulkan/manifest.json` e `build/checks/realtime-saved-parity-opengl/manifest.json`.

Validação desta revisão: core 31/31 no CPython 3.14 com dependências do cache local, Blender 8/8, GPU 13/13 em Vulkan e 13/13 em OpenGL, viewport 3/3 e instalação do ZIP. Os manifests GPU estão em `build/checks/realtime-final-gpu-vulkan/manifest.json` e `build/checks/realtime-final-gpu-opengl/manifest.json`.

#### Profundidade de câmera e contornos residentes

O passe de contorno usa a textura de profundidade `R32F` e os IDs `R32UI` da câmera. As posições de amostra e o limite de profundidade preservam a decisão legada. A CPU recebe as flags por segmento e continua fazendo o recorte, a união e a geração dos traços. A leitura integral de profundidade fica sob demanda para falhas de visibilidade residente. O smoke da cena mista confirmou RGBA exato entre o caminho residente, a leitura integral e a recuperação forçada, nos dois backends.

No A/B da cena salva em 1280×1280, os hashes RGBA coincidiram nos 31 estados de câmera de cada backend. Em todos os quadros aquecidos, a leitura de profundidade caiu de 6,25 MiB para zero. A leitura dos IDs continuou em 6,25 MiB. O passe de contorno enviou 20.590 bytes e leu 4.352 bytes por quadro na mediana.

| Backend | p50 de projeção e visibilidade com leitura integral / residente | p95 do quadro completo com leitura integral / residente |
| --- | ---: | ---: |
| Vulkan | 26,1 / 17,0 ms | 657,2 / 649,1 ms |
| OpenGL | 23,6 / 19,3 ms | 607,7 / 626,1 ms |

Cada condição mediu 30 estados aquecidos. A mediana da etapa caiu nos dois backends. O p95 do quadro completo variou em sentidos opostos. A resolução de IDs por material ainda consumiu cerca de 230 ms na mediana e usou o raster CPU integral. Evidências em `build/checks/realtime-outline-ab-{vulkan,opengl}-{resident,eager}/manifest.json`.

Em uma caminhada de 30 s em Vulkan, Colour Marker e 1558×876, a viewport publicou 6,03 quadros/s, com p95 de 173,2 ms entre evento e publicação e de 26,8 ms no callback. As metas de 66,7 ms e 4 ms seguem abertas. O smoke de viewport passou em Vulkan e OpenGL, assim como os 13 checks GPU de cada backend e os 31 testes do core. Evidências em `build/checks/realtime-outline-walk-vulkan/manifest.json`, `build/checks/realtime-outline-viewport-{vulkan,opengl}/manifest.json`, `build/checks/realtime-outline-gpu-{vulkan,opengl}/manifest.json` e `build/checks/realtime-outline-core/manifest.json`.

### Raster de IDs por material em 28/11/2026

O raster FP64 por tiles de 8×8 aplica cobertura, profundidade e desempate por pixel na GPU. A CPU compartilha com a referência a projeção, o recorte no plano próximo e a ordem dos grupos de triângulos. Os 13 casos do smoke cobrem perspectiva, recorte, superfícies coplanares, origem distante, escalas distintas e desempate entre tamanhos de triângulo. O renderer selecionou o resultado GPU mesmo quando um oclusor exigia anteriormente a referência integral. O smoke dos mapas de face verificou preenchimento residente após resolver a ambiguidade e recuperou os IDs corretos quando o teste restringiu o orçamento de tiles.

No A/B da cena salva de 6.452 faces, os 31 estados de câmera de cada par produziram hashes idênticos para IDs e RGBA. Todos os quadros da condição GPU registraram `cpu_reference_material_ids=false`. A coluna de IDs mede a mediana de 30 movimentos com câmera aquecida. O p95 do quadro completo inclui a captura e o readback de RGBA.

| Resolução e backend | IDs p50 CPU / GPU | Quadro completo p95 CPU / GPU |
| --- | ---: | ---: |
| 1280×1280 Vulkan | 248,4 / 22,9 ms | 844,4 / 449,1 ms |
| 1280×1280 OpenGL | 223,5 / 22,8 ms | 610,5 / 327,4 ms |
| 1920×1080 Vulkan | 218,1 / 22,4 ms | 1201,0 / 494,4 ms |
| 1920×1080 OpenGL | 203,6 / 25,9 ms | 613,8 / 412,6 ms |

O passe GPU enviou cerca de 1,03–1,06 MiB de tabelas na mediana e leu os IDs resolvidos para os consumidores CPU. A leitura inicial dos IDs continua ocorrendo. Em 1280×1280 são duas leituras de 6,25 MiB por quadro ambíguo. A visibilidade ainda consulta a proximidade do raster nativo. O passe híbrido mantém fallback CPU explícito acima de 500 mil faces de entrada, acima de 1 milhão de referências por tile somadas para o quadro, ou quando o passe GPU falha. Os manifests estão em `build/checks/realtime-exact-ids-ab-{1280x1280,1920x1080}-{vulkan,opengl}-{gpu,cpu}/manifest.json`.

A caminhada de 30 s em Vulkan na janela da cena salva publicou 3,13 quadros/s com desenho de 836×836. O p95 evento→publicação foi 572,2 ms e o p95 do callback foi 84,9 ms. O smoke de publicação ociosa também passou. Passaram GPU 13/13 em cada backend, core 31/31 e a instalação do ZIP em perfil privado. Evidências em `build/checks/realtime-exact-ids-saved-walk-vulkan/manifest.json`, `build/checks/realtime-exact-ids-saved-viewport-vulkan/manifest.json`, `build/checks/realtime-exact-ids-gpu-{vulkan,opengl}/manifest.json`, `build/checks/realtime-exact-ids-core/manifest.json` e `build/checks/realtime-exact-ids-package/manifest.json`.

### Leitura dos IDs sob demanda

A câmera mantém o `R32UI` residente até um consumidor pedir os IDs. Quando há ambiguidade, primeiro seleciona o attachment FP64 resolvido. O preenchimento residente e as sombras usam o attachment selecionado diretamente. A referência CPU ainda pode solicitar os IDs nativos durante a recuperação. O cache da vista retém a cópia NumPy depois da primeira solicitação, e uma mudança de câmera invalida o acesso ao attachment anterior. O cache do projetor conserva separadamente resultados com e sem leitura na CPU.

Os smokes dos mapas de face verificaram zero leitura integral para os caminhos residente nativo e residente ambíguo sem efeitos CPU. Ativar o acabamento inacabado na vista ambígua em cache fez uma leitura dos IDs resolvidos. O quadro seguinte reutilizou a cópia. Um limite artificial de tiles acionou uma leitura dos IDs nativos e preservou os IDs da referência CPU. Os 31 testes do core, os 13 checks GPU em cada backend e os 30 ciclos da viewport passaram. Evidências em `build/checks/realtime-camera-ids-core-final/manifest.json`, `build/checks/realtime-camera-ids-gpu-{vulkan,opengl}/manifest.json` e `build/checks/realtime-camera-ids-lifecycle/manifest.json`.

Nos três pares A/B da cena salva em 1920×1080, cada par teve 31 estados com hashes idênticos de IDs e RGBA. O Colour Marker padrão leu 8.294.400 bytes de IDs resolvidos por quadro aquecido. A condição antecipada leu 16.588.800 bytes, somando IDs nativos e resolvidos.

| Backend e rodada | Quadro completo p50 antecipada / sob demanda | Quadro completo p95 antecipada / sob demanda |
| --- | ---: | ---: |
| Vulkan, primeira | 444,8 / 435,1 ms | 493,4 / 572,7 ms |
| Vulkan, ordem inversa | 434,7 / 426,4 ms | 520,9 / 491,6 ms |
| OpenGL | 325,4 / 342,8 ms | 393,9 / 388,4 ms |

O perfil de um quadro aquecido em Vulkan atribuiu 112 ms à geração CPU de traços e 52 ms ao cálculo CPU do desvanecimento. O perfil inclui a sincronização e o readback de RGBA e descreve a amostra instrumentada. Evidências em `build/checks/realtime-camera-ids-ab-{vulkan,opengl}-{eager,resident}/manifest.json`, `build/checks/realtime-camera-ids-repeat-vulkan-{eager,resident}/manifest.json` e `build/checks/realtime-camera-ids-profile-vulkan/manifest.json`.

Na caminhada de 30 s em Vulkan, a janela da cena salva publicou 3,20 quadros/s com desenho de 836×836. O p95 evento→publicação foi 353,0 ms e o p95 do callback foi 85,1 ms. Essa execução mede a janela real nesta revisão. Evidência em `build/checks/realtime-camera-ids-saved-walk-vulkan/manifest.json`.

## Requisitos definidos pelo usuário

1. Qualidade completa em todos os quadros, inclusive durante navegação: mesma resolução configurada, técnicas, espessuras, sementes e cobertura. Sem qualidade adaptativa, efeitos desativados, reconstrução a partir de resolução reduzida ou refinamento posterior de um desenho simplificado.
2. Um renderizador Croquis com opção de processamento **CPU**, **GPU** ou **CPU + GPU**.
3. Os painéis Croquis aparecem somente em **Scene Properties**, quando o renderizador Croquis estiver ativo. Em termos de API, `bl_context = 'scene'`; não confundir o breadcrumb “Scene” mostrado na captura com a localização atual do código, que usa `bl_context = 'render'`.
4. Preservar controles, presets próprios, transparência e exportações PNG/SVG/PDF. A mudança de localização/visibilidade é intencional e substitui o contrato antigo que mantinha Croquis visível em outros renderizadores.

## O que mudou desde o plano anterior

| Área | Situação observada no código | Consequência para o novo plano |
| --- | --- | --- |
| Geometria local | `SceneSnapshot` já inclui assets locais, instâncias e transferência de ownership; `GpuProjector` reutiliza buffers por malha/instância | Estender esse trabalho. Não reiniciar a migração de geometria. |
| Alcance do caminho local | `scene_view.py` restringe elegibilidade a malhas diretas; instâncias de coleção/Geometry Nodes e casos mistos podem cair no caminho world-space | Completar cobertura depois de atacar os custos da câmera já elegível. |
| Mapas residentes | `GpuFaceMapPass` existe, mas o renderer só o usa para marcador sem sombras/hachuras/contraste/IDs ambíguos | O próximo avanço deve atender ao preset real com sombras, não apenas melhorar o smoke restrito. |
| Trabalho CPU duplicado | Antes de `fill_provider`, `drawing.shade_maps` já produz mapas CPU; `GpuPaintPass.render` ainda exige arrays e monta camadas/bounds na CPU | Mudar o contrato dos produtores/consumidores para realmente evitar construir esses mapas. |
| Visibilidade GPU | `visible_runs` identifica fronteiras na GPU, mas recebe amostras/depth CPU, lê uma textura com registro por amostra e faz `flatnonzero` na CPU | Não é compactação residente de ponta a ponta. Reaproveitar a lógica e migrar entrada/saída. |
| Materiais ambíguos | `GpuRenderer.render_steps` ainda chama `visibility.depth_buffer` CPU para resolver IDs | Prioridade alta: é custo medido e também impede usar mapas residentes. |
| Traços | `strokes_for` permanece CPU; `GpuStrokePass` monta listas, concatena vértices e ordena tiles na CPU | Migrar descritores, expansão e binning juntos para evitar outra fronteira de transferência. |
| Navegação | O congelamento explícito durante gesto foi removido; há um quadro em execução e estado mais recente | Refinar o agendador atual, não recriá-lo. Testar fome de publicação em cenas lentas. |
| Apresentação | `present.py` agora compõe scene-linear e deixa a transformação de display ao Blender | Validar a janela real; não adicionar uma segunda transformação OCIO. A descrição de LUT própria em `gpu-renderer.md` está desatualizada. |
| Seleção de dispositivo | `engine.py` instancia `GpuRenderer` diretamente; `ops.draw` instancia `CpuRenderer` diretamente | A opção CPU/GPU/CPU + GPU exige uma seleção comum aos fluxos, não apenas um dropdown. |
| Interface | `_Base` em `ui.py` usa Render Properties e não define `poll` do motor | Mover para Scene e condicionar todos os painéis ao renderizador ativo. |

O `GpuRenderer.backend` atual é `gpu_hybrid`; chamar esse caminho de “GPU somente” seria incorreto. Os testes de materiais ambíguos comprovam a necessidade do fallback, não sua eliminação.

## Evidência de desempenho que orienta a prioridade

Os JSONs de [Vulkan](../../build/checks/current-source-30-camera-gpu-vulkan-20261116/artifacts/project-1/saved-project-diagnostic.json) e [OpenGL](../../build/checks/current-source-30-camera-gpu-opengl-20261116/artifacts/project-1/saved-project-diagnostic.json) foram relidos e agregados nesta revisão. São 30 estados aquecidos distintos, 1280×1280, Colour marker, 6.456 triângulos. Medem edição→render→readback completo, não FPS da janela.

Os dois manifests identificam a fonte `6381cbe719213f77ad8ad9c2ad21e34e3bd5c623dc12653d475f78b3e4b84a85`, diferente do checkout examinado. Portanto servem para priorizar hipóteses; R0 deve atualizar a baseline antes de atribuir esses números ao código atual.

| Medida histórica | Vulkan | OpenGL |
| --- | ---: | ---: |
| Quadro completo p50 | 538,8 ms | 521,8 ms |
| Quadro completo p95 | 591,4 ms | 532,3 ms |
| Captura aquecida, mediana | 1,20 ms | 1,18 ms |
| IDs exatos CPU, mediana | 135,5 ms | 131,5 ms |
| Etapa de raster/composição de traços, mediana | 68,2 ms | 89,8 ms |
| Upload de malhas locais | 0 bytes por quadro aquecido | 0 bytes por quadro aquecido |
| Readback de depth | 13.107.200 bytes | 13.107.200 bytes |
| Upload da amostragem de sombras | 17.405.072 bytes | 17.405.072 bytes |
| Readback da amostragem de sombras | 6.553.600 bytes | 6.553.600 bytes |
| Upload registrado na rasterização/composição dos traços | 26.324.158 bytes | 26.324.158 bytes |

Os tempos por etapa incluem misturas de CPU, submissão e espera e podem ser aninhados; não somá-los nem tratá-los como duração pura de kernels. O campo de upload dos traços inclui o estágio de composição, não apenas coordenadas de linhas. O painel de métricas precisa esclarecer esse escopo.

Nesse benchmark os caches de traços, simplificação e cobertura tiveram zero hits em câmeras novas. Aumentar cache de imagens recorrentes não resolve órbita contínua. `resident_face_maps_used=false` e `cpu_reference_material_ids=true` explicam por que uma implementação GPU existente não acelerou esse fluxo. OpenGL foi melhor nessa medida específica; manter ambos na comparação, sem declarar um vencedor universal.

## Contrato dos três modos de processamento

| Opção visível | Comportamento obrigatório | Falha ou recurso indisponível |
| --- | --- | --- |
| CPU | Todos os passes de cálculo do desenho na CPU; reutilizar `CpuRenderer` e o núcleo NumPy. Render final CPU não depende de compute/SSBO/FP64 GPU | Não inicializar o backend de cálculo GPU para renderizar. Validar execução CPU mesmo quando os recursos GPU do Croquis estejam indisponíveis. |
| GPU | Todos os passes de cálculo intensivo do desenho na GPU, incluindo IDs ambíguos, mapas, visibilidade e traços | Sem fallback silencioso para algoritmos CPU. Enquanto um caso não for suportado, indicar motivo e disponibilizar a escolha explícita CPU + GPU ou CPU. |
| CPU + GPU | Distribuição por etapas: CPU e GPU colaboram conforme capacidade, dependências e perfil. Reaproveitar o renderer híbrido atual como ponto de partida | Fallback de etapa é permitido com diagnóstico e mesma qualidade. A opção só deve prometer participação de ambos quando houver GPU compatível; sem ela, indicar indisponibilidade e oferecer CPU. |

CPU continua envolvida no acesso a Blender/depsgraph, comandos de execução, I/O e serialização em qualquer modo. A apresentação de uma imagem CPU na interface do Blender pode usar a GPU gráfica do host; isso não transforma o cálculo em híbrido. Da mesma forma, exportar descritores GPU para escrever SVG/PDF usa CPU para serializar, sem recalcular silenciosamente o desenho no CPU.

CPU + GPU não significa renderizar o quadro inteiro duas vezes nem garante paralelismo simultâneo. Começar com partição explícita de passes; só sobrepor tarefas independentes quando custo de comunicação e sincronização justificar. Não exigir que esse modo seja sempre mais rápido que GPU.

`processing_mode` deve ser uma propriedade de cena persistida no `.blend`, separada dos presets artísticos. Trocar de preset não altera dispositivo, e trocar dispositivo não marca o estilo como Custom. Para arquivos existentes que usam `CROQUIS_GPU` e não têm o novo campo, migrar para CPU + GPU, correspondente ao comportamento atual. Para cenas novas, propor CPU + GPU quando disponível, CPU caso contrário; uma seleção explícita salva deve ser respeitada.

Manter inicialmente o identificador interno `CROQUIS_GPU` para abrir arquivos existentes, mas apresentar um único renderizador **Croquis** no seletor. Renomear o identificador interno só com migração específica testada. Enquanto o modo GPU completo não estiver implementado, identificá-lo como indisponível/em implementação; não fazê-lo apontar para o híbrido.

## Interface solicitada

Layout proposto em Scene Properties, apenas com Croquis ativo:

```text
Croquis
  Processamento: [ CPU | GPU | CPU + GPU ]
  [presets e prévia existentes]
  Camera / This view
  Tamanho e ações de desenho/exportação
  Line
  Technique and light
  Hatching
  Composition and paper
  Fine settings
```

O seletor nativo de renderizador permanece no local administrado pelo Blender; não criar um segundo seletor Croquis em outro painel. Todos os painéis/subpainéis Croquis usam o mesmo `poll` baseado em `context.scene.render.engine`. O painel desaparece ao selecionar EEVEE/Cycles/Workbench e reaparece com suas configurações intactas ao voltar. Scene Properties de cena fixada no editor deve respeitar o contexto dessa cena.

A mudança alcança `ui.py`, `props.py`, `engine.py`, `ops.py`, `rendering/__init__.py`, `i18n.py`, os testes de interface/pacote e a documentação de uso. Atualizar a expectativa de localização em `check_feature_contract.py` de forma explícita, preservando o restante do inventário de controles e as referências visuais do desenho.

## Etapas de execução

### R0 — fixar baseline e fechar lacunas de medição

- Registrar hashes da fonte, testes, fixtures e configuração; executar as suítes aplicáveis em processo isolado. Os renders da sessão aberta não são usados como bancada mutável.
- Incluir na execução core os arquivos hoje fora da lista explícita: `test_visibility_depth_buffer.py`, `test_raster_composite.py` e `test_ground_shadow_batch.py`. Confirmar também os smokes registrados por backend.
- Medir separadamente preparação/captura, GC, alocações, hashing, parâmetros/geração de traços, binning, bytes de entrada/saída, esperas e publicação. Contabilizar inicialização/zeragem de buffers, mesmo que o código atual a exclua de `upload_bytes`.
- Adicionar motivos de inelegibilidade dos mapas residentes, caminho local/world-space por objeto e uso/falha de runs GPU; o mapa `passes` atual ainda agrega parte disso como CPU legado.
- Separar três medições: cálculo com sincronização final, publicação sem readback por quadro e fidelidade com extração de pixels fora da janela cronometrada. Não confundir submissão com conclusão GPU.
- Testar câmera em cena pequena, a cena salva e uma arquitetura com muitos traços, além da fixture de 1,7 milhão de triângulos. Registrar densidade de linhas/hachuras, não só triângulos.

Aceite: baseline da revisão fixada, 30 edições por categoria e três percursos de 30 s por preset para GPU/híbrido onde disponíveis; cenário equivalente CPU com custo explicitado. Observador não solicita redraw, não lê imagem inteira em cada frame e conta estados novos. Usar profiler externo se não houver temporização GPU confiável exposta; não instalar dependências de cálculo sem uma hipótese medida.

### R1 — motor único, seleção de processamento e Scene Properties

- Introduzir uma seleção central de backend para viewport, F12 e `Draw the view`, substituindo os construtores fixos em `engine.py`/`ops.py`.
- Adaptar CPU a um contrato de avanço/cancelamento compatível com o motor; reutilizar providers e caches existentes. GPU híbrido conserva seu caminho atual. O contrato deve aceitar resultado CPU ou textura GPU, sem forçar conversões em todos os modos.
- Investigar o contexto GPU do RenderEngine: `bl_use_gpu_context` é configuração da classe atual. Provar que o render final CPU não inicializa os recursos de cálculo GPU, e que o modo GPU recebe contexto válido. A simples troca de factory não comprova CPU funcional sem compute disponível.
- Implementar propriedade persistida e migração descritas acima, painel em Scene, `poll` comum, traduções e indicação objetiva de incompatibilidade do modo.
- Troca de modo cancela trabalho anterior, libera recursos de forma segura e invalida apenas caches dependentes. Não publicar quadro produzido pelo modo anterior como se fosse novo.
- Serialização de PNG/SVG/PDF usa resultado da escolha ativa. No modo GPU, a futura exportação lê descritores/polígonos finais; não chama `CpuRenderer` silenciosamente.

Aceite: CPU e CPU + GPU funcionam nos fluxos completos; GPU só fica selecionável como funcional para casos com todos os passes necessários implementados, sem redução de qualidade. Testar salvar/reabrir, estilos próprios, troca de cena/modo/motor, Source Camera/This view, câmera enquadrada, seis subpainéis e instalação do pacote. Um teste deve falhar se CPU chamar cálculo GPU ou GPU chamar fallback de desenho CPU.

### R2 — remover custos evitáveis e corrigir o agendamento

- Medir `gc.collect()` nos `finally` de visibilidade e raster de traços; substituir coleta por quadro/lote por ciclo de vida explícito, somente após provar que recursos continuam sendo liberados corretamente. Coletas em `close()` têm outro propósito.
- Reutilizar buffers de amostras, tabelas, índices, scratch e saída. `paint.py` ainda cria mapas convertidos e um array de zeros de imagem inteira; `face_maps.py` reutiliza capacidade mas reenfileira tabelas completas. Atualizar somente revisões alteradas.
- Separar métrica de criação, zeragem, atualização e reutilização; cache hit não significa zero transferência.
- Agrupar passes curtos no mesmo callback dentro de orçamento de CPU. Hoje há um `next(job)` por chamada e timer de 10 ms: não impor uma espera de redraw entre todos os passes quando eles podem ser encadeados.
- Testar explicitamente a política `_MAX_STALE_VIEW_AGE_MS=300`. Em movimento contínuo, um frame completo que leve mais que esse limite pode ser descartado repetidamente. Definir uma política que assegure progresso e exponha idade real durante a migração; aumentar o limite não conta como ganho de FPS nem aprova tempo real.
- Congelar inputs por geração e distinguir atualização de câmera de mudança de geometria/estilo. Usar propriedade clara das texturas publicada/em produção, com double buffering quando necessário, para não apresentar resultado parcial por alias de recurso.

Aceite: sequências de câmera continuam publicando quadros completos, não há fila ilimitada e não há crescimento de memória em 30 ciclos de resize/fechamento. Cada otimização tem A/B e preservação visual. Ganhos de GC/alocação são hipóteses até medidos; não prometer que resolverão o gap até 33,3 ms.

### R3 — IDs de superfície corretos na GPU

- Evoluir os cinco casos de `gpu_material_ties_smoke.py` de diagnóstico de fallback para teste de uma resolução GPU efetiva. Adicionar perspectiva, sobreposição parcial, ordem dos triângulos e múltiplos materiais coplanares.
- Produzir ID inteiro e proximidade autoritativos no dispositivo, com critérios de comparação/desempate equivalentes ao CPU. O formato float usado atualmente tem limite de IDs e não deve crescer sem validação.
- Começar pelo conjunto conservador de faces/tiles ambíguos; provar que a seleção não exclui casos relevantes. Avaliar FP64 localizado ou representação high/low apenas onde os testes exigirem; medir custo total.
- Direcionar os consumidores para o ID resolvido. Corrigir IDs só na cópia CPU deixa a textura original inconsistente; a mesma autoridade deve alimentar preenchimento, sombras e demais operações que dependam de ID.

Aceite: na cena salva e fixtures aprovadas, `cpu_reference_material_ids=false` por execução GPU correta, com equivalência de IDs/regiões e qualidade completa. Casos não resolvidos ficam indisponíveis em GPU somente e continuam funcionais no modo híbrido. Não substituir a regra de empate para ganhar tempo sem tratar isso como mudança visual separada.

### R4 — pipeline de mapas residente para o preset real

- Retirar a obrigação de criar `drawing.View.zbuf/index` e `shade_maps` como NumPy no caminho GPU. Introduzir resultados internos residentes com materialização explícita para testes/exportação/consumidores CPU do modo híbrido.
- Encadear depth/ID resolvido → normais/planos/valores → sombra no modelo/chão → classificação/settling → cor/tom → preenchimento. Reaproveitar os shaders já escritos e mudar sua alimentação/saída.
- Migrar as reduções por plano, orientação ao observador, `long_axis_angles`, bounds e planejamento de camadas que hoje exigem varredura CPU. Preservar ordem dos planos, arredondamentos e jitter determinístico.
- Fazer o Colour marker com sombras da cena salva usar o caminho residente. Em seguida expandir para contraste, aquarela e máscaras de hachura. Remover as restrições apenas junto com consumidores compatíveis, sem desativar os efeitos que as motivam.
- Expor revisão das tabelas por face; uma órbita não deve reenviar cor/tom de material inalterado. Separar dados dependentes de câmera daqueles dependentes de geometria/luz.

Aceite: para cada técnica migrada, mapas CPU de resolução integral deixam de ser construídos e os passes de sombra/pintura deixam de fazer readbacks. `resident_face_maps_used=true` sozinho não basta. Enquanto linhas ainda dependam de depth CPU, registrar essa transferência restante sem declarar pipeline todo residente.

### R5 — segmentos, traços e hachuras residentes

- Reaproveitar as regras atuais de `visible_runs`, migrando geração de amostras, clipping e consultas de profundidade para GPU. Produzir segmentos compactos por count/prefix-sum/scatter estável; não devolver um registro por amostra à CPU.
- Migrar classificação de contorno, união colinear, densidade e junções. Preservar representante, ordenação e extremos usados pelas sementes.
- Substituir `list[Stroke]` e o laço Python por descritores de traço, expansão GPU de centro/ribbon e listas de tiles geradas no dispositivo. Reproduzir even-odd, quatro sublinhas, ordem de composição, quebras e traço duplo.
- Preservar a sequência de `random.Random` e os parâmetros do estilo. Um caminho híbrido transitório pode gerar parâmetros compactos CPU; isso não aprova o modo GPU somente. Um PRNG diferente ou sementes ancoradas à geometria seriam mudanças visuais separadas.
- Migrar hachuras, linhas de construção, chão, fade e recortes para os mesmos descritores. Compatibilidade se mede com controles combinados, não apenas presets padrão.
- Sem indirect draw/fences públicos comprovados no build, comparar compute por tile com lotes de capacidade conhecida. Detectar overflow, preservar último quadro completo e recuperar capacidade de forma explícita; nunca truncar traços silenciosamente.

Aceite: zero readback de segmentos/mapas durante câmera aquecida em GPU somente, nenhum algoritmo intensivo de traços CPU, e vetores exportados equivalentes aos descritores renderizados. Nesta etapa, o modo GPU pode ser promovido ao conjunto completo de estilos/casos que passar na matriz.

### R6 — completar geometria e otimizar CPU + GPU

- Estender assets locais a instâncias de coleção/Geometry Nodes e cenas mistas; uma instância não elegível não deve obrigar a duplicar toda a cena em world-space.
- Materializar geometria mundial apenas para consumidores CPU que realmente precisem dela; preservar a referência e o modo híbrido durante a transição. Testar escala negativa/não uniforme, modificadores, cutouts e instâncias com resultados avaliados diferentes.
- Compartilhar buffers/recursos entre câmera e sombra no contexto apropriado. Na captura, distinguir transformação, material e topologia com invalidação conservadora verificável.
- Otimizar CPU como backend de produção: manter ganhos recentes de depth, sombras em lote, hull e papel; localizar o custo residual de traços/raster. Avaliar código nativo CPU ou processo persistente somente sobre arrays próprios, com cancelamento e limite de memória; não acessar `bpy`/GPU por workers arbitrários.
- No híbrido, usar partição de passes registrada e comparar A/B com CPU/GPU. Só adicionar paralelismo CPU/GPU quando não recriar transferências que R4–R5 eliminaram. Uma única cena não define a melhor partição para todos os estilos.

Aceite: todas as categorias de edição produzem o mesmo resultado que reconstrução integral, sem recaptura/upload de malha em câmera aquecida e sem invalidar a cena inteira por alteração local quando os eventos permitirem distingui-la. Publicar desempenho separado de câmera, transformação, material e modificador; CPU completo pode continuar abaixo da meta de FPS sem reduzir qualidade.

### R7 — fechar WYSIWYG, distribuição e decisão nativa

- Manter o apresentador scene-linear atual. Capturar viewport real e comparar com F12 em mesma câmera/área/escala, incluindo Standard, AgX, looks, exposição, gamma, alpha e pixels não quadrados. O smoke atual simula OCIO depois do framebuffer; não comprova sozinho o display final da janela.
- Validar câmera enquadrada vs vista livre, resize, overlays/profundidade, duas viewports, cancelamento F12 e troca de modo. Preservar escala artística e resoluções internas do algoritmo de referência; não variar essas resoluções em função do movimento/carga.
- Fortalecer o gate visual conforme o [diagnóstico de regressão](../development/visual-regression-assessment.md): hashes de referências, diferenças RGB opacas/alpha separado, regiões de linhas finas e referências congeladas independentes. Atualizar contrato de localização dos painéis sem regenerar imagens do desenho para esconder mudanças.
- Medir CPU/GPU/híbrido em todas as funções suportadas, instalar ZIP em perfil privado e verificar migração de arquivos/estilos. Corrigir documentos que ainda descrevem UI, LUT ou fallback de versões anteriores.
- Se o perfil após uma fatia residente revelar limitação da API Python, fazer um protótipo nativo daquele gargalo sem esperar todas as etapas. Exigir prova de compartilhamento de recursos/contexto/sincronização e ganho fim a fim. Não adicionar CuPy/CUDA se os dados precisarem passar pela RAM a cada passe.

Aceite: funcionalidades e qualidade completas por modo, evidências de publicação real, pacote testado e limites documentados por hardware/backend. O protótipo nativo só vira dependência de produção se o ganho superar seus custos de integração, memória e distribuição.

## Metas, recursos e critérios finais

- Hardware inicial: RTX 3060 12 GB, Ryzen 5 5600G e ~16 GB de RAM, conforme inventário anterior. Confirmar novamente o ambiente em R0. Usar recursos `gpu`, NumPy e OCIO já presentes antes de introduzir runtimes adicionais.
- Meta intermediária de navegação: p95 ≤100 ms entre quadros novos completos. Meta principal: p95 ≤33,3 ms, p99 ≤50 ms e idade evento→publicação p95 ≤66,7 ms em cenários declarados. 60 FPS continua meta adicional, não compromisso universal.
- Medir na cena salva em 1280×1280 para comparar com os relatórios e em 1920×1080 para o alvo do produto. Nunca comparar resoluções/presets diferentes como se fossem otimização.
- CPU, GPU e CPU + GPU têm os mesmos critérios de qualidade; os resultados de desempenho são separados. Disponibilidade funcional CPU não exige prometer 30 FPS em qualquer cena. Falha de velocidade fica explícita.
- Objetivo CPU do add-on: p95 ≤4 ms e p99 ≤8 ms por callback; registrar separadamente avaliação/captura indivisível do Blender. Quantificar execução GPU e espera, não apenas tempo para chamar dispatch.
- Contabilizar recursos por sessão e compartilhados, picos temporários, referências de quadros publicados e buffers em voo. Começar com limites próprios de 4 GiB GPU/1 GiB caches CPU, calibrados contra cena e outras aplicações; pressão de memória não autoriza reduzir qualidade.
- Qualidade: CPU congelado continua pixel-exato nas fixtures canônicas; comparações GPU mantêm gates existentes e acrescentam máscaras/IDs/traços/ROIs. Não relaxar tolerâncias para aprovar uma migração. A sequência temporal precisa de imagens corretas durante movimento, não apenas após a pausa.
- Falha de GPU/overflow tem diagnóstico e recuperação explícitos. GPU somente nunca muda automaticamente para cálculo CPU. Híbrido registra sua distribuição real. Nenhum modo publica uma imagem incompleta para cumprir FPS.

## Ordem prática e primeira entrega

`R0 → R1 → R2 → R3 → R4 → R5 → R6 → R7` é a sequência principal. Testes de display e interface começam em R1; diagnóstico de API/nativo pode antecipar-se assim que um gargalo for comprovado. A extensão de instâncias de R6 não bloqueia acelerar a câmera da cena já elegível.

Primeira entrega: baseline da revisão atual + motor Croquis com CPU/CPU + GPU honestamente roteados + opção GPU identificada conforme capacidade real + painéis exclusivamente em Scene quando Croquis estiver ativo. Em seguida, reduzir alocação/esperas e resolver IDs ambíguos para destravar a fatia residente do preset com sombras. Esse recorte traz a interface solicitada cedo e ataca custos medidos, preservando os avanços já implementados.

Arquivos centrais: `engine.py`, `ui.py`, `props.py`, `ops.py`, `i18n.py`, `scene_view.py`, `scene_geometry.py`, `rendering/{__init__,contracts,cpu,preparation}.py`, `rendering/gpu/{renderer,project,depth,face_maps,visibility,shadow,paint,strokes,present}.py` e os testes citados em cada etapa. A fonte visual CPU é compartilhada como especificação executável, mas não deve ser executada integralmente como pré-requisito do caminho GPU residente.
