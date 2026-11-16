# Croquis: migração para GPU e navegação em tempo real

Plano proposto em 15/11/2026, atualizado em 16/11/2026. Esta sessão implementou fatias iniciais de P1, P2 e P6, fixtures de diagnóstico para P3 e atingiu o gate de quadro completo p95 ≤1 s na cena arquitetônica aberta em CPU/Vulkan/OpenGL. O plano completo continua em aberto. As validações e medições estão descritas em [desenvolvimento do motor GPU](../development/gpu-renderer.md) e no [benchmark da cena aberta](../development/gpu-current-scene-2026-11-16.md); os manifests guardam amostras e hashes.

## Estado da implementação e medições em 16/11/2026

- **P0 — baseline:** captura e validação de referência registradas antes das alterações. A matriz final usa 30 estados únicos por caso, mas transformação (p95 3.144 ms, cerca de 3,14 s) e modificador (p95 3.476 ms, cerca de 3,48 s) ainda falham o orçamento de 1 s. Isso não demonstra 30 FPS nem latência evento→apresentação.
- **Gate de quadro completo da cena aberta:** com `teste.blend`, Colour marker, papel branco e 1280×1280, 30 estados de câmera aquecidos mediram p95 998,3 ms em CPU, 591,4 ms em Vulkan e 532,3 ms em OpenGL, usando o hash de código `6381cbe7…4b84a85`. O diferencial CPU↔Vulkan da cena salva passou (SSIM 0,999997) e os três baselines CPU permaneceram pixel-exatos. A CPU passa por margem curta; seu p99 é 1.017 ms. Esse resultado cobre só esta cena e esse caso, não a matriz de eventos, os estilos todos ou a publicação na viewport.
- **P1 — geometria local:** fatia inicial para malhas diretas suportadas, com assets indexados deduplicados, matrizes por instância, fallback world-space e testes de linked objects/cutout. Os handlers de undo/redo/load também têm regressões de limpeza e recaptura, exercitadas diretamente; ainda faltam operações reais de undo/redo e reabertura de arquivo. Coleções e Geometry Nodes permanecem fora do caminho local.
- **P2 — dados residentes:** fatia depth/ID→mapas de face→preenchimento marcador elegível. Reutiliza quatro buffers de tabela por capacidade e a textura por resolução; os smokes focados e a suíte GPU completa passaram em Vulkan e OpenGL. O caso de contraste, sombras, hachuras e IDs ambíguos permanece no caminho legado; contornos e outros mapas ainda não foram migrados.
- **P3 — precisão:** smoke cobre cinco fixtures (coincidente, quase coincidente, origem distante, escala pequena e planos separados) e passou nos dois backends. Ele valida quando o gate exige IDs exatos; a resolução de materiais ambíguos ainda usa a referência CPU.
- **P6 — publicação contínua:** escalonador permite um quadro completo em execução e agenda o estado mais recente, sem reduzir resolução ou efeitos. O smoke curto publica durante um gesto em cena pequena; os gates de latência, memória, resize e múltiplas viewports não estão fechados.
- **P3 além das fixtures, P4–P5, P7 e P8:** não concluídos. O motor completo segue experimental e não deve ser anunciado como tempo real.

Este plano continua o [plano do motor GPU](croquis-gpu-renderer.md), substituindo sua meta de desempenho de até 1 s por uma sequência de metas interativas. Os contratos de preservação dos seis estilos, controles, CPU de referência e exportações continuam valendo. Consultar [validação anterior](../development/gpu-validation-2026-11-15.md) para distinguir resultados medidos de pendências. O checkout contém mudanças em andamento: congelar hashes dos arquivos antes de medir, sem restaurar ou sobrescrever trabalho existente.

## Resultado pretendido e decisões

Produzir quadros novos durante órbita, pan, zoom e transformação, aproveitando ao máximo a RTX 3060. Manter geometria e resultados intermediários residentes na GPU. Deixar na CPU a comunicação com Blender, a avaliação que o próprio Blender executa, pequenas tabelas/configurações e a materialização de exportações quando solicitada.

A métrica de sucesso é o tempo até uma imagem atualizada, sua fidelidade e sua estabilidade temporal. Percentual de funções portadas para GPU não é critério de conclusão.

Decisões propostas:

- Usar primeiro `gpu` do Blender com Vulkan, compute, SSBO, rasterização e desenho instanciado. Comparar OpenGL em execução física.
- Preservar qualidade completa em todos os quadros, inclusive durante movimento, conforme decisão do usuário em 15/11/2026. Manter resolução e todos os efeitos configurados; prévia adaptativa, redução de resolução durante navegação e refinamento posterior de quadros simplificados ficam fora do escopo.
- Usar os mesmos passes para viewport e F12. Materializar imagem/vetores na CPU apenas para exportação, testes e diagnósticos, fora do caminho normal de navegação.
- Medir os limites da API Python antes de investir em integração nativa. Não assumir acesso direto a recursos internos do EEVEE, CUDA ou DLSS a partir de um SSBO Python.

## Recursos confirmados nesta sessão

| Recurso | Evidência local | Uso no plano |
| --- | --- | --- |
| GPU | NVIDIA GeForce RTX 3060, 12.288 MiB de VRAM, driver 621.24 | Render principal por raster/compute; alocações persistentes e passes agrupados. |
| CPU | AMD Ryzen 5 5600G; 12 processadores lógicos reportados | Captura incremental e tarefas CPU residuais; concorrência apenas se reduzir a latência total. |
| RAM | 15,87 GiB físicos utilizáveis; 8,12 GiB disponíveis no instante da consulta | Evitar cópias de arrays, duplicação por instância e processos com cópia integral da cena. |
| Blender | 5.3.0, build `02f0899d78e3`, instalação Microsoft Store | Executar testes isolados pelo runner existente e launcher MSIX. |
| Runtime | Python 3.13.13 dentro do Blender; Python 3.14 no PATH do shell | Dependências binárias precisam corresponder ao runtime que as carregará. |
| GPU Python | Vulkan ativo; compute, `GPUStorageBuf`, `draw_instanced` presentes | Base suficiente para começar sem instalar CUDA. |
| Limites consultados | Textura até 32.768; grupos por eixo [2147483647, 65535, 65535]; tamanho por eixo [1024, 1024, 64] | Consultar novamente em cada dispositivo; limites por eixo não comprovam o máximo de invocações por grupo. Testar grupos pequenos antes de ajustar ocupação. |
| Leitura SSBO | A docstring local de `read()` informa espera pela conclusão de operações GPU | Remover dependência de leituras síncronas no ciclo de câmera. |
| API não encontrada | `draw_indirect`, fences/barreiras públicas e tipos de timer/query não encontrados na inspeção efetuada | Usar capacidades explícitas e passes limitados; temporização GPU externa quando necessária. |
| Integração de viewport | RNA expõe `bl_write_viewport_depth` e funções `bind/unbind/support_display_space_shader` | Validar profundidade e transformação de display antes de criar substitutos. `hasattr`/`dir` na classe não identificaram esses membros; inspeção RNA confirmou sua presença. |
| Bibliotecas instaladas no Blender | NumPy, PyOpenColorIO, OpenImageIO, OpenEXR | Arrays pequenos, gerenciamento de cor e validação/exportação. |
| Ferramentas opcionais | Numba, CuPy, SciPy, psutil e PyOpenCL não encontrados nesse Python; nvcc, nsys, ncu, CMake, Ninja e cl não encontrados no PATH consultado | Instalação opcional somente em uma etapa que justifique a dependência. Ausência no PATH não prova ausência em todo o disco. |

Havia 1.846 MiB de VRAM em uso na consulta; isso não é orçamento garantido. Reconsultar memória e carga antes de cada medição. Não alterar clocks, limite de potência, drivers ou processos de outros aplicativos como parte das otimizações do add-on.

## Gargalos e destino dos dados

| Caminho atual | Mudança pretendida | Dependência/risco |
| --- | --- | --- |
| `scene_geometry.py`, `scene_view.py`, `contracts.py`: captura e representação de triângulos mundiais | Malhas locais indexadas, tabela de instâncias, revisões separadas; matrizes aplicadas na GPU | Malhas avaliadas iguais não podem ser inferidas apenas de `obj.data`; modificadores e Geometry Nodes podem produzir diferenças. |
| `gpu/depth.py`, `project.py`: projeção/raster com leitura integral | Retornar handles de profundidade, proximidade e ID; consumidores GPU usam os mesmos recursos | Convenção de q, perspectiva, clipping e ordem em superfícies próximas. |
| `gpu/renderer.py`: `vis.depth_buffer` CPU para materiais ambíguos | Resolução determinística das ambiguidades na GPU | Float32 do depth de hardware não reproduz automaticamente a referência float64. |
| `gpu/visibility.py` e `core/visibility.py`: GPU amostra e CPU monta trechos/classifica/une | Seleção, clipping, amostragem, runs, compactação e união por passes compute | Ordem estável e quantidade variável de resultados. |
| `preparation.py`, `drawing.shade_maps`, `gpu/shadow.py`: planos e mapas voltam à CPU | Tabelas por superfície e mapas residentes; reduções e sombras encadeadas | IDs dos planos afetam jitter, orientação e aparência. |
| `core/strokes.py`: laço por segmento, junções, `random.Random`, polígono | Descritores compactos de traço, expansão paralela e raster GPU | PRNG e ramificações do algoritmo fazem parte do resultado atual. |
| `core/hatch.py`, `compose.py`: máscaras, hachuras e composição auxiliar | Geração/recorte GPU usando mapas residentes | A quantidade de traços cresce com densidade/resolução. |
| `gpu/strokes.py`: listas Python, empacotamento e agrupamento de tiles CPU | Contagem, prefix-sum, scatter e ordenação estável por tile na GPU | Ordem de cobertura e alpha; overflow. |
| `gpu/paint.py`: pintura GPU alimentada por mapas/tabelas CPU | Aceitar recursos residentes; gerar máscaras, bounds e listas de camadas na GPU | Sequência de camadas, precisão e custo de filtros de aquarela. |
| `engine.py`: congela quadro durante operadores de navegação | Produzir quadros atuais com escalonamento limitado e publicação contínua | Cancelar a cada evento pode impedir qualquer conclusão. |
| `gpu/present.py`: conversão sRGB fixa | Display transform Blender/OCIO em GPU, compartilhado com critérios F12 | Alpha, AgX, exposição, gamma e possível dupla conversão. |

Os perfis anteriores localizaram ~1,16 s em traços CPU, ~0,80 s em duas preparações/uploads e ~1,70 s em recaptura de malhas compartilhadas; a resolução CPU de superfícies custou ~1,6 s em outro diagnóstico. Esses números não devem ser somados nem projetados como ganho futuro: vêm de cenários/revisões distintos. `scene_geometry.py` já existe no checkout atual; medir seu estado antes de refazer otimizações.

## Metas e orçamento

Referência: RTX 3060, viewport 1920×1080, seis presets, cenários separados de cena pequena, modelo arquitetônico real e aproximadamente 1,7 milhão de triângulos. Registrar também número de arestas, segmentos visíveis, polígonos, hachuras, materiais e instâncias: triângulos sozinhos não explicam custo.

| Marco | Critério proposto, ainda não demonstrado |
| --- | --- |
| Resposta interativa intermediária | p95 do intervalo entre quadros novos ≤100 ms durante navegação aquecida; sem congelar até soltar o mouse. |
| Tempo real principal | p95 ≤33,3 ms entre quadros novos, p99 ≤50 ms, evento→publicação p95 ≤66,7 ms, em cada cenário/preset aprovado. |
| Meta adicional | p95 ≤16,7 ms em cenas/presets que couberem; informar o domínio aprovado, sem promessa universal de 60 FPS. |
| CPU do add-on | Objetivo p95 ≤4 ms por callback e p99 ≤8 ms; registrar separadamente bloqueios indivisíveis do depsgraph/captura Blender. |
| Qualidade durante movimento | Todos os quadros novos mantêm resolução e efeitos configurados, com os mesmos critérios visuais usados em repouso. Se o tempo exceder o orçamento, registrar o gate como reprovado e continuar a otimização. |
| Edição de geometria/modificador | Medir latência até geometria realmente atualizada; alvo inicial p95 ≤1 s nas fixtures. Não anunciar 30 FPS para essa categoria a partir de resultados de câmera. |
| Inicialização | Primeiro quadro, compilação e pré-aquecimento medidos à parte; orçamento definitivo após P0. |

Envelope inicial de investigação para 33,3 ms: 4 ms de CPU/orquestração, 24 ms de trabalho GPU, 2 ms de apresentação e 3,3 ms de margem. É uma distribuição proposta, não uma medição; tempos sobrepostos não devem ser somados duas vezes. Usar trace para rever a divisão.

No caminho de navegação aquecida completo, a meta estrutural é zero readback integral de mapas/segmentos e zero upload de malhas inalteradas. Leituras pequenas de diagnóstico também podem bloquear; retirá-las do caminho crítico, medir sua frequência e não alegar ausência de stalls apenas por transferirem poucos bytes.

## Entregas em ordem

### P0 — baseline atual e provas de API

1. Congelar hashes de fonte, fixtures, build, driver e backend. Reexecutar as medições relevantes no checkout atual, em processos isolados.
2. Instrumentar captura, depsgraph, preparação, alocação, upload, submissão, espera/readback, CPU de traços, publicação e idade do quadro. Contabilizar bytes e chamadas por passe.
3. Exercitar 30 edições por categoria e três percursos contínuos de câmera de 30 s por preset. Contar apenas quadros novos correspondentes a estados distintos; reapresentar a mesma textura não conta como FPS de render.
4. Separar benchmark de apresentação do benchmark que lê a textura para validar pixels. O observador não deve pedir redraws nem exigir readback em todo quadro.
5. Fazer probes isolados de compute→compute, compute→vertex/fragment, imagens/SSBO, formatos inteiros, compilação FP64, instancing, RNA de display e depth. Consultar limites e medir casos mínimos.
6. Se a temporização não distinguir submissão de execução, capturar Vulkan com Nsight Systems em processo de teste. A ferramenta é opcional e sua instalação não foi realizada neste plano.

Concluído quando houver baseline reproduzível por preset/categoria, testes visuais verdes e uma tabela de recursos executados de fato. API presente não basta. Usar `tools/check.py`, `performance_edit_matrix.py`, `viewport_publication.py` e as suítes GPU existentes como base; acrescentar navegação contínua.

### P1 — geometria local e invalidação precisa

1. Evoluir `SceneSnapshot` para armazenar vértices/índices/adjacência locais, material por face, malha avaliada e tabela de instâncias. Adaptar o render CPU apenas na fronteira em que precisa de triângulos mundiais.
2. Deduplicar captura por geometria avaliada compatível e revisão, sem hash completo de vértices a cada redraw. Reconciliar instâncias de coleção e Geometry Nodes.
3. Reutilizar buffers GPU entre depth, sombra e preparação. Uma transformação atualiza matriz/bounds; material atualiza tabela; câmera atualiza uniforms e passes dependentes.
4. Separar revisões de topologia, posição, transformação, material, imagem, luz e estilo. Preservar invalidação conservadora quando o Blender não permitir distinguir o evento com segurança; medi-la como tal.
5. Tratar escala não uniforme/negativa, cutouts, mudanças de topologia, undo/redo e file-load.

Concluído quando câmera não recapturar/recarregar malhas, transformação isolada não duplicar todos os vértices, memória escalar com malhas únicas + instâncias e todas as edições incrementais coincidirem com reconstrução completa. Fotografar contadores antes/depois; não prometer ganho percentual antecipado.

### P2 — mapas residentes e planos GPU

1. Criar resultados internos com handles GPU; arrays NumPy tornam-se materializações explícitas para diagnóstico/exportação. Migrar produtores e consumidores em fatias completas para não trocar um readback por outro upload.
2. Encadear depth/ID/q → normais/planos/valores → sombras → máscaras/fade → preenchimento, mantendo dados no dispositivo.
3. Calcular normais, centros, chaves quantizadas e reduções por plano em compute. Ordenar/compactar de forma estável, preservando equivalência lexicográfica com a referência. Simular chaves largas em palavras de 32 bits se a capacidade inteira necessária não estiver disponível.
4. Reaproveitar preparação independente da câmera. Atualizar orientação/ranking dos planos visíveis conforme o algoritmo atual exige. Preservar `roundEven`, valores negativos, IDs e sementes.
5. Migrar planejamento de camadas/bounds de marcador e aquarela que ainda depende de varredura CPU dos mapas. Papel/ruído determinísticos podem continuar pré-computados e cacheados se não forem gargalo.

Concluído quando os passes de mapas/pintura não exigirem leitura integral por quadro e seus testes diferenciais passarem. Enquanto linhas ainda dependerem de depth CPU, identificar esse readback restante explicitamente; zero global só pode ser declarado depois de P4–P5.

### P3 — superfícies ambíguas e precisão

1. Criar fixtures com faces coincidentes/quase coincidentes, materiais diferentes, modelos distantes da origem, clipping e escalas extremas.
2. Investigar resolver candidatos ambíguos por tile/pixel com comparação de q e desempate equivalentes à referência. Reproduzir a política atual de IDs, sem assumir que ID mínimo é o critério correto.
3. Comparar três caminhos: cálculo relativo à câmera em FP32; representação high/low quando suficiente; FP64 localizado na resolução que realmente exige precisão. Registrar custo e erro de cada um na RTX.
4. Se a enumeração de candidatos ou precisão ainda impedir o orçamento, manter o fallback CPU identificado apenas no modo completo, e deixar o gate de tempo real desse caso reprovado até resolver. Caso se proponha outra regra de empate, tratá-la como mudança visual separada.

Concluído quando `cpu_reference_material_ids` deixar de ser necessário nos casos aprovados, com IDs e regiões de material verificados. Não pressupor que FP64 GPU seja rápido ou reproduza automaticamente toda a referência.

### P4 — visibilidade e segmentos na GPU

1. Migrar classificação de arestas/silhuetas, projeção, near clipping, recorte da moldura e contagem de amostras.
2. Executar mínimo 3×3, testes de oclusão, fechamento de lacunas, identificação de runs e classificação de contorno em compute.
3. Usar count → prefix-sum → scatter para saída de tamanho variável em ordem estável. Limitar capacidade por blocos e verificar overflow.
4. Migrar `merge_collinear`, densidade e junções com agrupamento espacial, ordenação estável e componentes conectados. Preservar orientação, representante e desempates que influenciam as sementes.
5. Encadear os segmentos compactos diretamente à geração de traços. O adaptador CPU transitório pode ler segmentos compactos, mas não conta como etapa final concluída.

Concluído quando não houver leitura CPU dos segmentos no caminho aprovado, inclusive em hachuras posteriormente migradas; comparar segmentos, contornos e cobertura, além de testar cenas com muitas linhas longas e oclusões fragmentadas.

### P5 — traços, hachuras e raster sem listas Python

1. Definir descritor de traço com extremos, flags, peso, parâmetros aleatórios, opacidade, ranges e identidade. Separar geração dos parâmetros da expansão de vértices.
2. Tratar `random.Random` como parte do contrato. Prototipar geração compatível com a sequência atual (inclusive ramos e segundo traço) na GPU. Como transição, gerar poucos parâmetros na CPU e expandir na GPU; medir esse custo residual. Um novo PRNG só entra como versão de estilo explícita com comparação visual.
3. Expandir centro, arco, ondulação, taper, ribbon, interrupções e traço duplo em compute. Usar contagem/prefix-sum/alocação reutilizável para comprimentos variáveis.
4. Produzir hachuras por nível e ângulo usando máscaras GPU, recortar runs e reutilizar o mesmo gerador. Migrar linhas de construção, chão e fade relevantes.
5. Construir listas de tiles na GPU com count/prefix/scatter e ordenação por índice original do traço. Preservar even-odd, quatro sublinhas de cobertura e ordem de composição.
6. Sem indirect draw disponível, comparar compute por tile com desenho instanciado de capacidade limitada e slots inativos descartados. O limite de capacidade deve ter custo medido; buffers enormes vazios não são solução automática.
7. Detectar overflow no próprio dispositivo: invalidar aquele resultado, preservar o último quadro válido e agendar recuperação com leitura explícita do estado fora do fluxo normal, ampliação/lotes e diagnóstico. Nunca publicar um croqui incompleto como completo.
8. Ao exportar SVG/PDF, materializar os mesmos descritores/polígonos finais sob demanda ou usar a referência comprovadamente equivalente. Comparar trajetórias e ordem, não só a imagem rasterizada.

Concluído quando câmera aquecida não criar `list[Stroke]` nem executar laço Python por traço/amostra/pixel e os seis estilos passarem nos testes diferenciais. Qualquer geração de parâmetros CPU restante deve caber no orçamento e aparecer nas métricas; o objetivo é removê-la do caminho caro.

### P6 — navegação contínua e limites de memória

1. Substituir o congelamento durante operadores modais por atualização contínua. Reutilizar geometria para gerações novas de câmera, sem cancelar etapas independentes já concluídas.
2. Manter no máximo um quadro em execução e um pedido mais recente. Um quadro em execução pode ser publicado se corresponder a um estado válido recente; limitar sua idade e iniciar imediatamente o último pedido. Isso evita a fome de publicação causada por cancelar tudo em cada evento. Refinamentos de geometria/estilo obsoletos são descartados pela revisão correspondente.
3. Não impor um redraw por passe: submeter dependências curtas no mesmo callback/contexto quando possível. Dividir tarefas CPU grandes e despachos GPU longos em lotes com custo medido. Operações Blender indivisíveis continuam sendo contabilizadas.
4. Pré-aquecer shaders sob demanda, reutilizar arenas/buffers/texturas e separar capacidade de tamanho ativo. Evitar alocações por quadro e garantir liberação ao fechar região, motor ou arquivo.
5. Inicialmente limitar recursos próprios do Croquis a 4 GiB de VRAM e caches CPU a 1 GiB nesta máquina, valores ajustáveis após P0. Contabilizar picos de buffers temporários e duas regiões; o Blender/desktop também usam memória. Limites próprios não equivalem à VRAM total do processo.
6. Liberar caches descartáveis, reciclar recursos e usar lotes menores sob pressão, preservando resolução e efeitos configurados. Se ainda não couber, informar o limite de recursos e manter o último quadro completo válido sem contabilizá-lo como atualização. Resultados parciais não são publicados.

Concluído quando a órbita publicar quadros sem pausa, callback/cancelamento/memória cumprirem os gates e 30 ciclos de resize/ativação/fechamento não acumularem recursos. Testar duas viewports, F12 simultâneo quando suportado e saída do aplicativo.

### P7 — WYSIWYG, qualidade completa e estabilidade temporal

1. Validar as funções de display do RenderEngine com shader compatível e alpha correto. Se forem inadequadas ao pipeline, usar PyOpenColorIO já instalado para gerar shader/LUTs GPU. Usar `ocio_api_probe.py` e `gpu_color_management_smoke.py` como pontos de partida, verificando o estado atual antes de implementar.
2. Comparar Standard e AgX, looks, exposição/gamma, recorte, pixels não quadrados, transparência e composição sobre fundos diferentes. Viewport e F12 comparáveis usam câmera, área de imagem, escala artística e configurações iguais.
3. Fixar a qualidade durante movimento e repouso: mesma resolução configurada, espessura, espaçamento, sementes, cobertura e efeitos. Preservar as resoluções internas próprias do algoritmo de referência; elas não variam com movimento ou carga. Testar linhas finas e hachuras em sequências completas.
4. Publicar somente quadros completos. Medir continuidade e idade dos quadros durante movimento, sem depender de uma fase de refinamento ao parar. A redução da taxa de quadros é registrada como falha de desempenho, sem compensação por perda de qualidade.
5. Medir estabilidade com percursos de câmera reproduzíveis. As sementes atuais dependem dos extremos em pixels; isso pode gerar variação mesmo com port fiel. Propor identidade ancorada à geometria/traço como modo visual versionado, compatível com F12/exportação, se o comportamento atual for inadequado.
6. Avaliar reprojeção/histórico apenas depois de quadros atuais funcionarem: profundidade, identidade, desoclusão, troca de estilo/luz e reset de câmera invalidam o histórico. Distinguir papel preso à tela de traços presos ao objeto. Não usar histórico para esconder falta de atualização geométrica.
7. Validar `bl_write_viewport_depth` com seleção e overlays. Papel/traços decorativos não substituem a profundidade do modelo.

Concluído quando todos os quadros publicados, em movimento e repouso, respeitarem os critérios visuais existentes e os testes temporais passarem. O gate de FPS usa exclusivamente qualidade completa na resolução declarada; qualquer reconstrução temporal deve preservar esse contrato e não substituir a atualização real da cena.

### P8 — rota nativa somente se a medição exigir

Após P1–P6, identificar se o limite restante é trabalho GPU, CPU residual ou submissão/sincronização da API. Se o núcleo já cabe no orçamento, manter a extensão Python/GPU.

| Limite observado | Experimento delimitado | Condição de adoção |
| --- | --- | --- |
| Algoritmo irregular/PRNG CPU ainda domina | Extensão nativa CPU para cálculo puro, ou processo persistente com arrays compartilhados; comparar 1/2/4 workers | Ganho fim a fim com RAM dentro do orçamento, sem acesso worker a `bpy`/contexto GPU; ABI e empacotamento testados. |
| Submissões excessivas ou ausência de indirect/fences limita o frame | Extensão da API Blender ou backend nativo Vulkan com recursos próprios | Prova de recurso compartilhável, ownership, sincronização e publicação sem cópia integral por quadro. |
| Kernel muito mais eficiente em CUDA | Protótipo de um passe caro, com interop CUDA/Vulkan verificada | Ganho incluindo sincronização/transferências/distribuição, superior ao caminho `gpu` e com fallback funcional. |
| Só um efeito em pixels domina | Reduzir bandwidth, filtros separáveis, tiles, formatos mais compactos onde passam nos testes | Mesmo resultado dentro das tolerâncias; comparar erro e tempo de GPU. |

Bibliotecas CuPy/Numba não são uma troca automática de NumPy: introduzem runtime, compilação, memória e fronteira CUDA/Vulkan. Não adotar se os dados precisarem voltar pela RAM a cada passe. RT cores não aceleram automaticamente traços raster; Tensor cores/DLSS não resolvem construção de segmentos. Reavaliar DLSS somente para um pipeline de reconstrução apropriado, com buffers, integração e fidelidade demonstrados.

Python do Blender não é thread-safe. Cálculos desacoplados usam arrays próprios; acesso a Blender e GPU fica no contexto correto. Workers/processos precisam de shutdown, cancelamento e limites de memória; CPU paralela só é ganho se não competir demais com depsgraph e apresentação.

Concluído quando houver comparação A/B de um gargalo real, incluindo integração e custo de manutenção. A ausência de ganho encerra o experimento e mantém o caminho já aprovado.

## Matriz de validação e promoção

- Cenários: pequeno; arquitetura real; 1,7 milhão de triângulos únicos; muitas instâncias; muitos contornos/hachuras; superfícies ambíguas; cenas distantes da origem e pressão de memória.
- Eventos: câmera contínua e saltos; resize; transformação; modificador/deformação; material/imagem/cutout; Sun; cada família de estilo; undo/redo/file-load. Avaliar instâncias com geometria avaliada diferente.
- Fidelidade: referências CPU congeladas continuam intactas. Manter limites existentes de SSIM ≥0,99, MAE ≤2/255 e distância de borda p95 ≤1 px, acrescentando máscaras/IDs, junções, linhas finas, alpha e vetores conforme o passe. Uma métrica global sozinha não aprova perda localizada.
- Temporal: câmera parada produz resultado determinístico; retorno à mesma câmera reproduz o modo completo; capturar sequência com mudanças mínimas e desoclusões para comparar cintilação, rastros e espessura.
- Performance: ao menos 30 edições por categoria, três percursos de 30 s por preset e aquecimento explícito; reportar p50/p95/p99, stalls, idade do quadro, tempo após pausa, bytes, alocações e memória. Comparar mesmo driver/build/resolução/fonte e carga externa registrada.
- Publicação: distinguir evento→publicação do motor, execução GPU e apresentação efetiva da janela. Apenas instrumentação externa apropriada autoriza afirmar latência até monitor/scanout.
- Distribuição: Vulkan principal; OpenGL comparado; pacote instalado em perfil privado e arquivos conferidos. Outros dispositivos e Metal permanecem sem validação até teste físico.
- Gate final: anunciar 30 FPS apenas para presets/cenários que passarem com qualidade completa e resolução configurada em todos os quadros. Falhas permanecem no relatório e não são removidas por média entre presets, redução de qualidade/resolução ou reapresentação de textura velha.

## Ordem de execução e primeiro incremento

Dependências principais: `P0 → P1 → P2/P3 → P4 → P5 → P6 → P7`. A medição de publicação e pequenas correções do escalonador começam em P0; a conclusão de P6 depende do pipeline caber no orçamento. Display/OCIO de P7 pode avançar após P0 sem esperar o porte de todos os traços. P8 é acionado pelo perfil, não por antecipação.

Primeiro incremento executável: baseline atual + geometria local persistente + uma edição de câmera sem recaptura/upload da malha, com comparação integral de imagem. Em seguida, fechar uma fatia depth→mapas→preenchimento residente e o caso de superfícies ambíguas. Só então encadear segmentos e polígonos na GPU. Cada incremento entrega resultado visual completo, diagnóstico dos passes CPU restantes e relatório antes/depois.

Decisão confirmada pelo usuário em 15/11/2026: “Não, manter a qualidade completa em todos os quadros”. A implementação deve buscar os ganhos em residência GPU, paralelismo, reutilização, algoritmos e integração, mantendo a qualidade durante navegação. Se o hardware/API não atingir o alvo, registrar o limite medido e avaliar P8; a decisão não autoriza simplificar o desenho. Mudanças de sementes/identidade visual continuam sendo decisões separadas.

## Fontes e apoio

- Código inspecionado: `scene_geometry.py`, `scene_view.py`, `engine.py`, `core/{drawing,visibility,strokes,hatch}.py`, `rendering/{contracts,preparation}.py` e `rendering/gpu/`.
- [Pesquisa local da API GPU](blender-5.3-gpu-api.md), [limites e testes do motor](../development/gpu-renderer.md), [publicação da viewport](../development/gpu-viewport-0.7.1.md).
- [API RenderEngine 5.3](https://docs.blender.org/api/5.3/bpy.types.RenderEngine.html): integração de viewport e display; validar chamadas na versão instalada.
- [GPUStorageBuf](https://docs.blender.org/api/master/gpu.types.html): leitura sincronizada, também confirmada na docstring local. A página externa é móvel; não substitui os probes do build fixado.
- [Limitações de threads Python no Blender](https://docs.blender.org/api/main/info_gotchas_threading.html): contexto e alternativas para trabalho independente.
- [Nsight Systems: Vulkan tracing](https://docs.nvidia.com/nsight-systems/UserGuide/): eventos CPU, submissões e execução GPU; validar ferramentas/permissões na etapa de instrumentação.
- [DLSS Ray Reconstruction e integração](https://developer.nvidia.com/blog/?p=95492): requisitos de buffers, histórico e integração; não é substituto da migração dos traços.
