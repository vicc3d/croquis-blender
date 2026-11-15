# Croquis GPU: arquitetura e implementação incremental

Status: plano de referência; implementação experimental em andamento. Atualizado em 15/11/2026.
Veja [implementação, uso, testes e pendências](../development/gpu-renderer.md).

## Objetivo e referência

Criar o motor `CROQUIS_GPU`, selecionável como **Croquis**, para viewport renderizada e F12 no Blender 5.3. Preservar os seis estilos e todos os controles visuais atuais. Reaproveitar os algoritmos existentes, acelerar os custos medidos e manter o desenho CPU e as exportações vetoriais funcionando durante a migração.

A referência inicial é o código no commit `e4169f5`. A sessão consultada usa Blender 5.3.0, build `02f0899d78e3`, Python 3.13.13, NumPy 2.3.4, Vulkan e RTX 3060. A API expõe compute e SSBO; a presença dos símbolos não comprova execução correta nem velocidade. Ver [pesquisa da API](blender-5.3-gpu-api.md).

Meta inicial: quadro completo da viewport em até 1 segundo após uma edição, com recursos aquecidos, em 1920 × 1080 e numa cena de aproximadamente 1,7 milhão de triângulos, na máquina de referência. Medir p95, incluindo sincronização da cena, CPU, upload, processamento GPU e apresentação. Inicialização, compilação de shaders, dependências avaliadas pelo Blender e carregamento de arquivos terão números próprios. Registrar também o tempo percebido da ação à apresentação para não esconder custos de depsgraph.

O README menciona aproximadamente 40 segundos nessa escala, mas não há essa cena `.blend` nem um benchmark reproduzível no repositório. Essa informação não é uma medição local. A primeira entrega deve criar a referência de medição; não prometer uma taxa de quadros antes disso. Até 1 segundo por atualização não equivale a navegação a 30/60 FPS.

## Avaliação do plano anterior

| Ponto | Problema | Correção |
| --- | --- | --- |
| Portar todos os algoritmos para shaders | Duplica regras visuais antes de saber onde está o custo; arrisca perder personalidade e vetores. | Manter funções e estruturas do núcleo, substituir passes por contratos verificáveis e promover para GPU conforme perfil. |
| Usar GPU como prova de desempenho | Leituras GPU → CPU podem serializar todo o quadro. | Medir bytes, quantidade de leituras e espera; manter imagens intermediárias na GPU no caminho concluído. |
| Cache genérico de objetos | Instâncias, modificadores, transformações e materiais têm dependências diferentes. | Separar malha avaliada, instância, material, câmera e estado por viewport. |
| Paridade avaliada só na imagem final | Uma média global pode esconder silhuetas ausentes, hachuras erradas ou alpha incorreto. | Comparar passes, máscaras, vetores, regiões e imagem final. |
| Integrar viewport por overlay isolado | Não compartilha automaticamente ciclo de vida, F12 e profundidade do motor. | Usar `RenderEngine.view_update/view_draw/render`; overlays de seleção ficam a cargo do Blender. |
| Atualizar após um debounce longo | Pode atender ao prazo após a pausa e ainda parecer travado durante a manipulação. | Coalescer eventos, priorizar o estado mais recente e medir também latência durante movimentos. |

## O que reaproveitar

| Código atual | Decisão |
| --- | --- |
| `core/presets.py`, `palette.py`, `LineStyle`, `MarkerStyle`, `Composition` | Fonte única de configurações, constantes, paleta e conversão dos presets. Não duplicar defaults ou tintas em GLSL. |
| `scene_view.py`: câmeras, materiais, cutouts, classificação de arestas | Reutilizar as regras e extrair leitura incremental. Preservar casos de planos com alpha e objetos voltados à câmera. |
| `strokes.py`: sementes, junções, simplificação, centro e contorno do traço | Reutilizar primeiro em CPU, sobre segmentos visíveis compactos. Esse código produz o aspecto manual e os polígonos dos exportadores. |
| `compose.py`, `hatch.py` | Reutilizar inicialmente construção, chão, recorte e geração de traços. Migrar operações sobre mapas de pixels quando o perfil justificar. |
| `paper.py`, `_noise`, sementes NumPy/Python | Gerar os mesmos campos aleatórios e papéis em CPU, armazenar em cache e enviar como texturas. Não substituir PRNG por ruído novo em shader. |
| `drawing.View`, `shade_maps`, `fill_layer`, `Layers` | Extrair pontos de preparação/materialização; conservar funções CPU como referência executável e retorno `Layers` para exportar. |
| `visibility.py`, `shadow.py`, `raster.py`, fórmulas de marcador/aquarela/tinta | Referências numéricas dos passes acelerados. Portar as operações caras preservando suas convenções. |
| `ops.py`, `styles.py`, `props.py`, `ui.py`, `i18n.py`, `vector.py` | Adaptar integração e acrescentar controles mínimos; manter estilos salvos, identificadores/ordem dos enums, PNG/SVG/PDF e traduções. |

O objetivo é reutilização sem manter o raster CPU de milhões de pixels no caminho interativo final. GPU fará rasterização, mapas e composição; CPU continuará responsável por leitura Blender e pelos algoritmos de traços que couberem no orçamento. Uma rotina só muda de implementação depois de haver teste diferencial para ela.

## Estrutura e interfaces

Três módulos concentram a mudança: `scene_view.py` faz a captura incremental; um novo pacote `rendering/` coordena sessões e adaptadores CPU/GPU; `engine.py` integra o Blender. Shaders e detalhes de recursos ficam privados em `rendering/gpu/`. O núcleo `core/` continua independente do contexto GPU.

Desacoplar os imports Blender do inicializador do pacote: importar módulos de integração durante `register()`, mantendo registro e desregistro simétricos. Isso permite importar `croquis_blender.core` em CPython com NumPy sem simular `bpy`. Resolver `paper.IMAGE_READER` e caches de resultado globais por dependências/estado de sessão; conservar um wrapper compatível para chamadas existentes.

Contratos internos mínimos, sem framework de plugins ou grafo genérico:

| Contrato | Conteúdo e responsabilidade |
| --- | --- |
| `SceneSnapshot` | Malhas avaliadas em coordenadas locais, índices de triângulo/face/material, adjacência de arestas, instâncias e transformações, tabela de materiais/luz e revisões. Arrays próprios, sem referências RNA em trabalho CPU desacoplado. |
| `RenderRequest` | Câmera/projeção, configurações limpas pelos presets, tamanho final e tamanho do buffer, transparência, geração e finalidade: viewport, final ou diagnóstico. |
| `RenderSession.update(snapshot, changes)` | Atualiza recursos invalidados. Sessões GPU vinculadas ao contexto; dados CPU imutáveis podem ser compartilhados. |
| `RenderSession.render(request)` | Executa dependências necessárias e retorna `RenderFrame` com geração, saída, medições e identificação dos passes implementados em CPU/GPU. |
| `RenderFrame` | Textura residente para viewport ou resultado CPU; materialização de `Layers` somente quando solicitada para exportação/diagnóstico. Nenhuma conversão automática de textura para NumPy ao desenhar. |
| `RenderSession.close()` | Libera explicitamente os recursos do contexto. Chamada idempotente ao desativar motor, fechar área, carregar arquivo e desregistrar extensão. |

Dois adaptadores reais justificam essa interface: `CpuRenderer`, envolvendo o núcleo existente, e `GpuRenderer`, inicialmente híbrido. Não adicionar uma interface pública para cada operação pequena. Pontos internos de comparação entre passes pertencem ao diagnóstico e aos testes.

Manter as assinaturas públicas atuais de `ops.draw`, `drawing.render`, `Layers` e exportação por wrappers. F12 usa a câmera e resolução do render; a viewport usa as matrizes da própria região, inclusive enquadramento de câmera. `source` continua valendo para o botão existente. O passe Combined é o contrato de saída inicial do novo motor; bake, AOVs genéricos e shading completo de materiais não são requisitos desta entrega.

## Pipeline proposta

1. **Captura e preparação:** reutilizar `foreach_get`, materiais, paleta e cutouts. Guardar topologia/adjacência por malha avaliada; guardar transformações e seleção de material por instância. A conversão para os arrays de triângulos mundiais existentes é feita apenas pelo adaptador CPU ou quando uma rotina reutilizada precisar deles.
2. **Profundidade e identificação:** rasterizar malhas indexadas em framebuffer com depth e identificador inteiro da superfície. Manter um valor de proximidade compatível com o `q` atual para visibilidade e sombras; não comparar depth de hardware diretamente com `1/w`. Tratar explicitamente perspectiva, ortográfica, clipping, origem dos pixels e empate de superfícies. Após validação, publicar a profundidade geométrica com `bl_write_viewport_depth` de 5.3 para overlays, evitando outro passe interno do Blender; o papel e os traços não alteram essa profundidade.
3. **Visibilidade:** reproduzir seleção de arestas duras/silhueta, clipping da moldura, mínimo 3 × 3, tolerâncias, preenchimento de pequenas lacunas e classificação de contorno de `visibility.py`. Compute gera segmentos visíveis; compactação por prefix-sum preserva a ordem original, sem depender de ordem de atomic append. Reutilizar `merge_collinear`, `simplify` e `strokes_for` na CPU inicialmente.
4. **Luz e mapas:** acelerar mapas de sombra e amostragem, preservando `MAP_SIZE=1024`, quatro amostras, bias, sombras no chão, iluminação em classes e agrupamento de planos. Reutilizar em CPU as tabelas pequenas; migrar reduções sobre pixels. Luz clássica depende da câmera; luz Sun depende da cena.
5. **Preenchimentos e acabamento:** portar as fórmulas de marcador, aquarela, contraste, blur, deslocamento e fade para compute/fullscreen passes. Reutilizar texturas determinísticas de ruído e papel, mantendo ordem das camadas, arredondamento de parâmetros e comportamento das bordas do blur.
6. **Traços e hachuras:** CPU gera os mesmos polígonos; GPU rasteriza e compõe. Para polígonos arbitrários, implementar cobertura even-odd com as quatro sublinhas atuais em compute, por tiles e com candidatos em ordem. Não presumir que um triangle fan equivale à cobertura atual. Limitar capacidade por lote sem descartar traços; overflow divide o trabalho e aparece no relatório. Depois, acelerar recorte de hachuras na GPU e transferir apenas os segmentos necessários ao gerador compartilhado.
7. **Saída:** textura final permanece na GPU para viewport; F12 faz leitura apenas da imagem concluída e publica Combined. O botão CPU continua produzindo `Layers`; SVG/PDF continuam exportando polígonos reais. Uma migração futura da exportação para o caminho GPU requer materializar os mesmos dados e passar seus testes, não vetorizar uma captura de tela.

No primeiro corte GPU, uma leitura de mapas para executar funções CPU existentes é aceitável como etapa de migração, identificada como tal. A conclusão da entrega exige retirar leituras integrais de mapas por quadro do caminho interativo, conservando apenas as transferências compactas de geometria que forem medidas e aprovadas no orçamento.

Todos os dispatches usam limites consultados no dispositivo. Não pressupor indirect draw, readback assíncrono ou fences públicos. Escritas SSBO ficam em compute; consumidores vertex/fragment leem esses buffers. A viabilidade das transições compute → compute, compute → textura e compute → desenho deve passar pelos testes M0 no backend real. Quando a contagem não estiver na CPU, usar lotes de capacidade conhecida e descartar slots inativos no shader; verificar saturação. As limitações estão detalhadas na pesquisa da API.

## Invariantes visuais que não podem se perder

- `MAX_BUFFER_WIDTH=2000`, amostragem por centro do pixel, coordenadas Y para baixo no núcleo e escala por `REFERENCE_HEIGHT=1000` continuam sendo parte do visual. Alterar esses parâmetros é uma mudança visual explícita, não uma otimização invisível.
- Classificação dura depende do ângulo entre normais mundiais. Escala não uniforme pode mudar a classificação: cachear adjacência local não significa cachear permanentemente o resultado dessa classificação. Tratar escala negativa e transformações degeneradas.
- Planos são agrupados hoje por normal voltada para o observador e distância arredondadas. Não trocar silenciosamente por material, objeto ou face. A mudança de câmera pode afetar esse agrupamento e os ângulos; os IDs entram em hashes e no jitter de marcador.
- Sementes de traço dependem dos extremos em pixels; ordem e coordenadas dos segmentos importam. Preservar esse comportamento na primeira versão. Eliminar a variação ao mover a câmera exigiria uma alteração visual posterior; cenas paradas devem ser determinísticas desde já.
- Preservar arredondamento de empates NumPy com operação equivalente a `roundEven`, floor de valores negativos, shifts/máscaras dos hashes e ordem das reduções. GPU usa float32 e IDs inteiros com layout explícito; não converter todos os arrays CPU float64 indiscriminadamente nem depender de float64 disponível no dispositivo. Diferenças de precisão passam pelos testes de cada fórmula antes da promoção.
- Operações de cor do núcleo usam valores nominais sRGB/0–255, e multiplicações são parte do estilo. Não convertê-las para iluminação fisicamente linear durante a migração. Converter apenas na interface de imagem/RenderResult, declarando sRGB, scene-linear e alpha reto/premultiplicado em cada saída.
- Combined recebe scene-linear; a apresentação usa uma única transformação de display. A referência principal de imagem será nominal sRGB sob Standard neutro; testes de AgX comparam CPU e GPU submetidos à mesma transformação. Registrar também o comportamento visual do editor atual, para detectar dupla conversão sem corrigir silenciosamente o caminho legado ou mudar preferências de cor do usuário.
- `Layers.film_rgba/rgba` define transparência, tinta, opacidade do modelo e papel sob o modelo. Testar composição sobre branco, preto e cor; alpha zero não deve contaminar bordas.

## Cache, invalidação e ciclo de vida

Usar revisões locais por sessão e notificações de depsgraph/RNA; nunca hash de todos os vértices em todo redraw. Na primeira sincronização e em adição/remoção de objetos, reconciliar a lista de instâncias. Mudanças de frame, undo/redo e recarga invalidam referências avaliadas. Atualizações desconhecidas provocam uma reconstrução conservadora e verificável.

| Mudança | Recalcular | Reutilizar quando válido |
| --- | --- | --- |
| Câmera ou resize | Projeção, visibilidade, orientação/estatísticas dos planos, composição e saída; sombra se a luz clássica mudou. | Upload de malhas, materiais, papel no mesmo tamanho, sombra Sun independente da câmera. |
| Transformação de instância | Matriz, bounds, normais/classificação dependentes da transformação e passes afetados. | Topologia e buffers locais se a geometria avaliada não mudou. |
| Geometria/modificador/deformação | Apenas ativos avaliados afetados, adjacência se topologia mudou, visibilidade e sombras. | Malhas e instâncias não afetadas. |
| Material/imagem | Cores/tom e preenchimentos; se alpha/cutout mudou, geometria filtrada e visibilidade também. | Topologia sem mudança e passes independentes. |
| Sun | Sombreamento, sombra, preenchimento/hachura. | Geometria e visibilidade da câmera. |
| Peso/mão/traço | Polígonos, cobertura e composição. | Profundidade e sombra. |
| Papel/opacidade | Papel e composição; papel sob modelo se aplicável. | Geometria, profundidade e sombra. |

Material com textura alterada sem mudar nome ou dimensões deve invalidar `_image_avg`. Edição/pintura, reload e troca de fonte têm testes próprios. Revisão da imagem vem de atualizações observáveis e dos caminhos de edição suportados; um comando de reconstrução forçada cobre eventos perdidos. Cada cena, view layer, viewport e finalidade de render terá identidade própria; textura e framebuffer não atravessam contextos indiscriminadamente.

Coalescer edições por geração e publicar somente o resultado da geração mais recente. Usar debounce inicial de até 50 ms, sem fila de quadros antigos, e no máximo um processamento por sessão. Desenhar novamente a textura pronta não dispara recaptura. Manter o último quadro completo com estado de atualização enquanto o próximo é preparado; nenhum quadro parcial desliga efeitos para aparentar velocidade.

Orquestrar lotes e checkpoints entre callbacks; orçamento inicial de 8 ms de trabalho CPU por avanço, medido, com operações grandes divididas por ativo ou lote. Não executar o pipeline CPU inteiro dentro de `view_draw`. Esse callback avança trabalho GPU que exige contexto e apresenta a textura; preparação e invalidação ficam no fluxo de atualização. Medir qualquer estágio indivisível que exceda o orçamento e subdividi-lo antes de aprovar interatividade. Extração Blender e operações GPU usam os contextos apropriados; não introduzir threads Python que leem `bpy` ou executam GPU arbitrariamente. A eventual concorrência de cálculo puro é uma otimização posterior, condicionada ao perfil.

Recursos têm dono e orçamento contabilizado: arrays indexados locais evitam duplicação por instância; framebuffers reaproveitam alocações no mesmo tamanho; papel/ruído usam LRU com limite inicial de 256 MiB. Registrar bytes próprios e consultar limites de textura/dispatch. Falta de memória não reduz técnicas silenciosamente: liberar caches descartáveis, tentar lotes menores e reportar erro se a saída completa não couber.

Em falha GPU, cancelar o trabalho, manter mensagem de diagnóstico e permitir o comando CPU explícito. Evitar iniciar um render CPU de dezenas de segundos no callback da viewport. Ao trocar o motor, carregar arquivo ou fechar áreas, cancelar a geração, liberar no contexto correto e limpar assinaturas/timers. F12 usa recursos próprios e suporta cancelamento entre passes/lotes.

## Sequência de entregas e condições de avanço

| Etapa | Entrega vertical | Condição para concluir |
| --- | --- | --- |
| M0 — referências e viabilidade | Runner de testes, fixtures determinísticas, imagens/passes CPU congelados, medição completa e smoke GPU em processo separado. | Testes existentes passam em 5.3; SSBO/compute/raster/sincronização e publicação mínima de Combined executam de fato; ambiente e artefatos registrados. |
| M1 — núcleo reutilizável | Imports sem `bpy`, captura e recursos injetados, sessões CPU e cache incremental. | Mesmo resultado CPU antes/depois e cache incremental equivalente à reconstrução completa em toda edição testada. |
| M2 — profundidade e primeiro motor | Motor viewport/F12 de ponta a ponta, GPU para depth/ID; restante compartilhado CPU. | Perspectiva/ortográfica/clipping/cor/alpha corretos; diagnóstico identifica custo de readback. Motor permanece opt-in em desenvolvimento. |
| M3 — linhas e composição | Compute de visibilidade, reutilização do gerador de polígonos, cobertura GPU. | Testes de junções, contornos, overshoot, even-odd, blend e determinismo passam; estilo Ink completo disponível. |
| M4 — luz e técnicas | Sombras, planos, marcador, aquarela, contraste e hachura; redução de readbacks. | Todos os seis estilos e controles passam nos comparadores por passe e fim a fim, sem desligar efeitos. |
| M5 — desempenho e distribuição | Otimização guiada por perfil, cache/recursos robustos, ZIP e compatibilidade. | Gate de performance Vulkan, suíte OpenGL, testes de ciclo de vida/F12/exportação e instalação do ZIP aprovado. |

Cada etapa termina com uma funcionalidade executável, testes e medições. Criar o harness antes de refatorar o núcleo e integrar `RenderEngine` cedo, para descobrir problemas de contexto e display antes de portar todos os efeitos. Não fundir uma otimização e uma mudança intencional de aparência na mesma entrega.

O manifesto passa a exigir Blender 5.3 ao publicar o novo motor. Registro mantém os nomes dos controles existentes e não troca automaticamente o motor ao abrir um arquivo. Materiais continuam sendo interpretados pelas regras simplificadas de Croquis; o aspecto de Eevee aqui é o processamento raster/compute e a interação, sem promessa de equivalência aos recursos físicos de Eevee. OpenGL é o segundo backend obrigatório; Metal depende de máquina e execução reais e não será declarado validado sem isso.

## Trabalho imediato

O runner, referências CPU, motor viewport/F12 e passes GPU já existem e têm
execuções físicas Vulkan/OpenGL. Veja os [resultados locais e limites](../development/gpu-validation-2026-11-15.md).
O próximo gargalo é a atualização de instâncias/geometria e a geração CPU de
muitos traços. Concluir a preparação incremental e a integração de display,
ampliar as fixtures e medir evento→apresentação antes de promover M4/M5.
O plano acima permanece o critério; disponibilidade do motor experimental
não equivale à conclusão de todas as etapas.
