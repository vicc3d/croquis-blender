# Croquis GPU: pipeline automatizada de validação

Status: especificação para implementação, complementar à [arquitetura](croquis-gpu-renderer.md). Nenhuma suíte nova foi implementada ou executada ao escrever este documento.

## Situação atual e finalidade

Existem dois scripts Blender: `tests/check_draw.py` cria uma cena, verifica três estilos, exportação, transparência, presets e cutouts; `tests/check_i18n.py` cobre traduções. São pontos de partida úteis, mas não há workflows de CI, imagens de referência, comparação entre passes ou benchmark com GPU real. Os testes atuais avaliam principalmente existência/quantidade de tinta e cor, não a equivalência visual completa.

O tempo de `ops.draw()` começa depois da obtenção da câmera e termina antes de `to_image()`. Assim, não inclui `Layers.pixels/rgba`, rasterização final dos traços, cópias e apresentação. O novo runner deve reportar o tempo completo e suas partes.

Validar quatro propriedades independentes: preservar o visual; atualizar cache corretamente; executar os shaders reais; e atingir a latência desejada. Um resultado visual correto via fallback CPU não pode aprovar o gate GPU.

## Organização e comandos a implementar

Criar um único entrypoint `tools/check.py`, executado por Python 3.13, que inicia subprocessos isolados do Blender e agrega JSON/JUnit e um relatório HTML estático. Usar `pytest` para o núcleo numérico; Pillow e scikit-image para leitura e métricas no ambiente de desenvolvimento, sem empacotá-los na extensão. Fixar NumPy 2.3.4, a versão embarcada observada no Blender de referência; fixar as demais dependências no primeiro commit do harness.

Interface planejada:

```powershell
python tools/check.py --blender "C:/caminho/blender.exe" --suite core
python tools/check.py --blender "C:/caminho/blender.exe" --suite blender
python tools/check.py --blender "C:/caminho/blender.exe" --suite gpu --backend vulkan
python tools/check.py --blender "C:/caminho/blender.exe" --suite visual --backend vulkan
python tools/check.py --blender "C:/caminho/blender.exe" --suite viewport --backend vulkan
python tools/check.py --blender "C:/caminho/blender.exe" --suite performance --backend vulkan
python tools/check.py --blender "C:/caminho/blender.exe" --suite package
```

Esses comandos descrevem a interface futura; `tools/check.py` ainda não existe. `--suite visual` usa o mesmo comparador para CPU/GPU e pode receber um caso específico por `--case`. A suíte `viewport` inicia uma segunda instância com janela e driver físico, sem usar a cena de trabalho do usuário. As demais usam `--background --factory-startup --python-exit-code 1`, inicializando `gpu.init()` quando necessário. O runner transmite a seleção de backend suportada pelo binário e confirma o backend efetivo no relatório; fallback para outro backend reprova o teste solicitado.

Separar em `tests/core`, `tests/blender`, `tests/gpu`, `tests/visual` e `tests/performance`, com geradores comuns em `tests/fixtures`. Guardar imagens pequenas e metadados de referência em `tests/baselines`; artefatos de execução em `build/checks/<run-id>/`, aproveitando o diretório ignorado existente. Excluir testes, caches e relatórios do ZIP de distribuição.

## Fixtures determinísticas

Extrair a montagem de cena de `check_draw.py` para geradores compartilhados, sem enfraquecer suas verificações. Adaptar a casa/pergolado de `tools/thumbnails.py` como outra fixture, sem executar o script original que escreve thumbnails no pacote. Cada fixture tem versão, semente, parâmetros e hash, e recria sua cena em perfil temporário separado.

| Fixture | Casos cobertos |
| --- | --- |
| Primitivas/oclusão | Cubo pintado, cilindro, piso, Sun, arestas ocultas, silhueta, loose edges, quinas e união colinear. |
| Casa/pergolado | Detalhe fino, múltiplos materiais, sombras estreitas, construção e chão; seis presets. |
| Projeção/extremos | Perspectiva, ortográfica, shift/lentes, aspect não quadrado, near plane, triângulos fora da moldura, degenerados, vista vazia e cena sem câmera. |
| Instâncias/modificadores | Malha compartilhada, instância de coleção, geometria avaliada diferente, escala não uniforme/negativa, edição de vértice/topologia e deformação. |
| Materiais/imagens | Base Color, imagem média, imagem alterada com mesmas dimensões, reload, alpha/cutout e constraints de orientação à câmera. |
| Papel/alpha | Todos os papéis, papel custom pequeno/grande, Film Transparent e opacidade 0/50/100, linha com peso zero. |
| Polígonos 2D | Traços finos, curvos, sobrepostos, côncavos e autointerseções; bordas da imagem e even-odd. |
| Escala | Aproximadamente 100 mil e 1,7 milhão de triângulos; uma cena com muita geometria única e outra com muitas instâncias. |

Resoluções: 512 × 320 para regressão rápida; 1600 × 1000 para os seis estilos com referência visual; 1920 × 1080 para performance; 3600 pixels de largura e um caso 12000 × 750 para estresse de buffers, limites e exportação. Executar o produto cartesiano só de um subconjunto crítico; usar casos dirigidos para demais recursos. F12 tem sua resolução própria; não confundir a largura do painel com `scene.render.resolution_*`.

As cenas sintéticas de escala terão contagem de geometria avaliada publicada no relatório. Não substituir 1,7 milhão de triângulos únicos por poucas malhas instanciadas e apresentar a medição como equivalente. A cena real mencionada no README, se obtida futuramente, entra como benchmark adicional com checksum e licença; sua ausência não bloqueia a criação das fixtures sintéticas.

## Referências e comparadores

M0 captura CPU do código anterior à refatoração, com build Blender/NumPy fixados. Guardar PNG nominal sRGB, alpha separado, amostras de arrays `.npz` sem perda, listas/contagens de traços e metadados. A referência congelada detecta mudanças no núcleo; CPU da mesma revisão contra GPU detecta divergência entre adaptadores. Os dois testes são necessários para que uma regressão compartilhada não aprove ambos.

| Comparação | Critério inicial de aprovação |
| --- | --- |
| Refatoração CPU sem mudança de algoritmo | Arrays/traços e pixels exatamente iguais no ambiente fixado. Tolerância numérica só se a operação tiver justificativa explícita e teste correspondente. |
| Depth/ID | Mesma cobertura/ID fora de uma faixa de 1 pixel das descontinuidades; IDs diferentes só equivalem se pertencem ao mesmo plano/material. Nas superfícies regulares, erro relativo de `q` ≤ 1e-4, com absoluto ≤ 1e-6 perto de zero. Empates e bordas têm casos próprios. |
| Máscara de modelo/sombra | IoU ≥ 0,995 no modelo e ≥ 0,98 na sombra; detalhes finos e tiras do pergolado também têm verificações locais de existência/largura. |
| Segmentos/traços antes do raster | Mesma ordem/seed quando a entrada é a mesma; endpoints GPU a até 1 pixel da referência, com correspondência por origem da aresta e ordem dos runs, não por quantidade apenas. |
| Raster de polígonos idênticos | Erro médio de cobertura ≤ 1/255; máximo ≤ 2/255, incluindo autointerseções e sobreposição. Composição deve respeitar a ordem original. |
| Imagem completa CPU/GPU | SSIM ≥ 0,99; erro absoluto médio RGB ≤ 2/255; distância de borda p95 ≤ 1 pixel na máscara de tinta. Todas as métricas passam, incluindo recortes do modelo, sombra e detalhe, para que papel vazio não domine o resultado. |
| Alpha/composição | Erro médio alpha ≤ 1/255; máximo ≤ 2/255 fora das bordas; transparência exata fora do desenho e opacidade correta no interior do modelo. Composições sobre três fundos passam pelos comparadores RGB. |
| Mesmo estado sem edições | Repetir resultado CPU/GPU determinístico no mesmo backend/build; entre drivers/backends usar tolerâncias declaradas, não igualdade binária universal. |

Os limites são gates iniciais escolhidos para o projeto, não resultados já alcançados. Salvar valores brutos, máscaras e regiões em todo caso; não ocultar divergências com blur adicional, dilatação arbitrária ou exclusão de áreas discrepantes. Reduzir uma tolerância é permitido com evidência; aumentá-la exige registrar a alteração visual e revisar o diff. Um gate quantitativo é necessário, mas a primeira promoção de cada estilo também passa por revisão humana lado a lado.

Baselines não são regravados durante teste comum. Criar comando dedicado de atualização com commit de origem, motivo e imagens antes/depois, usado apenas para mudanças visuais explicitamente aceitas. Cache, build e driver não atualizam a referência automaticamente.

## Suítes e gates

| Suíte | O que executa de verdade | Falhas que deve detectar |
| --- | --- | --- |
| `core` | Funções reais NumPy de presets, paleta, joins/simplificação, strokes, máscaras, filtros, transparência e vetores, sem importar `bpy`. | Perda de quinas, overshoot errado, enum/preset incompatível, mudança de sementes, erro em even-odd e blend. |
| `blender` | Scripts existentes, extração real por depsgraph e fixture, salvar/reabrir `.blend`, undo/redo, frames e estilos em perfil isolado. | Instâncias ausentes, dados avaliados velhos, cache de imagens desatualizado, registro/desregistro ou i18n quebrados. |
| `gpu` | Compilar e executar shaders; upload → compute → compute → read; compute → raster; depth/attachments inteiros; layouts/alinhamento; formatos e limites. | Shader que só compila, sincronização incorreta, layout `std430` errado, overflow, contagem inválida e backend diferente do solicitado. |
| `visual` | CPU congelada e CPU/GPU atuais nas mesmas entradas, com saída por passe e imagem completa. | Regressão compartilhada, técnica reduzida, sombra faltante, traço perdido, alpha ou transformação de cor incorretos. |
| `viewport` | Instância com janela: ativar motor, renderizar, alterar câmera/objeto/material/preset, editar malha, resize, duas viewports, troca de cena e fechamento. | Resultado velho publicado, bloqueio da UI, buffers entre contextos, erro de redraw/overlays, recursos pendentes. |
| `performance` | Eventos reproduzíveis e render real, com inspeção do caminho executado e confirmação de conclusão GPU. | Gate aprovado via CPU ou mera submissão assíncrona, cache que não atualiza, muitas transferências e regressão de latência. |
| `package` | Build atual com `tools/build.py`, validação de extensão, instalação em perfil temporário, registro, F12 e saída CPU/exportadores. | Shader não incluído no ZIP, import quebrado, dependência dev empacotada, instalação incompatível com 5.3. |

Testes de cache aplicam uma alteração e comparam o resultado incremental à reconstrução completa, verificando também bytes reenviados/passes executados. Cobrir ausência de câmera/Sun/geometria, ocultação por view layer/viewport/render, cutout mudando por material, alteração de imagem sem troca de nome, exclusão/recriação de objeto, render de frame e load/undo/redo. Não usar mocks de GPU para aprovar paridade ou performance. Testar cancelamento entre lotes, overflow sem perda de segmentos e falha de alocação; a publicação nunca pode vir de uma geração superada.

F12 deve passar por chamada real do motor, verificar dimensões/Combined/alpha, cancelamento e comparação da saída com render offscreen do mesmo pedido. Na viewport, verificar seleção/gizmos e o depth publicado pelo motor na frente e atrás de objetos, além da restauração do estado GPU após cada desenho. Render background usa `gpu.init()` ou o contexto fornecido pelo `RenderEngine`, conforme o caminho testado. Uma falha de GPU/contexto é reportada como falha de infraestrutura, não convertida em resultado aprovado.

Para lifecycle, repetir 30 ciclos de ativar/trocar motor, resize e fechar sessão. Contadores de recursos próprios, handlers e timers voltam ao estado inicial; bytes alocados pelo Croquis voltam a zero após `close`. Observar RSS/VRAM do processo separadamente, pois caches do driver/Blender podem permanecer. Falhas GPU injetadas devem liberar recursos e preservar a possibilidade de usar o operador CPU explícito.

## Medição de desempenho

Registrar em cada execução: commit, build Blender, versão Python/NumPy, sistema, GPU, driver, backend solicitado/efetivo, resolução final/interna, semente/cena/hash, triângulos avaliados, arestas/segmentos/traços, cache hits, passes CPU/GPU, bytes de upload/readback e contagem de recursos. Anotar captura, preparação, visibilidade, sombra, pintura, traços, composição, publicação e tempo total.

Separar três experiências: primeiro quadro frio; redraw sem alterações; e atualização aquecida após edição. Para esta última, 5 aquecimentos e 30 edições reproduzíveis por cenário: câmera, transformação de um objeto, material, estilo e geometria. Apresentar mediana, p95 e máximo, incluindo debounce. Geometria/topologia com reconstrução extensa tem tempo próprio e continua publicada mesmo se não atender à meta inicial.

Gate inicial obrigatório: p95 ≤ 1000 ms para quadro completo aquecido em câmera, transformação sem alteração de malha avaliada, material e ajustes de estilo na fixture de 1,7 milhão de triângulos em 1920 × 1080, seis presets, Vulkan/RTX 3060. CPU/GPU devem atender à paridade visual durante a medição; sem reduzir resolução interna além da regra atual ou desligar aquarela/sombras/hachura. Mudanças extensas de topologia e compilação fria são medidas e tratadas como metas posteriores, sem serem apresentadas como resultados aquecidos.

Um temporizador ao redor de `dispatch()` mede submissão CPU, não GPU completa. Nos benchmarks de conclusão, sincronizar explicitamente por leitura de um resultado final conhecido e contabilizar essa leitura; reportar o custo dela. Na janela, registrar evento/geração, publicação e verificação do quadro final, além do tempo separado de avaliação do Blender. Sem timestamp GPU público confirmado, não rotular intervalos CPU como duração exclusiva de shader.

Na comparação de regressão aquecida, reprovar degradação superior a 15% e 10 ms na mediana contra referência da mesma máquina/build/backend. Uma falha pode ser reexecutada uma vez para classificar ruído; preservar ambas as amostras e reprovar se persistir. Performance não depende de tempos de runner compartilhado sem GPU física. A redução de chamadas/readbacks é resultado observável, não substituto do tempo fim a fim.

## Integração contínua e iteração

1. **Todo PR:** runner hospedado executa `core`, extração/registro CPU em Blender fixado, testes existentes e build/validação do ZIP. Publica JUnit e logs, sem exigir GPU para esta faixa.
2. **Alteração do motor ou shader:** runner dedicado Windows com GPU física executa smoke, passes e regressão visual Vulkan; mantém identidade do hardware e não aceita aprovação por skip ou fallback. Se o runner não estiver disponível, o gate fica pendente.
3. **Antes de integrar uma etapa M2–M5:** executar no runner dedicado visual + viewport + F12 + performance Vulkan. Usar runner controlado para código confiável; alterações externas não executam automaticamente na máquina pessoal.
4. **Rotina noturna e candidata a versão:** repetir Vulkan e OpenGL, ciclo de vida, formatos, resoluções altas, muitas instâncias/geometria única e benchmark completo. OpenGL tem gates de correção; a meta de latência inicial é explicitamente da configuração Vulkan de referência.
5. **Distribuição:** exigir checks funcionais/visuais/GPU, paridade dos seis estilos, instalação do ZIP e medição dentro da meta. Publicar tabela de compatibilidade efetivamente testada; Metal só entra com execução real.

O runner de cada suíte tem timeout por processo, encerra a árvore de subprocessos em falha e registra stdout/stderr/exit code. Configuração Blender e pasta de estilos são temporárias. Cada caso deixa PNG esperado/obtido/diff amplificado, overlays de máscara/borda, arrays relevantes, JSON de métricas e manifesto de ambiente; o HTML liga falha ao caso e ao passe. Retenção inicial dos artefatos: 14 dias; as referências aceitas ficam versionadas.

O ciclo de trabalho por alteração será: escolher um gargalo medido → adicionar/confirmar caso que o caracteriza → mudar um passe → executar o caso e seu contrato CPU/GPU → executar a faixa de regressão correspondente → comparar latência e aprovar o diff. Uma alteração de baseline e uma otimização de performance ficam em entregas diferentes. Esse processo cria uma base para iterar sem transformar cada ajuste em uma revalidação manual completa.

## Primeiro incremento executável: M0

1. Introduzir o runner, isolamento de perfil/estilos, timeouts, manifesto de ambiente e geração de artefatos; integrar os dois scripts existentes antes de mudar sua implementação.
2. Extrair a fixture mínima sem alterar o renderizador; capturar as referências do commit `e4169f5` usando o build fixado, incluindo tempo completo até obtenção dos pixels. Amostrar passes CPU de entradas simples e guardar os arquivos de referência com origem explícita.
3. Adicionar um teste independente de compute/SSBO com dados de resultado conhecido, um passe raster de depth/ID e um motor mínimo que publique Combined. Repetir dispatches encadeados e leitura em shader de desenho para detectar problemas de sincronização.
4. Conectar checks hospedados de CPU/pacote e um job GPU dedicado. O gate GPU permanece pendente até haver execução física; nenhum workflow de teste declara o renderer pronto nesta etapa.
5. Gerar o primeiro relatório HTML com CPU, GPU smoke e tempos frios/quentes. A partir dessa evidência, M1 pode refatorar o núcleo e M2 substituir profundidade, sem atualizar silenciosamente as referências.
