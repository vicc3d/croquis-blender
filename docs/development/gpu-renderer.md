# Desenvolvimento dos modos de processamento do Croquis

Implementação para Blender 5.3.0. O plano revisado está em
[croquis-realtime-current-code-2026-11-16.md](../plans/croquis-realtime-current-code-2026-11-16.md);
os gates e limites abaixo distinguem o que já executa do que ainda precisa de
validação.

## Usar

Escolha **Croquis** no seletor nativo de renderizador em Render Properties.
Os controles aparecem em **Scene Properties → Croquis** somente enquanto esse
motor estiver ativo. **CPU** usa o renderer de referência; **CPU + GPU** usa o
renderer híbrido atual; **GPU** está marcado como indisponível enquanto houver
passes de desenho que ainda dependem de CPU. A viewport **Rendered**, F12,
**Draw the view** e as exportações usam a escolha da cena. Veja a
[localização do painel e a validação](render-settings-parity.md).

Use 0.7.1 ou posterior para testar a viewport: 0.7.0 podia parar no primeiro
passe quando não havia interação e também iniciava Croquis em Material Preview.
A correção e as medições estão em
[viewport 0.7.1](gpu-viewport-0.7.1.md). Material Preview usa o Eevee nativo;
o desenho Croquis fica em Rendered.

A viewport aplica o display/view/look OCIO da cena com exposição, gamma e
curvas RGB, mantendo Standard neutro sem mudança no caminho de saída. Looks que
produzem várias LUTs são combinados numa LUT 3D de GPU, para suportar OpenGL e
Vulkan. A validação diferencial compara Standard, AgX, AgX Medium High Contrast,
exposição/gamma, alpha e uma curva RGB customizada contra o processador OCIO CPU
do Blender 5.3. Balanço de branco ainda não é aplicado pelo apresentador. O F12
continua publicando Combined scene-linear com alpha premultiplicado para o
pipeline de cor do Blender.

## Estrutura para iterar

- `core/`: referência visual, presets, sementes, geração de traços e vetores.
  `drawing.render()` drena o mesmo `render_steps()` usado pelo motor GPU.
- `scene_view.py`: captura Blender e cache de geometria avaliada por geração.
  Eventos de depsgraph, load e undo/redo invalidam arrays próprios.
- `rendering/preparation.py`: planos com a mesma ordenação do `np.unique`,
  normais e chão por geração; papel e ruído determinísticos em cache limitado.
- `rendering/gpu/`: profundidade/IDs, visibilidade, sombras, preenchimento,
  raster dos polígonos e composição. O resultado da composição fica na GPU.
- `engine.py`: sessões independentes por região/F12, avanço entre passes,
  descarte de gerações antigas e liberação independente do wrapper RNA.

Na RTX 3060/Vulkan, FP64 prepara os coeficientes de profundidade em compute.
Quando a compilação FP64 não é suportada, a preparação de projeção usa a
referência CPU e a rasterização continua na GPU. O diagnóstico identifica o
caminho e o motivo; não substitui um render GPU por uma imagem CPU silenciosa.
`gpu.init()` é chamado apenas em background: contextos com janela são do Blender.

Depth e sombra podem desenhar malhas `MESH` avaliadas a partir de posições e
índices locais residentes, aplicando a matriz de cada objeto por instância. A
chave do asset local inclui a geometria avaliada e os recortes, sem incluir a
matriz; uma transformação não reenvia os vértices. Os coeficientes de
profundidade têm um buffer de trabalho próprio por instância. O relatório
separa `local_mesh_upload_bytes`, `local_workspace_init_bytes` e
`instance_uniform_bytes`.

`SceneSnapshot` preserva triângulos e arestas world-space para os consumidores
CPU, e também expõe assets locais deduplicados e uma tabela ordenada de
instâncias com matrizes e offsets. Os arrays capturados são compartilhados sem
segunda cópia grande e ficam imutáveis depois da captura. A fixture de 24
objetos linked comprova uma malha local compartilhada, offsets equivalentes e
transformação sem recaptura; o smoke de GPU também cobre uma face removida por
cutout, escala negativa e não uniforme.

O caminho local aceita malhas diretas, instâncias de coleção e instâncias de
Geometry Nodes. Uma curva pode ocupar um asset world-space próprio na mesma
captura. Os recursos locais têm orçamento de 512 MiB por projetor. Captura e
preparação CPU ainda consomem os triângulos em world-space.

Na câmera híbrida com raster nativo, a textura `R32F` alimenta a visibilidade
por aresta e a classificação de contornos na GPU. O passe de contorno recebe
as coordenadas dos dois lados de cada segmento e devolve uma flag por segmento.
Se um desses passes falhar, o caminho legado lê a profundidade sob demanda.
`depth_readback_bytes` mede essa transferência e `outline_classification` mede
os descritores e flags. A CPU recorta e une segmentos, e gera os traços. O
attachment `R32UI` fica residente até um consumidor CPU solicitar os IDs.
`camera_id_readback_bytes` soma as leituras por quadro e o cache da vista
reutiliza a cópia CPU quando ela já existe.

Para marcador, contraste e aquarela sem hachuras, `GpuFaceMapPass` combina IDs,
tabelas por face e flags de sombra em mapas GPU de valor, plano, cor e tom.
`GpuPaintPass` lê a textura resultante. Tabelas por face ainda são preparadas
na CPU, e as hachuras ainda consomem mapas de pixels preparados na CPU.

No preenchimento inacabado sem hachuras, `GpuFadePass` reduz os IDs residentes
a contagens e limites por classe de superfície. A seleção do chão usa essa
tabela compacta, com o mesmo critério de altura e cobertura da referência. A
GPU interpola a grade de ruído com a semente existente e escreve o desvanecimento
em `R32F`. A pintura amostra essa textura. Hachuras e falhas do passe GPU usam a
máscara CPU. O diagnóstico `fade` registra o limite do assunto, a reutilização
da vista e os bytes de upload e readback.
`gpu_face_maps_smoke` compara os quatro canais e o fill, além de verificar os
fallbacks de sombras e do modo contraste. Os quatro buffers de tabela são
reutilizados por capacidade e a textura por resolução; `close()` libera os
recursos. O smoke compara a atualização dos buffers e a liberação, e a suíte
GPU completa passa em Vulkan e OpenGL. Cada render mantém uma cópia CPU das
tabelas anteriores para detectar conteúdo idêntico; quando as quatro tabelas
se repetem, não reenvia bytes. Uma alteração localizada atualiza só os slots
que mudaram. `face_table_upload_bytes` contabiliza o envio de capacidade real,
incluindo padding, e `face_table_updates` conta as tabelas atualizadas.

`gpu_material_ties_smoke` compara o raster GPU de IDs com a referência CPU
para empates, perspectiva, recorte no plano próximo, oclusão e tamanhos de
triângulo distintos. O teste do renderer verifica o uso do raster GPU sem
chamar a referência CPU e a retenção dos IDs ao editar o estilo.

Na viewport, há no máximo um render completo em andamento. Mudanças novas não
cancelam o job a cada evento. O callback avança estágios curtos dentro de um
orçamento de 4 ms e mede o tempo total do callback; um estágio indivisível
ainda pode exceder esse orçamento. Todo quadro completo da mesma modalidade
(câmera enquadrada ou vista livre) é publicado mesmo se o estado já mudou, e o
estado mais recente é agendado em seguida. Só se descarta um quadro que cruzaria
entre esses dois domínios. `frame_age_ms` mede do início do job à publicação e
`stale_frame_policy` identifica essa política. Esta mudança ainda requer smoke
na viewport, incluindo movimento contínuo, para comprovar progresso e latência.

Quando há ambiguidade de material, a CPU projeta e recorta as faces em FP64 e
as agrupa por tiles de 8×8. A GPU aplica por pixel as regras de cobertura,
profundidade e desempate da referência. A textura `R32UI` resultante alimenta
os mapas de face e as sombras. Quando um consumidor legado solicita IDs após
resolver uma ambiguidade na GPU, lê a textura resolvida uma vez. A visibilidade
continua usando a profundidade do primeiro raster. O caminho
híbrido usa a referência CPU quando excede o orçamento de faces ou referências
por tile, ou quando o passe GPU falha. `material_id_repair` registra os bytes,
a estratégia e o motivo de fallback. `cpu_reference_material_ids` indica se
essa vista usou o raster CPU de IDs.

A rasterização de traços agrupa polígonos em tiles, conserva a ordem e a
cobertura even-odd de quatro sublinhas, e reutiliza a cobertura quando só o
preenchimento/papel muda. Os contornos e as sementes continuam no núcleo.
Médias de imagens limpas usam uma chave de conteúdo dos bytes externos ou
empacotados; imagens sujas são lidas a cada captura. Os testes incluem reload
com nome, dimensões, tamanho do arquivo e mtime preservados.

## Executar a validação

Use CPython 3.13 com `requirements/dev.txt` e o executável Blender 5.3:

```powershell
python -m pip install -r requirements/dev.txt
python tools/check.py --blender "$env:BLENDER_EXE" --suite core
python tools/check.py --blender "$env:BLENDER_EXE" --suite blender
python tools/check.py --blender "$env:BLENDER_EXE" --suite visual
python tools/check.py --blender "$env:BLENDER_EXE" --suite gpu --backend vulkan
python tools/check.py --blender "$env:BLENDER_EXE" --suite viewport --backend vulkan
python tools/check.py --blender "$env:BLENDER_EXE" --suite package --backend vulkan
python tools/check.py --blender "$env:BLENDER_EXE" --suite performance --backend vulkan --timeout 1200
```

Os resultados ficam em `build/checks/<run>/manifest.json`, `junit.xml` e
`report.html`, com logs e artefatos. Falha em um relatório JSON reprova a suíte
mesmo se o processo terminar com código zero. Suites GPU, viewport, pacote e
performance compartilham um lock exclusivo do dispositivo. A suíte viewport
precisa de uma sessão Windows com desktop e cria uma janela descartável.
Use `--check gpu_smoke`, por exemplo, para repetir um teste específico sem
executar toda a suíte.

`viewport_publication` mede o primeiro quadro e uma edição de intensidade
sem emitir redraws pelo observador. Para usar um modelo salvo em outro processo:

```powershell
python tools/check.py --blender "$env:BLENDER_EXE" --suite viewport --check viewport_publication --blend caminho/modelo.blend --backend vulkan
```

Esse check não salva o `.blend` e registra o hash da entrada. A suíte viewport
também cobre Solid → Material Preview → Rendered e a remoção dos timers.

Cada subprocesso recebe perfis privados, incluindo `BLENDER_USER_EXTENSIONS`.
O teste de instalação recusa executar quando o diretório efetivo de extensões
não coincide com o perfil em `build/checks`. Definir apenas CONFIG/SCRIPTS não
isola a instalação de dependências de extensões.

No Blender da Microsoft Store, o shell deste ambiente não pode executar o
binário diretamente. `tools/check.py` detecta esse caminho e usa o alias
`%LOCALAPPDATA%/Microsoft/WindowsApps/blender-launcher.exe` para iniciar um
runner com identidade MSIX e perfil privado. `--store-launcher` permite
indicar outro alias. O launcher retorna antes de o Blender terminar: somente
o manifesto final determina aprovação. Não é necessário usar a cena aberta
nem MCP para executar os testes. Nenhum teste deve importar e executar seu
corpo na cena de trabalho aberta.

Se as dependências de desenvolvimento estiverem em um diretório separado,
use `--blender-deps caminho/pacotes-python313`; `--python-exe` seleciona o
CPython dos testes sem Blender. A ABI desses pacotes deve corresponder ao
Python 3.13 do Blender. O runner registra hash e revisão do `.blend` usado
em `--suite project` e reprova se ele for alterado durante o teste.

## Cobertura e critérios

- CPU: contratos sem `bpy`, traduções, exportações e imagem exata contra o
  commit `e4169f5` para três referências congeladas.
- GPU: dispatch encadeado, perspectiva/ortográfica, clipping, IDs, q,
  visibilidade, mapas residentes de face no caso marcador elegível, polígonos
  even-odd, alpha, marcador, contraste e aquarela.
- Sombras: mapa nativo e enviado, luz clássica/Sun, duas projeções, piso real
  e chão virtual com máscara não vazia; IoU mínimo 0,98.
- F12: seis presets × opaco/transparente, EXR32 gravado e relido; SSIM ≥0,99,
  MAE ≤2/255 e distância de borda p95 ≤1 px, com regiões independentes.
- Viewport: publicação real, edições de transformação/material/preset,
  duas regiões e fechamento/liberação. As etapas ainda podem exceder 8 ms.
- Pacote: build pelo Blender, instalação real do ZIP, F12 e ciclo de registro.
  Cada arquivo do ZIP é comparado com a fonte atual; hashes de fonte e pacote
  são registrados antes da instalação.
- Performance: 30 mudanças de câmera aquecidas por preset, 1.700.168
  triângulos únicos em 1920×1080, incluindo a alteração da câmera, atualização do depsgraph, captura e conclusão/readback.
  O gate reprova p95 >1.000 ms. Isso não mede 30/60 FPS nem latência real
  evento→apresentação. `performance_edit_matrix` mede também 24 objetos com
  malha compartilhada (1.732.800 triângulos avaliados), 30 edições por tipo:
  transformação, modificador, material, Sun e intensidade. Compara frames
  completos incrementais com reconstrução nas amostras 0 e 29. Essa matriz
  usa Colour marker; não representa instâncias de coleção/Geometry Nodes nem
  toda a combinação de seis estilos e edições. Qualquer p95 acima de 1 s
  reprova o teste e fica registrado, inclusive o custo do modificador.
  Na matriz final de edição, transformação p95 foi 3.144 ms e modificador
  p95 foi 3.476 ms; ambos preservaram a imagem e passaram os gates de upload
  local, mas falharam o orçamento de 1 s.

Os resultados desta máquina estão em
[validação de 15/11/2026](gpu-validation-2026-11-15.md). Aprovação das suítes
executáveis não conclui automaticamente todos os requisitos do plano.
O [benchmark da cena aberta em 16/11/2026](gpu-current-scene-2026-11-16.md)
registra os tempos finais de câmera em CPU/Vulkan/OpenGL e as medições de
publicação anteriores para `teste.blend`.

## Pendências antes de promover o motor

Ampliar a matriz de hardware (Vulkan/OpenGL foram executados na RTX 3060,
Metal não); balanço de branco; ampliar fixtures de F12 com
materiais/texturas, transparência, recortes e controles combinados; cobrir
instâncias/modificadores/undo/redo/file-load no motor completo; reduzir as
leituras de mapas e etapas CPU longas. O gate isolado de quadro completo da
cena arquitetônica aberta passou p95 ≤1 s em CPU, Vulkan e OpenGL; o resultado
CPU ficou em 998,3 ms e ainda tem p99 acima de 1 s. Os benchmarks separados da
matriz de transformação/modificador e da publicação real da viewport continuam
acima dos alvos interativos. O motor permanece experimental.
O workflow está criado, mas uma execução remota de CI não foi disparada.
O runner GPU precisa executar numa sessão de desktop interativa, não como
um serviço sem desktop. Um diagnóstico de projeto salvo pode ser executado
com `--suite project --blend caminho/modelo.blend`; ele lê o arquivo em outro
processo e não salva a cena.
