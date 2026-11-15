# Desenvolvimento do Croquis GPU

Implementação experimental para Blender 5.3.0. O plano completo permanece em
[croquis-gpu-renderer.md](../plans/croquis-gpu-renderer.md); os gates e limites
abaixo distinguem o que já executa do que ainda precisa de validação.

## Usar

Instale o ZIP 0.7.5 pelo **Install from Disk**. Em **Render Properties → Render
Engine**, escolha **Croquis GPU (experimental)**. Use os controles existentes
de **Render Properties → Croquis**, ative a viewport **Rendered** ou renderize com **F12**.
O botão de desenho CPU e as exportações PNG, SVG e PDF continuam disponíveis.
O painel original completo, com seus controles e estilos próprios, está nessa
mesma seção; veja a [validação de paridade do painel](render-settings-parity.md).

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

Ainda há leituras integrais de mapas para os algoritmos compartilhados CPU.
Recursos não são todos indexados/localizados por instância. A implementação
é híbrida; a lista de passes e bytes transferidos acompanha cada medição.

Superfícies quase coincidentes com materiais diferentes usam a identificação
de superfície da referência CPU, uma vez por geometria/câmera. Isso conserva
a ordem e a precisão do código original, que o depth float de hardware não
reproduz em todos os arquivos importados. A resolução é reaproveitada nas
edições de estilo. `triangle_id` e `material_surface_resolution` identificam
esse passe; `cpu_reference_material_ids` informa sua presença. O campo
`cpu_image_fallback=false` significa que a imagem completa não foi substituída
por um render CPU; não significa ausência de passes CPU.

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
  visibilidade, polígonos even-odd, alpha, marcador, contraste e aquarela.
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

Os resultados desta máquina estão em
[validação de 15/11/2026](gpu-validation-2026-11-15.md). Aprovação das suítes
executáveis não conclui automaticamente todos os requisitos do plano.

## Pendências antes de promover o motor

Ampliar a matriz de hardware (Vulkan/OpenGL foram executados na RTX 3060,
Metal não); balanço de branco; ampliar fixtures de F12 com
materiais/texturas, transparência, recortes e controles combinados; cobrir
instâncias/modificadores/undo/redo/file-load no motor completo; reduzir as
leituras de mapas e etapas CPU longas. No projeto arquitetônico real, as
edições de intensidade já foram medidas abaixo de 1 s, mas mudanças de câmera
com muitos traços continuam acima dessa meta. O motor permanece experimental.
O workflow está criado, mas uma execução remota de CI não foi disparada.
O runner GPU precisa executar numa sessão de desktop interativa, não como
um serviço sem desktop. Um diagnóstico de projeto salvo pode ser executado
com `--suite project --blend caminho/modelo.blend`; ele lê o arquivo em outro
processo e não salva a cena.
