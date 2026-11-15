# Validação local — 15/11/2026

Motor experimental 0.7.0, comparado com a referência CPU `e4169f5`.
Blender 5.3.0, build `02f0899d78e3`, Python 3.13.13, NumPy 2.3.4,
Windows, RTX 3060. As medições são desta máquina; não são estimativas de FPS.

## Aditivo atual — fonte 0.7.4

A extensão foi atualizada após a medição original. O SHA-256 composto atual da
fonte (`croquis_blender`, 47 arquivos) é
`58306055fe65adb31678da45c06fe7c0a279b2c8610cca5720397a2a7b4f8f13`.
As suítes GPU Vulkan/OpenGL e viewport Vulkan/OpenGL passaram em perfis
descartáveis; incluem F12, cache, apresentação, repouso, shading e ações no
painel. A paridade de cor foi comparada ao processador OCIO do Blender 5.3 para
Standard, AgX, AgX Medium High Contrast, exposição/gamma, alpha e curva RGB.
Erro máximo: 0,0018 nos casos com look; veja os manifestos de 0.7.4 nos
diretórios `build/checks/release-0.7.4-*`.

Na cena BIM salva, somente lida pelo processo de teste isolado, o quadro frio
levou 11,142 s, a maior etapa 2,414 s e a maior lacuna de heartbeat 5,771 s;
a edição aquecida levou 1,173 s. A responsividade continua reprovada e esses
números não devem ser confundidos com o render sintético do gate de 1 s.

**Correção posterior:** o smoke de viewport desta revisão forçava redraws e
não detectava a parada em repouso. Não o usar como prova de avanço autônomo.
A versão [0.7.1 corrige e testa esse caso](gpu-viewport-0.7.1.md), além de
separar Material Preview do Croquis.

## Evidências funcionais e visuais

| Verificação | Resultado e escopo |
| --- | --- |
| Contratos CPython | 14 testes passaram, sem importar `bpy`, incluindo a ordenação inteira contra `np.unique`. |
| Referência CPU congelada | Colour marker, Watercolour e Hatched: zero pixels alterados, 1600×1000. |
| GPU Vulkan | Oito scripts passaram: compute/depth, sombras, marcador, aquarela, visibilidade/traços, F12, apresentação e cache. |
| GPU OpenGL | Os mesmos oito scripts passaram na mesma RTX 3060. |
| F12 | 12 casos: seis presets × opaco/filme com 50% de opacidade; publicação e releitura de EXR32, métricas de imagem, regiões, bordas e alpha. |
| Imagens de materiais | Cache vs leitura fresca após edição, reload, pack/repack e substituição de arquivo preservando nome, dimensões, tamanho e mtime. |
| Materiais sobrepostos | Oito estados incrementais vs reconstrução completa: frio, intensidade, nib, papel, material, alpha, câmera e vértice. Erro máximo zero na fixture. |
| Dados de malha | Índice de material por face e aresta sharp coplanar: captura incremental igual à reconstrução; cor e número de arestas duras efetivamente mudam. |
| Viewport | Publicação real após edições, duas regiões e fechamento/liberação em janela isolada passaram. |
| ZIP | Build, igualdade de cada arquivo com a fonte, instalação real em perfil privado, F12 e register/unregister/register passaram. |

Relatórios locais:
[contratos](../../build/checks/root-reviewed-core/report.html),
[Vulkan](../../build/checks/root-reviewed-gpu-vulkan/report.html),
[OpenGL](../../build/checks/root-reviewed-gpu-opengl/report.html),
[cache/exportações](../../build/checks/root-reviewed-blender/report.html),
[CPU congelada](../../build/checks/root-reviewed-visual/report.html),
[viewport](../../build/checks/root-reviewed-viewport/report.html),
[ZIP](../../build/checks/root-reviewed-package/report.html).
Esses manifestos identificam separadamente a fonte da extensão e os gates
(testes, referências, ferramentas, requisitos e workflow) e reprovam qualquer
mudança durante a execução. Filtros `--check` ficam explícitos no manifesto.

No backup arquitetônico com 829.447 triângulos, em 1280×905, Colour marker
atingiu SSIM **0,9999994516**, SSIM do modelo **0,9999988598** e erro médio
RGB **7,67×10⁻⁷** (faixa 0–1). Os 13.933 contornos coincidiram exatamente.
Os mapas de valor, plano, ângulo, jitter, cor, tom e fade coincidiram exatamente.
O maior desvio de pixel foi 7 níveis de 255; não é igualdade binária universal.
O relatório conserva as imagens CPU/GPU, diferenças amplificadas e o hash do
arquivo lido. Nenhuma dessas verificações salvou a cena de trabalho.
[Comparação do projeto](../../build/checks/root-reviewed-real-backup/report.html).

Essa correção usa a identificação CPU de superfícies em casos ambíguos e
mantém rasterização, sombras, pintura e composição GPU. O passe CPU custa
cerca de 1,6 s nesse arquivo ao mudar câmera/geometria; fica em cache nas
edições de estilo. Não declarar esse caso como um pipeline todo GPU.

## Desempenho medido

Trinta edições aquecidas de câmera por preset, 1.700.168 triângulos únicos,
1920×1080, Vulkan. Tempo desde a mutação da câmera, incluindo depsgraph,
captura, render e leitura sincronizada da textura final. Compilação e primeiro
quadro estão separados. Gate: p95 ≤1000 ms.

| Preset | Mediana (ms) | p95 (ms) | Frio (ms) |
| --- | ---: | ---: | ---: |
| Ink | 269,65 | 303,79 | 5.987 |
| Grey marker | 703,15 | 793,23 | 7.244 |
| Colour marker | 698,50 | 770,92 | 7.213 |
| Watercolour | 751,62 | 858,11 | 7.346 |
| Hatched | 838,03 | 898,42 | 7.226 |
| High contrast | 569,50 | 645,21 | 7.002 |

Todos passaram esse gate específico.
[Medições e frames brutos](../../build/checks/root-camera-acceptance-current/report.html).
Isso não mede latência de evento até apresentação na janela nem prova a meta
para todo modelo com a mesma contagem de triângulos.

No backup arquitetônico, duas mudanças de intensidade aquecidas levaram
**468 e 489 ms** (1280×905), contra **11.989 ms** do primeiro quadro. São duas
amostras diagnósticas, não p95 de 30 edições. A câmera nesse modelo ainda
exige reconstrução de muitos traços e não atende à meta de 1 s.
[Diagnóstico de estilo](../../build/checks/root-material-style-timing/report.html).

A matriz adicional com objetos compartilhando uma malha mede 30 edições por
categoria e faz comparações completas com reconstrução. Seu relatório tem
critérios próprios e pode reprovar mesmo com o benchmark de câmera aprovado.
[Matriz de edições](../../build/checks/root-shared-edit-matrix/report.html).

| Edição — antes da compactação dos planos | p95 (ms) | Frames vs reconstrução |
| --- | ---: | --- |
| Transformação de uma instância | 5.744,95 | Iguais nas duas verificações completas |
| Modificador de geometria | 8.043,02 | Iguais nas duas verificações completas |
| Material | 7.976,51 | Iguais nas duas verificações completas |
| Sun | 605,56 | Iguais nas duas verificações completas |
| Intensidade | 621,76 | Iguais nas duas verificações completas |

A compactação inteira conserva a ordem lexicográfica dos planos e reduziu a
preparação de aproximadamente 2,66 s para 0,88 s num perfil diagnóstico. Duas
amostras por tipo mantiveram a equivalência completa, mas transformação,
modificador e material continuaram acima de 1 s. O diagnóstico permanece
**reprovado**: duas amostras e instrumentação não aprovam o gate de 30 edições.
[Perfil e medições brutas](../../build/checks/root-packed-edit-profile/report.html).
As medições de câmera e perfis antecedem a última revisão conservadora do
cache; não certificam a performance de toda edição no ZIP final.

O perfil localiza os próximos custos: cerca de 1,16 s na geração CPU de traços,
0,80 s em duas preparações/uploads de geometria GPU e 1,70 s de `foreach_get`
repetido ao recapturar malhas compartilhadas após uma troca de material.
O Blender também notifica o objeto como geometria nesse evento; ignorar
indiscriminadamente essas notificações poderia publicar dados velhos.
O próximo incremento deve compartilhar captura local e buffers entre
instâncias/passes, mantendo a comparação integral com a referência.

## Limites para a próxima iteração

- Resolver o custo de geometria/planos após transformação ou modificador;
  buffers locais indexados e atualizações por instância permanecem pendentes.
- Reduzir a geração CPU de traços, construção e leituras de mapas; etapas
  individuais da viewport ainda excedem o orçamento de 8 ms.
- Integrar AgX/looks/exposição/gamma na viewport e testar com o F12. A
  apresentação atual é nominal Standard neutro; o F12 publica scene-linear.
- Ampliar a matriz para controles combinados, materiais/texturas e recortes;
  instâncias de coleção/Geometry Nodes e ciclo completo undo/redo/file-load.
- Medir evento→apresentação, cancelamento F12, profundidade de overlays e
  30 ciclos de ativação/resize/fechamento. Não estão aprovados por esses smokes.
- Adaptar e testar pixels não quadrados no F12: a resolução física atual do
  desenho pode diferir da resolução em pixels exigida pelo Combined.
- Executar a CI remota e testar outros dispositivos. Metal não foi testado.

O motor permanece opt-in e experimental. As evidências acima não aprovam
automaticamente M4/M5 nem a promessa de preservar todos os controles em
qualquer combinação. Os gates não atualizam baselines ou tolerâncias.
