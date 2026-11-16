# Benchmark da cena atualmente aberta — 16/11/2026

## Entrada e método

A cena aberta era `teste.blend`, salva e sem alterações pendentes. Os checks
abriram essa versão em processos Blender 5.3 isolados; o SHA-256 permaneceu
`c431f57f0ca87d393a669e271f603389dc97ab5bfeca10d24da0ac39c9c5f2ee` antes e
depois. A sessão aberta e o arquivo de origem não foram modificados.

A cena contém 5 objetos, 3 malhas e 6.456 triângulos avaliados. O benchmark de
câmera usa 1280 × 1280, preset Colour marker e papel branco. Mede um quadro frio
e 30 estados aquecidos distintos de câmera, com readback completo; o p95 exclui
o quadro frio. A publicação da viewport mede o quadro inicial e uma edição de
intensidade, numa região de 836 × 878 px.

## Resultado

Medição final de quadro completo depois das otimizações, com 30 estados
aquecidos distintos e readback/materialização completos:

| Backend | Frio | p50 câmera | p95 câmera | p99 câmera | Máximo aquecido | Gate p95 ≤1 s |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CPU referência | 1.387 ms | 960,3 ms | **998,3 ms** | 1.017,1 ms | 1.022,8 ms | Passa |
| Vulkan | 1.159 ms | 538,8 ms | **591,4 ms** | 637,2 ms | 648,0 ms | Passa |
| OpenGL | 1.303 ms | 521,8 ms | **532,3 ms** | 567,6 ms | 582,0 ms | Passa |

O gate de câmera p95 ≤1 s agora passa nos três caminhos. A CPU passa por
1,7 ms e ainda tem p99/máximo acima de 1 s; o resultado atende ao gate definido,
mas não representa margem ampla nem tempo real. Foram renderizados 30 estados
quentes distintos em cada backend; os relatórios excluem o quadro frio e não
contam reutilização de imagem antiga como um novo estado renderizado. O
diferencial de sombra CPU permaneceu exato nos quatro masks e no resultado
assentado. Depth, hull de casters e papel tiveram cache hit em todos os 30
quadros CPU.

Antes destas otimizações, o CPU de referência registrou p50 **2.710 ms** e
p95 **2.755 ms**. O fluxo CPU continua sendo a referência completa; o renderer
GPU ainda usa IDs de materiais ambíguos e várias técnicas legadas em CPU, como
detalhado pelo campo `passes` de cada quadro.

O p95 de movimento da GPU está abaixo do gate de 1 s para esta cena, mas está
muito acima dos 33,3 ms necessários a 30 FPS. A captura caiu de 90–91 ms no quadro
frio para 1–3 ms nos quadros aquecidos; não houve upload de malha local nos 30
estados. O check reportou `cpu_reference_material_ids=true` e
`resident_face_maps_used=false`; esta cena não usa o novo passe residente de
mapas de face nesse caminho. Edge clipping, hachuras e geração de traços ainda
incluem passos CPU.

Na publicação da viewport, o maior intervalo do observador foi 658 ms em
Vulkan e 1.085 ms em OpenGL. Isso é outra evidência de bloqueios no caminho
principal. A edição de intensidade passa de 100 ms em ambos os backends, e a
publicação fria leva mais de 1,4 s.

Os baselines congelados de `colour_marker`, `watercolour` e `hatched` passaram
pixel-exatos (1600 × 1000; zero pixels alterados). Na cena salva, CPU e Vulkan
passaram o diferencial: SSIM 0,999997, SSIM da região principal 0,999987,
1179 traços em ambos e zero divergências de forma nos contornos. A métrica
global de erro absoluto médio foi 1,75e-6. Os relatórios registram pequenas
diferenças em oito valores e dois planos dos mapas de face, dentro dos limites
do checker.

## Artefatos

- [30 estados CPU, benchmark final e differential exato](../../build/checks/current-scene-30-camera-cpu-local-rays-final-20261116/report.html)
- [30 estados de câmera, Vulkan, código atual](../../build/checks/current-source-30-camera-gpu-vulkan-20261116/report.html)
- [30 estados de câmera, OpenGL, código atual](../../build/checks/current-source-30-camera-gpu-opengl-20261116/report.html)
- [Comparação CPU↔Vulkan na cena salva](../../build/checks/current-scene-cpu-gpu-fidelity-current-source-20261116/report.html)
- [Baselines CPU pixel-exatos](../../build/checks/current-scene-baseline-comparison-20261116/baseline-comparison.json)
- [Smokes CPU finais](../../build/checks/current-scene-final-smokes-local-ray-crop-20261116/report.html)
- [Publicação da viewport Vulkan, medição anterior](../../build/checks/current-scene-viewport-vulkan-20261116/report.html)
- [Publicação da viewport OpenGL, medição anterior](../../build/checks/current-scene-viewport-opengl-20261116/report.html)
