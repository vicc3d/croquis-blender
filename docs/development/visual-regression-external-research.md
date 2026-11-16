# Pesquisa externa: regressão visual do Croquis

Investigação em 2026-11-16. Esta nota registra fontes externas e recomendações de comparação; não afirma capacidades do Croquis, que precisam ser confirmadas no código local. Nenhum render, instalação ou benchmark foi executado nesta pesquisa.

## SynHax: código efetivamente consultado

Arquivo: [`src/utils/diff.ts`, commit `ff2726d60aaedd4ff8acfb3c32c46b039fd4f88a`](https://github.com/syntaxfm/synhax/blob/ff2726d60aaedd4ff8acfb3c32c46b039fd4f88a/src/utils/diff.ts). O endpoint oficial de commits informa essa revisão de 2026-01-29 como a última mudança no arquivo. A leitura corrente do arquivo pelo conector GitHub retornou o blob `0d54c0c11f45e84ee3a9efb96c4d489202358cad`. Isso evita fundamentar a análise apenas em comentários ou na descrição do projeto.

O algoritmo trabalha com RGBA de oito bits (`Uint8ClampedArray`) obtidos de Canvas; a captura DOM usa `@zumer/snapdom`. A implementação de `compareImages` tem estes valores padrão reais: modo `euclidean`, tolerância de cor 30, `threshold=0.005`, `ignoreTransparent=false`, `ignoreBackgroundColor=true`, tolerância de fundo 10. Os comentários que apresentam `weighted` como padrão e a remoção de fundo como desativada não refletem esses valores.

Seja `M=441.67`, aproximadamente a distância RGB entre preto e branco em oito bits. No modo euclidiano:

```text
d = sqrt((R1-R2)^2 + (G1-G2)^2 + (B1-B2)^2) / M
t = colorTolerance / M
penalidade = 0                         se d <= t
penalidade = (d-t)/(1-t)               caso contrário
score = clamp(100*(1-média(penalidade)), 0, 100)
```

O modo exato calcula a porcentagem de pixels cujos quatro canais coincidem. O modo ponderado calcula:

```text
d = (0.299*|ΔR| + 0.587*|ΔG| + 0.114*|ΔB| + 0.3*|ΔA|)/(255*1.3)
score = clamp(100*(1-média(d com diferenças abaixo de threshold zeradas)), 0, 100)
```

O peso alfa é **0.3 no código**, embora o comentário inicial da função diga 0.1. Trata-se de uma soma ponderada dos erros absolutos, não de uma distância euclidiana ponderada, CIEDE2000 ou modelo completo da visão humana.

O fundo é inferido do primeiro pixel da referência. Uma cor próxima desse fundo recebe alfa efetivo zero nas duas imagens. Se `ignoreTransparent=true`, somente pixels transparentes nas duas imagens são excluídos. Um pixel com alfa efetivo zero numa imagem e maior que zero na outra recebe erro máximo, inclusive quando `ignoreTransparent=false`; portanto a opção de fundo afeta o resultado mesmo nessa configuração. No modo euclidiano, diferenças de alfa entre dois valores positivos não entram na distância. Quando todos os pixels são excluídos, o retorno é **score zero**, inclusive para duas imagens totalmente transparentes.

O comparador aceita dimensões diferentes usando o maior retângulo e preenchendo posições ausentes com RGBA zero; funções de alto nível também podem redimensionar as duas entradas para uma dimensão fixa. O heatmap exato usa vermelho para divergências. Os outros modos convertem a intensidade em uma rampa HSL azul–vermelho. No ponderado o heatmap oculta diferenças abaixo de **0.01**, enquanto a pontuação usa **0.005** por padrão: nem toda penalidade aparece no heatmap.

**Avaliação para o Croquis:** aproveitar os conceitos de erro por pixel, tolerância explícita e mapa de erros, implementando-os independentemente. Não transportar DOM/Canvas, ajuste automático de dimensões, detecção de fundo ou score global como aprovação. A tolerância 30 de um jogo de reconstrução HTML/CSS não é uma tolerância calibrada de renderização. A distância RGB permite erro grande num canal ser diluído por sua normalização; a ponderação reduz a sensibilidade no azul. A ausência de comparação completa do alfa no modo padrão é particularmente inadequada a transparência e composição. Redimensionar pode esconder regressões de câmera, resolução, linhas finas e antialiasing.

A listagem raiz consultada não contém `LICENSE`; o [`package.json`](https://github.com/syntaxfm/synhax/blob/main/package.json) não declara licença. Não foi identificada uma licença explícita suficiente para assumir autorização de copiar o código. A recomendação técnica é uma implementação própria das operações matemáticas simples, sem transportar código do SynHax; uma adoção literal exigiria esclarecer a licença.

## Infraestrutura oficial do Blender

O [handbook oficial de render tests](https://developer.blender.org/docs/handbook/testing/render/) descreve cenas `.blend`, frame 1, PNG, referências versionadas, relatório HTML e atualização explícita via `BLENDER_TEST_UPDATE=1`. GPUs são opt-in. Há diferenças esperadas entre plataformas, tolerâncias ajustáveis e exclusões para testes não determinísticos. A política documentada do EEVEE mantém referência Nvidia/OpenGL estrita, ajusta primeiro o percentual divergente e admite ajustes por plataforma. Há execução em lote para amortizar o lançamento do Blender e opção de desativá-la durante investigação. Essas são práticas úteis; seus valores numéricos não são automaticamente válidos para o Croquis.

A página retornou erro 402 na abertura direta pela ferramenta web, mas seu texto integral foi recuperado pelo resultado da pesquisa direcionada ao próprio domínio oficial. As conclusões de implementação também foram verificadas no código oficial abaixo.

[`tests/python/modules/render_report.py`](https://github.com/blender/blender/blob/b9d456b7d38c146fd28e347dc43507d8b471106c/tests/python/modules/render_report.py), última mudança consultada `b9d456b7d38c146fd28e347dc43507d8b471106c`, 2026-10-05; blob corrente `6f9296c3a6a2bd4cc0cb6c46a744c96f0c914b25`:

- Executa **`oiiotool --fail ... --failpercent ... --diff`**, não `idiff` diretamente.
- Mantém referência, resultado novo, diferença RGB e diferença alfa.
- Diferenças para apresentação são `abs(referência-atual)*16`; o ganho serve à visualização, não altera o julgamento.
- Distingue ausência de saída, falha visual e crash. Não transforma arquivo ausente em aprovação.
- Tem referência alternativa, filtros, exclusões, comparação HTML entre engines e geração explícita de referências. A comparação HTML com outra engine é separada da regressão contra a referência própria.
- Remove a saída temporária antes da execução. Compara casos depois do processo e pode agrupar cenas, relançando o restante após crash.
- Defaults da classe comum: limiar 0.016 e percentual 1; subclasses mudam esses valores. Esses defaults não constituem recomendação para o Croquis.

[`eevee_render_tests.py`](https://github.com/blender/blender/blob/main/tests/python/eevee_render_tests.py) confirma limiares por categoria, backend e fabricante, além de exclusões documentadas por diferenças de rasterização, ruído, precisão e bugs. Solicita backend explicitamente com `--debug-gpu-backend-no-fallback`. Esses padrões reforçam registrar e validar o backend real em vez de confiar somente no backend solicitado.

## Outro renderizador: Mitsuba 3

O [`src/render/tests/test_renders.py` oficial do Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/render/tests/test_renders.py), blob consultado `9c87f94ab45eda7ff4579aeb91cb01fc949baa3d`, usa referências EXR acompanhadas de imagens de variância, render com `seed=0`, variantes parametrizadas e testes marcados como lentos. Compara valores por um teste Z e correção de Šidák para múltiplas hipóteses, em vez de exigir igualdade de pixels de uma integração Monte Carlo. Salva imagem atual, referência, erros e p-valores quando falha; referências são geradas separadamente, com opção explícita `--overwrite`. Há exclusões para modos não suportados e flakiness conhecida. **Aplicação ao Croquis:** o princípio útil é adequar a comparação à fonte real de variação e separar geração de referências da verificação. Um modelo estatístico de radiância/variância não deve ser importado para um renderer estilizado que não faça essa integração; acrescentaria uma hipótese e infraestrutura sem benefício demonstrado. O comportamento de pular referências ausentes também não é recomendação para uma suíte bloqueante do Croquis.

## OIIO, NumPy e métricas

| Técnica | Uso apropriado | Limitação relevante |
|---|---|---|
| Diferença exata | Mapas discretos/IDs e saídas comprovadamente determinísticas | Pixels float/GPU e bordas podem variar sem regressão |
| Erro absoluto por canal | Decisão simples e auditável, RGB e alfa separados | Precisa de escala, espaço de cor e limites calibrados |
| Distância euclidiana RGB | Resumo da magnitude vetorial da mudança | Sem uniformidade perceptual; não valida alfa automaticamente |
| Ponderação RGB | Diagnóstico auxiliar de sensibilidade relativa | Pode enfraquecer a proteção de canais/cores importantes |
| MAE | Magnitude média, barata | Defeitos pequenos e intensos ficam diluídos |
| RMSE | Dá mais peso a erros grandes | Ainda é uma agregação global |
| PSNR | Resumo logarítmico do MSE para faixa fixa | Não acrescenta informação espacial; HDR exige faixa definida |
| SSIM | Diagnóstico da estrutura local | Precisa de configuração e mapa local; média pode esconder defeitos |
| FLIP | Diagnóstico perceptual orientado a imagens renderizadas | Mais parâmetros/custo; não substitui contratos numéricos de passes |

Para `N` amostras por canal e `Δ=atual-referência`: `MAE=mean(abs(Δ))`, `RMSE=sqrt(mean(Δ²))`, `PSNR=20*log10(L/RMSE)` para faixa declarada `L`; igualdade perfeita resulta em PSNR infinito. Não estimar `L` separadamente em cada imagem: isso pode alterar a escala do resultado entre commits.

**NumPy é uma biblioteca, não uma métrica.** Permite as regras acima e contagens/ROIs/blocos de forma vetorizada. Converter inteiros sem sinal antes de subtrair; conferir formato e dimensões antes da comparação, evitando broadcasting acidental. Usar acumulação float64 para estatísticas. A [documentação de `allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html) alerta que a regra padrão é assimétrica em relação à referência e usa broadcasting. Assim, `allclose` isolado, com defaults, não implementa um teste visual adequado. NaNs e infinitos devem ser tratados como falha estrutural, salvo um contrato explícito de valores sentinela.

O [`idiff`](https://openimageio.readthedocs.io/en/latest/idiff.html) tem limiar absoluto, relativo, percentual de pixels e `hardfail`, além de MAE/RMS/PSNR, diferença escalável e códigos distintos para warning/failure/tamanho/arquivo. `-a` compara todos os subimages; sem ele somente o primeiro. Metadados não são comparados. A opção perceptual `-p` usa Hector Yee, não SSIM nem FLIP. É uma alternativa madura quando OIIO já faz parte do ambiente, sobretudo para EXR e múltiplos canais; não dispensa validar metadados, lista de canais, espaço de cor e dados não finitos no runner. Sua documentação contém uma inconsistência textual no default numérico; portanto consultar a versão instalada e passar parâmetros explicitamente.

O [SSIM original](https://www.cns.nyu.edu/~lcv/ssim/) compara luminância, contraste e estrutura local. A implementação [scikit-image](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity) expõe janela, canais, `data_range`, pesos e mapa completo. Fixar essas escolhas e sempre informar `data_range` em float. SSIM não deveria autorizar sozinho mudanças em cores, contornos ou detalhes pequenos.

## FLIP: utilidade e restrições

O [projeto oficial NVlabs/flip](https://github.com/NVlabs/flip) implementa LDR-FLIP e HDR-FLIP e fornece `flip-evaluator` para Python; não exige GPU Nvidia para todas as implementações. Há CPU C++ e backend CUDA opcional. A licença publicada é BSD-3-Clause. A [API Python](https://github.com/NVlabs/flip/blob/main/src/python/api_example.py) retorna mapa de erro, média e parâmetros.

O [artigo LDR-FLIP](https://research.nvidia.com/publication/flip) trata a percepção ao alternar referência e teste. O [artigo HDR-FLIP](https://research.nvidia.com/publication/2021-05_visualizing-errors-rendered-high-dynamic-range-images) constrói uma visualização composta a partir de múltiplas exposições e tone mapping de pares HDR. O [manual Python](https://github.com/NVlabs/flip/blob/main/src/python/README.md) registra pixels por grau, tone mapper, intervalo e número de exposições. Fixar esses parâmetros, a versão e a transformação de entrada para comparar commits; gerar mapas e percentis além da média.

A [nota oficial de precisão](https://github.com/NVlabs/flip/blob/main/misc/precision.md) explica diferenças pequenas entre implementações e plataformas por float32, ordem de operações, FMA, filtros e funções matemáticas. Logo, nem o avaliador perceptual deve ser presumido bit a bit idêntico em qualquer ambiente.

**Avaliação:** FLIP é uma boa extensão opcional para triagem visual, particularmente para arte final e comparação HDR. Para IDs, máscaras, profundidade e erros pequenos mas semanticamente críticos, preferir regras específicas. Não introduzir FLIP, SSIM e OIIO todos como dependências obrigatórias na primeira etapa.

## Recomendação técnica derivada

Uma solução inicial simples é um comparador NumPy independente do addon, com leitor/escritor PNG de teste, comparação por canal e artefatos HTML/JSON. OIIO pode substituir a camada de I/O e as estatísticas quando EXR/multicanal justificar a dependência. Não é necessário manter dois comparadores obrigatórios em paralelo.

Proposta de política, a calibrar por cena/passe/perfil:

```text
erro_canal = abs(atual-referência)
limite_canal = atol + rtol*abs(referência)
pixel_divergente = qualquer canal RGB excede seu limite
```

Usar `rtol=0` no perfil LDR inicial salvo evidência que o justifique; calibrar separadamente alfa. Aprovar somente se todas as restrições aplicáveis passarem: estrutura/dados válidos, fração divergente global, erro máximo crítico e limites por ROI ou bloco. Mostrar MAE/RMSE/percentis como diagnóstico. Não utilizar exclusivamente média ou um score percentual de similaridade. Um erro intenso de um pixel pode ser permitido em uma borda instável e proibido no interior de uma máscara crítica: isso precisa ser uma política deliberada, não uma consequência da média.

O comparador não deve realinhar, suavizar, reduzir, normalizar brilho, remover fundo ou selecionar uma referência depois de observar o resultado. Qualquer máscara de exclusão deve ser explícita, versionada, usada com parcimônia e aplicada de modo idêntico. RGB sob alfa zero só pode ser excluído com uma política definida, preservando sempre a validação do próprio alfa; composições sobre preto e branco ajudam a detectar erros de premultiplicação.

Para HDR, comparar valores float no espaço linear declarado e gerar uma prévia separada com transformação fixa. EXR é um formato, não garantia de que os valores sejam radiância linear. Não limitar a [0,1], converter para oito bits nem aplicar tone mapping antes do teste numérico. A regra relativa precisa de piso absoluto próximo a zero. Esses são requisitos propostos de contrato da infraestrutura, não capacidades inferidas do renderer.

Antes de promover tolerâncias a bloqueio de CI: medir a distribuição de repetição no mesmo perfil, repetir em processos novos e estados de cache diferentes, aplicar mutações controladas pequenas e grandes e verificar que as mudanças que se deseja impedir falham. Se os intervalos de variação aceitável e regressão relevante se sobrepõem, não resolver elevando arbitrariamente a tolerância: primeiro reduzir a instabilidade, melhorar a cena isolada/ROI ou separar perfis.
