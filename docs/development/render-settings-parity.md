# Painéis Croquis em Scene Properties

Os seis painéis Croquis ficam em **Scene Properties** e aparecem somente
quando `Scene.render.engine == "CROQUIS_GPU"`. Todos usam o mesmo `poll`,
baseado na cena do contexto do editor, inclusive quando Scene Properties está
fixado em outra cena. Trocar para Eevee, Cycles ou Workbench oculta os painéis;
as configurações continuam salvas em `Scene.croquis`.

O seletor nativo do Blender continua em Render Properties. Ele mostra apenas o
motor **Croquis**. A opção **Processing** é independente dos estilos: CPU usa o
renderer de referência, CPU + GPU usa o renderer híbrido atual, e GPU está
identificado como indisponível até que todos os passes necessários estejam
implementados. Cenas novas preferem CPU + GPU quando compute e SSBO estão
disponíveis; sem esses recursos começam em CPU. Arquivos antigos sem a nova
propriedade migram para CPU + GPU, preservando o caminho híbrido anterior.

## Funcionalidades preservadas

| Grupo da interface original | Controles e ações |
| --- | --- |
| Croquis | CPU/GPU/CPU + GPU, seis estilos e miniaturas, estilos próprios (+/−), Camera/This view, S/M/L/Custom e largura personalizada, Draw the view e Save the drawing |
| Line | Hand, Outlines, Twice, Breaks |
| Technique and light | Marker/Watercolour/Ink only, Classic/Sun, Shadows, Colour/Greys/Contrast/None e Dry brush em Contrast |
| Hatching in the shade | Ativar hachura, Along the faces e Turn |
| Composition and paper | Free edges, Construction, Ground, papéis originais e imagem própria, opacidade do modelo no filme transparente |
| Fine settings | Line weight, Overshoot, Off the lines, Nib, Intensity e Natural variation |

O grupo de composição também expõe **Transparent film**, ligado diretamente a
`Scene.render.film_transparent`: o painel Film do Eevee não aparece quando o
motor Croquis está selecionado. Opacidade e papel mantêm as condições originais.

Camera/This view e S/M/L/Custom configuram **Draw the view** e as exportações
PNG/SVG/PDF. O **F12** usa a câmera e a resolução nativas do Blender; a
viewport **Rendered** usa a vista navegada. Presets próprios guardam somente
as opções artísticas: mudar processamento não altera o estilo, nem o inverso.

## Validação

O contrato congelado em `tests/baselines/e4169f5/feature-contract.json` identifica
as propriedades, defaults, limites, enums, hierarquia, condições e operadores
da referência original. `check_feature_contract.py` inspeciona o RNA realmente
registrado, a localização em Scene Properties e a visibilidade por motor, além
dos controles e operadores preservados.

A integração com janela executa os operadores no contexto real de Scene
Properties: desenha Camera e This view em CPU, exporta ambos como PNG/SVG/PDF,
exercita transparência/opacidade, salva/recupera/apaga estilo próprio e salva e
reabre um `.blend` descartável para comparar todos os valores. Também recarrega
os painéis e confirma que eles não resetam as configurações; um desenho curto
confirma o roteamento CPU + GPU.

Relatórios da versão 0.7.2:

- [Contrato, traduções, exportações e cache](../../build/checks/root-072-original-features/report.html).
- [Interface e ações em Vulkan](../../build/checks/root-072-render-settings-vulkan/report.html).
- [Interface e ações em OpenGL](../../build/checks/root-072-render-settings-opengl/report.html).
- [Referências CPU congeladas, pixel por pixel](../../build/checks/root-072-frozen-cpu/report.html).
- [Seis presets × opaco/transparente no F12](../../build/checks/root-072-f12-presets/report.html).
- [Build, instalação do ZIP e localização dos painéis instalados](../../build/checks/root-072-package/report.html).

O teste de interface abre os grupos recolhíveis para as capturas de revisão.
Na extensão, os estados iniciais recolhidos de Hatching, Composition e Fine
settings continuam os mesmos do painel original. As capturas mostram também
os campos condicionais de filme/opacidade.

As referências de relatórios listadas acima são históricas da validação 0.7.2.
O motor GPU atual continua híbrido, com os limites de desempenho e apresentação
descritos em [desenvolvimento GPU](gpu-renderer.md).
