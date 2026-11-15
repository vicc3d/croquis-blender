# Painel original em Render Properties — 0.7.2

O painel completo da referência `e4169f502bbdff1536ca54c0c9cb2f589bee5968`
fica em **Render Properties → Croquis**. Os seis painéis mantêm seus nomes e
hierarquia; as configurações continuam em `Scene.croquis`. Não há uma segunda
cópia dos valores nem uma conversão dos parâmetros salvos.

## Funcionalidades preservadas

| Grupo da interface original | Controles e ações |
| --- | --- |
| Croquis | Seis estilos e miniaturas, estilos próprios (+/−), Camera/This view, S/M/L/Custom e largura personalizada, Draw the view e Save the drawing |
| Line | Hand, Outlines, Twice, Breaks |
| Technique and light | Marker/Watercolour/Ink only, Classic/Sun, Shadows, Colour/Greys/Contrast/None e Dry brush em Contrast |
| Hatching in the shade | Ativar hachura, Along the faces e Turn |
| Composition and paper | Free edges, Construction, Ground, papéis originais e imagem própria, opacidade do modelo no filme transparente |
| Fine settings | Line weight, Overshoot, Off the lines, Nib, Intensity e Natural variation |

O grupo de composição também expõe **Transparent film**, ligado diretamente a
`Scene.render.film_transparent`: o painel Film do Eevee não aparece quando o
motor Croquis está selecionado. Opacidade e papel mantêm as condições originais.

Os mesmos controles continuam disponíveis para o fluxo de desenho/exportação
com outros motores selecionados. Camera/This view e S/M/L/Custom configuram o
botão **Draw the view** e sua exportação PNG/SVG/PDF. O **F12** usa a câmera e a
resolução nativas do Blender; a viewport **Rendered** usa a vista navegada.
Os controles visuais de linha, técnica, luz, hachura e composição são
compartilhados com o motor GPU.

## Validação

O contrato congelado em `tests/baselines/e4169f5/feature-contract.json` identifica
as propriedades, defaults, limites, enums, hierarquia, condições e operadores
da referência original. `check_feature_contract.py` inspeciona o RNA realmente
registrado e verifica que todos os controles e operadores continuam presentes
em Render Properties. Antes da migração ele reprovou as 18 verificações de
localização dos seis painéis.

A integração com janela executa os operadores no contexto real de Render
Properties: desenha Camera e This view, exporta ambos como PNG/SVG/PDF,
exercita transparência/opacidade, salva/recupera/apaga estilo próprio e salva e
reabre um `.blend` descartável para comparar todos os valores. Também recarrega
os painéis e confirma que eles não resetam as configurações.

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

Esta entrega preserva as funcionalidades do painel solicitado e muda sua
localização. O motor GPU continua experimental, com os limites de desempenho
e apresentação descritos em [desenvolvimento GPU](gpu-renderer.md).
