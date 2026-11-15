# Correção da viewport — 0.7.1

Data: 15/11/2026. Blender 5.3.0, build `02f0899d78e3`, RTX 3060.

## Sintomas e reprodução

A viewport podia ficar vazia indefinidamente no primeiro passe, inclusive em
uma cena mínima com um cubo. A sessão observada permanecia com geração 1,
zero quadros publicados e estágio `depth_visibility`: o primeiro passe havia
retornado, mas o próximo não recebia uma chamada de desenho.

O teste anterior solicitava `area.tag_redraw()` a cada observação, mascarando
a falta de avanço autônomo. Esses pedidos foram removidos. O teste sem eles
reprovou após 12 segundos no primeiro quadro.
[Reprodução](../../build/checks/root-idle-viewport-red/report.html).

Um segundo teste confirmou que Material Preview chamava `Croquis.view_draw`,
iniciando o mesmo pipeline pesado usado em Rendered.
[Reprodução do shading](../../build/checks/root-shading-switch-probe/report.html).

## Correção

O motor solicita o próximo redraw por um timer adiado, após o callback atual
terminar. Cada sessão mantém no máximo um pedido pendente, com referências
fracas para não reter um motor fechado. Trocar motor/fechar região/desregistrar
cancela o timer. O observer do teste não solicita redraws.

`bl_use_eevee_viewport=True` reserva Material Preview ao Eevee nativo. Croquis
continua disponível em Rendered e F12. As fórmulas, sementes, resolução e
efeitos do desenho não foram simplificados nesta correção.

## Validação

- Publicação ociosa após edições de transformação, material, preset e filme;
  duas regiões e fechamento com todos os recursos/timers encerrados.
- Solid e Material Preview sem chamadas de desenho Croquis; retorno a
  Rendered publicando um quadro novo após edição.
- Execução real dessas verificações em Vulkan e OpenGL.
- Doze renders F12: seis presets × opaco/filme, comparação com CPU.
- Build, conferência de cada arquivo do ZIP, instalação em perfil privado,
  F12 e ciclo de registro/desregistro.

Relatórios: [Vulkan](../../build/checks/root-idle-and-shading-fixed-vulkan/report.html),
[OpenGL](../../build/checks/root-idle-and-shading-fixed-opengl/report.html),
[F12](../../build/checks/root-071-f12-regression/report.html),
[pacote](../../build/checks/root-071-package/report.html).

No modelo arquitetônico salvo, aberto num processo separado, a região medida
tinha **1230×952** pixels. O primeiro quadro foi publicado em **8.118 ms**;
uma alteração de intensidade, em **753 ms**. São amostras individuais, não p95
nem medição de scanout do monitor. O hash do arquivo está no manifesto.
[Medição do modelo](../../build/checks/root-real-viewport-idle-fixed/report.html).

O primeiro quadro continua pesado: a maior etapa medida levou 2,52 s e o
maior intervalo entre observações chegou a 4,64 s, incluindo a captura inicial.
O bug de avanço não explica todo o custo. Captura, preparação e traços CPU
precisam ser divididos/otimizados para manter a interface responsiva durante
esse trabalho. A meta geral de 1 s e a integração AgX na viewport permanecem
pendentes, conforme o plano de referência.
