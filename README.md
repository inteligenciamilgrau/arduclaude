# arduclaude_v1

Braço robótico MeArm (MDF cortado a laser) controlado por Arduino Uno + PCA9685,
com duas webcams fazendo a visão. Faz pick-and-place: acha uma peça na mesa,
alinha, pega, levanta e larga dentro de um pote.

Um repo, várias placas — `platformio.ini` já tem ambientes para `uno`, `esp32dev`
e `esp32cam`.

## `<VENV>` — a convenção de caminho

Os exemplos de uso pelo código aparecem assim:

```
PY="<VENV>/Scripts/python.exe"
"$PY" tools/bancada_web.py --porta COM7
```

`<VENV>` é o caminho do **venv de ferramenta compartilhado**, fora deste repo.
Ele é compartilhado de propósito: PlatformIO, OpenCV e Flask aqui são
*ferramenta*, não dependência do projeto. Com dez projetos de Arduino, dez venvs
seria dez instalações do mesmo toolchain.

Para montar o seu:

```
python -m venv /caminho/do/arduino_venv
"/caminho/do/arduino_venv/Scripts/python.exe" -m pip install platformio opencv-python flask pyserial numpy
```

Depois substitua `<VENV>` por esse caminho ao copiar qualquer exemplo. Nada no
código lê o caminho — ele só aparece em docstring.

## Arquitetura: firmware burro, inteligência no PC

O Arduino recebe **linhas de texto** pela serial e executa. Cinemática, visão e
limites mecânicos ficam todos no PC. O firmware só conhece os limites
**elétricos** do servo (500–2500 µs) — os limites **mecânicos**, que dependem de
como o braço foi montado e do que tem em volta, moram do lado de cá.

Isso mantém o firmware pequeno e deixa a parte que muda toda hora num lugar onde
não precisa recompilar e regravar.

Comandos: `ping`, `led on|off`, `status`, `s <canal> <us>` (imediato),
`m <canal> <us> [ms]` (suave), `pos`, `center`, `off`, `scan`, `regs`.

## Ligação

| | |
|---|---|
| PCA9685 ↔ Arduino | I²C: SDA→A4, SCL→A5, VCC→5V, GND→GND |
| Alimentação dos servos | fonte externa 5–6V no **V+** (nunca pelo Arduino) |
| Terra | **comum** entre fonte e Arduino |
| Canais | 15 base, 14 ombro, 13 cotovelo, 12 garra |

`VCC` (lógica) e `V+` (trilho dos servos) são separados. Quatro servos em
movimento puxam mais corrente do que o regulador do Arduino aguenta.

## Ferramentas

**Bancada** — `tools/bancada_web.py` sobe um Flask em `127.0.0.1:5000` com as
duas câmeras ao vivo, chat serial, sliders com limites editáveis e reconexão
automática da porta. A interface fica em `tools/bancada/index.html`.

**Visão** — `visao.py` (sobreposição desenhada no servidor), `plano_mesa.py`
(homografia da mesa a partir de uma placa de 87 mm), `calibrar_base.py` (acha o
eixo de rotação da base por varredura).

**Controle** — `mapear.py` levanta o mapa empírico pose→pixel; `aproximar.py`
minimiza o erro em malha fechada; `subir.py` sobe na vertical compensando;
`entregar.py` leva ao pote; `ir_para.py` inverte o mapa.

**Diagnóstico** — `foto.py`, `localiza.py`, `diff_foto.py`, `medir_angulo.py`,
`varrer.py`, `cmd.py`, `listar_cameras.py` e os `teste_*.py`.

Cada arquivo tem no cabeçalho o *porquê* da decisão que ele carrega, incluindo o
que foi tentado antes e falhou. Vale ler antes de mexer.

## Calibração: leia antes de rodar

**O braço se desloca.** Numa única sessão ele andou duas vezes (19 px e 17,8 px),
uma delas por esbarrar num copo. Quando isso acontece o eixo da base sai do
lugar e tudo que depende dele erra — o cotovelo estoura o curso sem motivo
aparente. Rode `calibrar_base.py` no início da sessão e sempre que o braço bater
em alguma coisa.

**`POST /api/visao` não grava em disco.** Ele muda só a memória do servidor.
Depois de recalibrar, copie `eixo_base`, `tcp_raio` e `tcp_angulo` para a seção
`visao` de `tools/cameras.json` à mão, ou a calibração some no próximo boot.

`tools/mapa_cabeca.json` traz 54 amostras medidas de pose→pixel nas duas
câmeras. Ele é específico desta bancada: se o braço ou as câmeras mudarem de
lugar de vez, refaça com `mapear.py`.

## Segurança

O servidor escuta só em `127.0.0.1` e `/api/enviar` manda string arbitrária para
a serial. Não exponha essa porta na rede.
