/*
 * arduclaude_v1 - Etapa 2: controle de servos via PCA9685
 *
 * Continua sendo firmware "burro": recebe uma linha de texto pela serial,
 * executa e responde. Nomes de junta, cinematica e limites mecanicos ficam
 * no PC - aqui so existe "canal" e "microsegundos".
 *
 * Divisao de responsabilidade dos limites:
 *   firmware -> limite ELETRICO (500..2500us), protege o servo de pulso invalido
 *   PC       -> limite MECANICO (por junta), protege a madeira e as engrenagens
 *
 * Ligacao (I2C, nao SPI):
 *   Uno A4 -> SDA    Uno A5 -> SCL    Uno 5V -> VCC    Uno GND -> GND
 *   fonte externa 5-6V -> bloco verde V+ / GND   (NUNCA no 5V do Arduino)
 *
 * Protocolo (uma linha por comando, case-insensitive):
 *   ping              -> "< pong"
 *   led on|off|<nada> -> LED 13
 *   status            -> estado geral
 *   scan              -> varre o barramento I2C
 *   s <canal> <us>    -> posiciona um servo (ex: "s 0 1500")
 *   pos               -> lista os canais ativos e seus pulsos
 *   center            -> leva os canais JA ATIVOS para 1500us
 *   off [canal]       -> corta o PWM (servo fica solto); sem canal = todos
 *   hb on|off         -> heartbeat automatico
 *   <qualquer>        -> "< eco: <qualquer>"
 *
 * Convencao: "< " e resposta a comando, "> " e fala espontanea da placa.
 */
#include <Arduino.h>
#include <Wire.h>
#include "Pca9685Direto.h"

#ifndef SERIAL_BAUD
#define SERIAL_BAUD 115200
#endif

static const uint8_t  ENDERECO_PCA = 0x40;
static const uint16_t FREQ_SERVO   = 50;     // Hz - padrao de servo hobby

/* O PCA9685 nao tem cristal: usa um oscilador RC interno. O datasheet da NXP
 * especifica 25MHz como valor tipico, mas de chip pra chip esse valor varia.
 * Esse numero entra direto na conversao de microssegundos, entao um valor
 * errado faz "pedir 1500us" virar 1600us de verdade.
 *
 * Nao da pra saber o valor certo sem medir - por isso existe o comando
 * 'medir', que le a saida real com pulseIn() e sugere a correcao. */
static uint32_t oscilador = 25000000UL;
static const uint16_t PULSO_MIN    = 500;    // us - limite eletrico
static const uint16_t PULSO_MAX    = 2500;   // us
static const uint16_t PULSO_CENTRO = 1500;   // us
static const uint8_t  N_CANAIS     = 16;

static const uint32_t INTERVALO_HEARTBEAT = 1000;
static const uint8_t  MAX_LINHA = 48;

static Pca9685Direto pwm(Wire, ENDERECO_PCA);

static uint32_t proximoHeartbeat = 0;
static uint32_t batimentos = 0;
static char     linha[MAX_LINHA];
static uint8_t  usado = 0;
static bool     ledLigado = false;
static bool     heartbeatAtivo = false;
static bool     pcaPresente = false;

// Ultimo pulso comandado por canal. ativo=false significa PWM cortado.
static uint16_t pulso[N_CANAIS];
static bool     ativo[N_CANAIS];

static const uint16_t DURACAO_PADRAO = 600;   // ms
static const uint8_t  PASSO_MS = 20;          // 50Hz: a taxa que o servo amostra

struct Movimento {
  uint16_t de;
  uint16_t para;
  uint32_t inicio;
  uint16_t duracao;
  bool     ativo;
};
static Movimento mov[N_CANAIS];
static uint16_t duracaoPadrao = DURACAO_PADRAO;
static uint32_t proximoPasso = 0;


// --------------------------------------------------------------------------
static void aplicaLed(bool ligado) {
  ledLigado = ligado;
  digitalWrite(LED_BUILTIN, ligado ? HIGH : LOW);
  Serial.print(F("< led "));
  Serial.println(ligado ? F("ON") : F("OFF"));
}

static void imprimeHex(uint8_t v) {
  if (v < 16) Serial.print('0');
  Serial.print(v, HEX);
}

/* O driver desabilita o endereco de broadcast All Call (0x70). O endereco
 * individual 0x40 e a confirmacao relevante depois da inicializacao. */
static void escaneiaI2C() {
  Serial.println(F("< scan: varrendo 0x01..0x7E ..."));
  uint8_t achados = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      achados++;
      Serial.print(F("< scan:   0x"));
      imprimeHex(addr);
      if (addr == 0x70)                      Serial.print(F("  <- All Call (se habilitado)"));
      else if (addr >= 0x40 && addr <= 0x7F) Serial.print(F("  <- faixa do PCA9685"));
      Serial.println();
    }
  }
  if (achados == 0) {
    Serial.println(F("< scan: NADA respondeu."));
    Serial.println(F("< scan: confira SDA=A4, SCL=A5, VCC=5V, GND comum."));
  } else {
    Serial.print(F("< scan: "));
    Serial.print(achados);
    Serial.println(F(" endereco(s) respondendo."));
  }
}

static bool detectaPCA() {
  return pwm.conectado();
}

static void imprimeErroPca(const __FlashStringHelper *operacao) {
  Serial.print(F("< erro I2C em "));
  Serial.print(operacao);
  Serial.print(F(": codigo "));
  Serial.println(pwm.ultimoErro());
}

// --------------------------------------------------------------------------
// Servos
// --------------------------------------------------------------------------
static bool cortaCanal(uint8_t ch) {
  mov[ch].ativo = false;          // solta o canal: nao faz sentido continuar a rampa
  if (!pwm.cortaCanal(ch)) return false;
  ativo[ch] = false;
  return true;
}

static bool posiciona(uint8_t ch, uint16_t us) {
  if (!pwm.escreveMicrossegundos(ch, us)) return false;
  pulso[ch] = us;
  ativo[ch] = true;
  return true;
}

/* ------------------------------------------------------------------------
 * Movimento suave
 *
 * Um "s <ch> <us>" manda o servo para o alvo na velocidade maxima dele: o
 * braco salta, sacode a estrutura e a inercia faz a ponta oscilar depois de
 * parar. Interpolar resolve, mas tem de ser AQUI e nao no PC - interpolar
 * pela serial exigiria dezenas de comandos por segundo, e o jitter da serial
 * viraria trepidacao no movimento. No firmware a cadencia e regular.
 *
 * A curva e suavestep (3t^2 - 2t^3): comeca e termina com velocidade ZERO,
 * entao nao ha tranco na largada nem na chegada. Uma rampa linear removeria
 * o salto mas deixaria o solavanco nas duas pontas.
 *
 * Cada canal tem seu proprio interpolador, entao varios "m" disparados
 * juntos com a mesma duracao chegam juntos - movimento coordenado de graca.
 * ---------------------------------------------------------------------- */
static void iniciaMovimento(uint8_t ch, uint16_t alvo, uint16_t ms) {
  if (ms == 0) {                 // duracao zero = salto, comportamento antigo
    mov[ch].ativo = false;
    posiciona(ch, alvo);
    return;
  }
  mov[ch].de      = ativo[ch] ? pulso[ch] : alvo;   // canal solto: sem rampa
  mov[ch].para    = alvo;
  mov[ch].inicio  = millis();
  mov[ch].duracao = ms;
  mov[ch].ativo   = true;
  if (!ativo[ch]) posiciona(ch, alvo);
}

static void atualizaMovimentos() {
  uint32_t agora = millis();
  if (agora < proximoPasso) return;
  proximoPasso = agora + PASSO_MS;

  for (uint8_t ch = 0; ch < N_CANAIS; ch++) {
    if (!mov[ch].ativo) continue;
    uint32_t decorrido = agora - mov[ch].inicio;
    if (decorrido >= mov[ch].duracao) {
      posiciona(ch, mov[ch].para);
      mov[ch].ativo = false;
      continue;
    }
    // t em milesimos evita ponto flutuante no AVR
    uint32_t t = (decorrido * 1000UL) / mov[ch].duracao;          // 0..1000
    uint32_t s = (3UL * t * t) / 1000UL - (2UL * t * t * t) / 1000000UL;
    int32_t d = (int32_t)mov[ch].para - (int32_t)mov[ch].de;
    posiciona(ch, (uint16_t)((int32_t)mov[ch].de + (d * (int32_t)s) / 1000L));
  }
}

static bool algumMovimentoAtivo() {
  for (uint8_t ch = 0; ch < N_CANAIS; ch++) if (mov[ch].ativo) return true;
  return false;
}

/* "m <canal> <us> [ms]" - move suave. Sem ms, usa a duracao padrao. */
static bool comandoMover(const char *cmd) {
  const char *p = cmd + 1;
  char *fim;
  long ch = strtol(p, &fim, 10);
  if (fim == p) return false;
  const char *p2 = fim;
  long us = strtol(p2, &fim, 10);
  if (fim == p2) return false;
  const char *p3 = fim;
  long ms = strtol(p3, &fim, 10);
  if (fim == p3) ms = duracaoPadrao;

  if (ch < 0 || ch >= N_CANAIS) {
    Serial.println(F("< erro: canal fora de 0..15"));
    return true;
  }
  if (!pcaPresente) {
    Serial.println(F("< erro: PCA9685 nao detectado"));
    return true;
  }
  uint16_t alvo = (uint16_t)constrain(us, (long)PULSO_MIN, (long)PULSO_MAX);
  ms = constrain(ms, 0L, 10000L);
  iniciaMovimento((uint8_t)ch, alvo, (uint16_t)ms);
  Serial.print(F("< mover canal ")); Serial.print(ch);
  Serial.print(F(" -> "));           Serial.print(alvo);
  Serial.print(F("us em "));         Serial.print(ms);
  Serial.println(F("ms"));
  return true;
}

/* "s <canal> <us>" - devolve false se a sintaxe nao bater. */
static bool comandoServo(const char *cmd) {
  const char *p = cmd + 1;
  char *fim;

  long ch = strtol(p, &fim, 10);
  if (fim == p) return false;
  const char *p2 = fim;
  long us = strtol(p2, &fim, 10);
  if (fim == p2) return false;

  if (ch < 0 || ch >= N_CANAIS) {
    Serial.print(F("< erro: canal fora de 0..15 -> "));
    Serial.println(ch);
    return true;
  }
  if (!pcaPresente) {
    Serial.println(F("< erro: PCA9685 nao detectado - rode 'scan'"));
    return true;
  }

  uint16_t alvo = (uint16_t)constrain(us, (long)PULSO_MIN, (long)PULSO_MAX);
  mov[ch].ativo = false;          // comando direto cancela a rampa em curso
  if (alvo != us) {
    Serial.print(F("< aviso: "));
    Serial.print(us);
    Serial.print(F("us fora do limite eletrico, limitado a "));
    Serial.print(alvo);
    Serial.println(F("us"));
  }

  if (!posiciona((uint8_t)ch, alvo)) {
    imprimeErroPca(F("servo"));
    return true;
  }
  Serial.print(F("< servo "));
  Serial.print(ch);
  Serial.print(F(" = "));
  Serial.print(alvo);
  Serial.println(F("us"));
  return true;
}

/* "raw <canal> <conta>" - escreve a contagem de 12 bits direto, sem passar
 * pela conversao de microsegundos. Serve pra isolar problema: se o raw se
 * comporta certo e o 's' nao, a culpa e da conta de us, nao do chip. */
static void comandoRaw(const char *cmd) {
  const char *p = cmd + 3;
  char *fim;
  long ch = strtol(p, &fim, 10);
  if (fim == p) { Serial.println(F("< erro: use 'raw <canal> <0..4095>'")); return; }
  const char *p2 = fim;
  long conta = strtol(p2, &fim, 10);
  if (fim == p2) { Serial.println(F("< erro: use 'raw <canal> <0..4095>'")); return; }

  if (ch < 0 || ch >= N_CANAIS) { Serial.println(F("< erro: canal fora de 0..15")); return; }
  if (!pcaPresente)             { Serial.println(F("< erro: PCA9685 ausente")); return; }

  conta = constrain(conta, 0L, 4095L);
  if (!pwm.escreveContagem((uint8_t)ch, 0, (uint16_t)conta)) {
    imprimeErroPca(F("raw"));
    return;
  }
  ativo[ch] = true;
  Serial.print(F("< raw: canal ")); Serial.print(ch);
  Serial.print(F(" = "));           Serial.print(conta);
  Serial.println(F("/4095"));
}

static bool leRegistro(uint8_t reg, uint8_t &valor) {
  return pwm.leRegistro(reg, valor);
}

/* "regs [canal]" - le de volta o que o chip realmente tem programado.
 *
 * Separa duas hipoteses que se confundem facil:
 *   - se a CONTAGEM do canal estiver errada (nao bate com us*0.2048),
 *     o bug esta na conta de microsegundos da biblioteca;
 *   - se a contagem estiver certa mas o servo nao obedecer,
 *     sobra o PRESCALE / oscilador, que define quanto tempo vale cada conta.
 */
static void mostraRegistros(const char *cmd) {
  if (!pcaPresente) { Serial.println(F("< erro: PCA9685 ausente")); return; }

  uint8_t mode1, mode2, pre;
  if (!leRegistro(0x00, mode1) || !leRegistro(0x01, mode2) ||
      !leRegistro(0xFE, pre)) {
    imprimeErroPca(F("leitura de registradores"));
    return;
  }

  Serial.print(F("< regs: MODE1=0x")); imprimeHex(mode1);
  Serial.print(F(" MODE2=0x"));        imprimeHex(mode2);
  Serial.print(F(" PRESCALE="));       Serial.println(pre);

  if (pre == 0 || pre == 0xFF) {
    Serial.println(F("< regs: PRESCALE invalido - configuracao nao aplicada"));
    return;
  }

  uint32_t divisor = 4096UL * ((uint32_t)pre + 1);
  Serial.print(F("< regs: freq implicita = "));
  Serial.print(oscilador / divisor);
  Serial.print(F(" Hz (assumindo osc="));
  Serial.print(oscilador);
  Serial.println(F(")"));

  // qual oscilador faria ESTE prescale dar exatamente a frequencia alvo
  Serial.print(F("< regs: osc que daria "));
  Serial.print(FREQ_SERVO);
  Serial.print(F("Hz = "));
  Serial.println(divisor * FREQ_SERVO);

  const char *p = cmd + 4;
  char *fim;
  long ch = strtol(p, &fim, 10);
  if (fim == p || ch < 0 || ch >= N_CANAIS) return;

  uint8_t base = 0x06 + 4 * (uint8_t)ch;
  uint8_t onL, onH, offL, offH;
  if (!leRegistro(base, onL) || !leRegistro(base + 1, onH) ||
      !leRegistro(base + 2, offL) || !leRegistro(base + 3, offH)) {
    imprimeErroPca(F("leitura do canal"));
    return;
  }
  uint16_t on  = (uint16_t)onL  | ((uint16_t)(onH & 0x0F) << 8);
  uint16_t off = (uint16_t)offL | ((uint16_t)(offH & 0x0F) << 8);

  Serial.print(F("< regs: canal ")); Serial.print(ch);
  Serial.print(F(" ON="));  Serial.print(on);
  Serial.print(F(" OFF=")); Serial.print(off);
  if (offH & 0x10) {
    Serial.println(F(" -> FULL_OFF (sem PWM)"));
    return;
  }
  Serial.print(F(" -> "));  Serial.print(off - on);
  Serial.println(F(" contas de 4096"));

  // quanto isso vale em us, se o periodo for realmente 1/FREQ_SERVO
  uint32_t esperado = (uint32_t)(off - on) * (1000000UL / FREQ_SERVO) / 4096UL;
  Serial.print(F("< regs: isso da "));
  Serial.print(esperado);
  Serial.print(F("us se o periodo for mesmo "));
  Serial.print(1000000UL / FREQ_SERVO);
  Serial.println(F("us"));
}

static void aplicaOscilador(uint32_t hz) {
  if (hz < 20000000UL || hz > 32000000UL) {
    Serial.println(F("< erro: osc plausivel fica entre 20000000 e 32000000"));
    return;
  }
  if (!pcaPresente) { Serial.println(F("< erro: PCA9685 ausente")); return; }
  if (!pwm.configuraTempo(hz, FREQ_SERVO)) {
    imprimeErroPca(F("configuracao do oscilador"));
    return;
  }
  oscilador = hz;
  Serial.print(F("< osc: "));
  Serial.print(oscilador);
  Serial.println(F(" Hz aplicado"));
  Serial.println(F("< osc: os servos podem dar um tranco - o chip dorme e acorda"));
}

/* "medir <pino>" - le com pulseIn() o que esta REALMENTE saindo do PCA9685.
 * Precisa de um jumper de uma saida PWM ate um pino digital do Uno.
 * Use um canal vazio (ex: 0) pra nada se mexer durante a medicao. */
static void medePulso(const char *cmd) {
  const char *p = cmd + 5;
  char *fim;
  long pino = strtol(p, &fim, 10);
  if (fim == p)              { Serial.println(F("< erro: use 'medir <pino>' (ex: medir 2)")); return; }
  if (pino < 2 || pino > 12) { Serial.println(F("< erro: escolha um pino digital de 2 a 12")); return; }

  pinMode((uint8_t)pino, INPUT);

  uint32_t somaAlto = 0, somaPeriodo = 0;
  uint8_t n = 0;
  for (uint8_t i = 0; i < 8; i++) {
    uint32_t alto  = pulseIn((uint8_t)pino, HIGH, 60000UL);
    uint32_t baixo = pulseIn((uint8_t)pino, LOW,  60000UL);
    if (alto > 0 && baixo > 0) { somaAlto += alto; somaPeriodo += alto + baixo; n++; }
  }

  if (n == 0) {
    Serial.println(F("< medir: nenhum pulso detectado."));
    Serial.println(F("< medir: confira o jumper e ative o canal antes (ex: 's 0 1500')"));
    return;
  }

  uint32_t alto    = somaAlto / n;
  uint32_t periodo = somaPeriodo / n;
  uint32_t freqM   = 1000000000UL / periodo;   // frequencia em milihertz

  Serial.print(F("< medir: pulso real = ")); Serial.print(alto);    Serial.println(F(" us"));
  Serial.print(F("< medir: periodo    = ")); Serial.print(periodo); Serial.println(F(" us"));
  Serial.print(F("< medir: frequencia = "));
  Serial.print(freqM / 1000); Serial.print('.'); Serial.print((freqM % 1000) / 100);
  Serial.print(F(" Hz  (alvo "));
  Serial.print(FREQ_SERVO); Serial.println(F(" Hz)"));

  /* Se a saida esta em 46Hz quando pedimos 50Hz, o oscilador real e 46/50 do
   * que assumimos. Divide por 1000 antes de multiplicar pra nao estourar 32 bits. */
  uint32_t sugestao = (oscilador / 1000UL) * freqM / FREQ_SERVO;
  Serial.print(F("< medir: osc atual    = ")); Serial.println(oscilador);
  Serial.print(F("< medir: osc sugerido = ")); Serial.println(sugestao);
  Serial.println(F("< medir: aplique com 'osc <valor>' e meca de novo pra conferir"));
}

static void listaPosicoes() {
  uint8_t n = 0;
  for (uint8_t ch = 0; ch < N_CANAIS; ch++) {
    if (ativo[ch]) {
      Serial.print(F("< pos: canal "));
      Serial.print(ch);
      Serial.print(F(" = "));
      Serial.print(pulso[ch]);
      Serial.println(F("us"));
      n++;
    }
  }
  if (n == 0) Serial.println(F("< pos: nenhum canal ativo (todos soltos)"));
}

/* Centraliza apenas o que ja foi comandado - nao sai movendo canal que
 * o usuario nunca tocou, que pode ter qualquer coisa ligada nele. */
static void centraliza() {
  uint8_t n = 0;
  uint8_t falhas = 0;
  for (uint8_t ch = 0; ch < N_CANAIS; ch++) {
    if (ativo[ch]) {
      if (posiciona(ch, PULSO_CENTRO)) n++;
      else falhas++;
    }
  }
  Serial.print(F("< center: "));
  Serial.print(n);
  Serial.println(n == 0 ? F(" canais (nenhum ativo ainda)") : F(" canais em 1500us"));
  if (falhas > 0) imprimeErroPca(F("center"));
}

static void desliga(const char *cmd) {
  const char *p = cmd + 3;
  char *fim;
  long ch = strtol(p, &fim, 10);

  if (fim != p) {
    if (ch < 0 || ch >= N_CANAIS) {
      Serial.println(F("< erro: canal fora de 0..15"));
      return;
    }
    if (!cortaCanal((uint8_t)ch)) {
      imprimeErroPca(F("off"));
      return;
    }
    Serial.print(F("< off: canal "));
    Serial.print(ch);
    Serial.println(F(" solto"));
  } else {
    uint8_t cortados = 0;
    for (uint8_t c = 0; c < N_CANAIS; c++) {
      if (cortaCanal(c)) cortados++;
      else break;
    }
    if (cortados == N_CANAIS) Serial.println(F("< off: todos os canais soltos"));
    else imprimeErroPca(F("off todos"));
  }
}

// --------------------------------------------------------------------------
static void mostraStatus() {
  Serial.print(F("< status led="));
  Serial.print(ledLigado ? F("ON") : F("OFF"));
  Serial.print(F(" pca="));
  Serial.print(pcaPresente ? F("OK") : F("AUSENTE"));
  Serial.print(F(" osc="));
  Serial.print(oscilador);
  Serial.print(F(" prescale="));
  Serial.print(pwm.prescale());
  Serial.print(F(" vel="));
  Serial.print(duracaoPadrao);
  Serial.print(F("ms"));
  Serial.print(F(" movendo="));
  Serial.print(algumMovimentoAtivo() ? F("SIM") : F("nao"));
  Serial.print(F(" heartbeat="));
  Serial.print(heartbeatAtivo ? F("ON") : F("OFF"));
  Serial.print(F(" uptime="));
  Serial.print(millis() / 1000);
  Serial.println(F("s"));
}

static void banner() {
  Serial.println();
  Serial.println(F("> ========================================"));
  Serial.println(F(">  arduclaude_v1 :: servos PCA9685"));
  Serial.print(F(">  build : ")); Serial.print(F(__DATE__));
  Serial.print(F(" "));           Serial.println(F(__TIME__));
  Serial.print(F(">  PCA9685 em 0x40: "));
  Serial.println(pcaPresente ? F("detectado") : F("NAO detectado"));
  Serial.println(F(">  todos os canais iniciam SOLTOS (sem PWM)"));
  Serial.println(F(">  comandos: s <ch> <us> | pos | center | off [ch]"));
  Serial.println(F(">            m <ch> <us> [ms] | vel <ms>"));
  Serial.println(F(">            raw <ch> <0..4095> | osc <hz> | medir <pino>"));
  Serial.println(F(">            scan | status | led | ping | hb on|off"));
  Serial.println(F("> ========================================"));
}

static void executa(const char *cmd) {
  if (strcasecmp(cmd, "ping") == 0) {
    Serial.println(F("< pong"));
  } else if (strcasecmp(cmd, "led on") == 0) {
    aplicaLed(true);
  } else if (strcasecmp(cmd, "led off") == 0) {
    aplicaLed(false);
  } else if (strcasecmp(cmd, "led") == 0) {
    aplicaLed(!ledLigado);
  } else if (strcasecmp(cmd, "status") == 0) {
    mostraStatus();
  } else if (strcasecmp(cmd, "scan") == 0) {
    escaneiaI2C();
    const bool detectadoAgora = detectaPCA();
    if (detectadoAgora && !pcaPresente) {
      // Se a placa foi reconectada, inicializa novamente e nasce em FULL_OFF.
      pcaPresente = pwm.begin(oscilador, FREQ_SERVO);
    } else {
      pcaPresente = detectadoAgora;
    }
  } else if (strcasecmp(cmd, "pos") == 0) {
    listaPosicoes();
  } else if (strcasecmp(cmd, "center") == 0) {
    centraliza();
  } else if (strncasecmp(cmd, "off", 3) == 0 &&
             (cmd[3] == '\0' || cmd[3] == ' ')) {
    desliga(cmd);
  } else if (strncasecmp(cmd, "raw ", 4) == 0) {
    comandoRaw(cmd);
  } else if (strncasecmp(cmd, "osc ", 4) == 0) {
    aplicaOscilador(strtoul(cmd + 4, NULL, 10));
  } else if (strncasecmp(cmd, "medir", 5) == 0) {
    medePulso(cmd);
  } else if (strncasecmp(cmd, "regs", 4) == 0) {
    mostraRegistros(cmd);
  } else if ((cmd[0] == 'm' || cmd[0] == 'M') && cmd[1] == ' ' &&
             comandoMover(cmd)) {
    /* tratado em comandoMover */
  } else if (strncasecmp(cmd, "vel ", 4) == 0) {
    long ms = strtol(cmd + 4, NULL, 10);
    duracaoPadrao = (uint16_t)constrain(ms, 0L, 10000L);
    Serial.print(F("< vel: duracao padrao = "));
    Serial.print(duracaoPadrao);
    Serial.println(F("ms (0 = salto imediato)"));
  } else if ((cmd[0] == 's' || cmd[0] == 'S') && cmd[1] == ' ' &&
             comandoServo(cmd)) {
    /* tratado em comandoServo */
  } else if (strcasecmp(cmd, "hb on") == 0) {
    heartbeatAtivo = true;
    proximoHeartbeat = millis() + INTERVALO_HEARTBEAT;
    Serial.println(F("< heartbeat ON"));
  } else if (strcasecmp(cmd, "hb off") == 0) {
    heartbeatAtivo = false;
    Serial.println(F("< heartbeat OFF"));
  } else if (cmd[0] != '\0') {
    Serial.print(F("< eco: "));
    Serial.println(cmd);
  }
}

static void lerSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (usado > 0) {
        linha[usado] = '\0';
        executa(linha);
        usado = 0;
      }
    } else if (usado < MAX_LINHA - 1) {
      linha[usado++] = c;
    }
  }
}

void setup() {
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  for (uint8_t ch = 0; ch < N_CANAIS; ch++) {
    pulso[ch] = PULSO_CENTRO;
    ativo[ch] = false;
  }

  Serial.begin(SERIAL_BAUD);
  while (!Serial) { ; }

  // O proprio begin corta os 16 canais antes de acordar o clock.
  pcaPresente = pwm.begin(oscilador, FREQ_SERVO);

  banner();
  if (!pcaPresente) imprimeErroPca(F("inicializacao"));
}

void loop() {
  lerSerial();
  atualizaMovimentos();

  if (heartbeatAtivo && millis() >= proximoHeartbeat) {
    proximoHeartbeat = millis() + INTERVALO_HEARTBEAT;
    batimentos++;
    Serial.print(F("> heartbeat #")); Serial.print(batimentos);
    Serial.print(F("  uptime="));     Serial.print(millis() / 1000);
    Serial.println(F("s"));
  }
}
