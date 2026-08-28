#include "Pca9685Direto.h"

Pca9685Direto::Pca9685Direto(TwoWire &wire, uint8_t endereco)
    : _wire(wire),
      _endereco(endereco),
      _ultimoErro(OK),
      _prescale(0),
      _osciladorHz(0),
      _frequenciaHz(0) {}

bool Pca9685Direto::begin(uint32_t osciladorHz, uint16_t frequenciaHz) {
  _wire.begin();

  // No Arduino AVR o timeout do Wire vem desativado por padrao. Com ele
  // habilitado, SDA/SCL presos nao congelam para sempre a interface serial.
#if defined(WIRE_HAS_TIMEOUT)
  _wire.setWireTimeout(5000UL, true);
#endif

  if (!conectado()) return false;

  // A escrita dos quatro bytes de cada canal usa AUTO-INCREMENT. Ativamos
  // esse recurso com o oscilador dormindo, antes de tocar nos canais. Usar
  // um MODE1 conhecido tambem elimina flags antigas de ALLCALL, subenderecos
  // e clock externo que outro firmware possa ter deixado ligadas.
  const uint8_t dormindo = (uint8_t)(MODE1_AI | MODE1_SLEEP);
  if (!escreveRegistro(REG_MODE1, dormindo)) return false;

  // O PCA pode ter ficado configurado por um firmware anterior. Cortar cada
  // canal antes de mexer no clock evita um salto de posicao durante o boot.
  for (uint8_t canal = 0; canal < 16; canal++) {
    if (!cortaCanal(canal)) return false;
  }

  // Saida totem-pole, configuracao recomendada para entrada de sinal de servo.
  if (!escreveRegistro(REG_MODE2, MODE2_OUTDRV)) return false;

  return configuraTempo(osciladorHz, frequenciaHz);
}

bool Pca9685Direto::conectado() {
  _wire.beginTransmission(_endereco);
  const uint8_t erro = _wire.endTransmission();
  defineErro(erro);
  return erro == 0;
}

uint8_t Pca9685Direto::calculaPrescale(uint32_t osciladorHz,
                                       uint16_t frequenciaHz) {
  if (osciladorHz == 0 || frequenciaHz == 0) return 0;

  const uint32_t denominador = 4096UL * (uint32_t)frequenciaHz;
  uint32_t divisor = (osciladorHz + denominador / 2UL) / denominador;
  if (divisor < 4UL) divisor = 4UL;
  if (divisor > 256UL) divisor = 256UL;
  return (uint8_t)(divisor - 1UL);
}

uint16_t Pca9685Direto::microssegundosParaContagem(uint16_t pulsoUs,
                                                   uint32_t osciladorHz,
                                                   uint8_t prescale) {
  const uint64_t numerador = (uint64_t)pulsoUs * (uint64_t)osciladorHz;
  const uint64_t denominador =
      1000000ULL * ((uint64_t)prescale + 1ULL);
  if (denominador == 0) return 0;

  uint64_t contas = (numerador + denominador / 2ULL) / denominador;
  if (contas < 1ULL) contas = 1ULL;
  if (contas > 4095ULL) contas = 4095ULL;
  return (uint16_t)contas;
}

bool Pca9685Direto::configuraTempo(uint32_t osciladorHz,
                                   uint16_t frequenciaHz) {
  if (osciladorHz == 0 || frequenciaHz == 0) {
    defineErro(ARGUMENTO_INVALIDO);
    return false;
  }

  const uint8_t novoPrescale = calculaPrescale(osciladorHz, frequenciaHz);
  // MODE1 conhecido: auto-incremento ligado; clock externo, subenderecos e
  // ALLCALL desligados. Apenas o endereco configurado controla esta placa.
  const uint8_t acordado = MODE1_AI;
  const uint8_t dormindo = (uint8_t)(acordado | MODE1_SLEEP);

  // O datasheet exige SLEEP para escrever PRE_SCALE.
  if (!escreveRegistro(REG_MODE1, dormindo)) return false;
  if (!escreveRegistro(REG_PRESCALE, novoPrescale)) return false;
  if (!escreveRegistro(REG_MODE1, acordado)) return false;

  // O oscilador precisa de no maximo 500us para estabilizar.
  delay(1);
  if (!escreveRegistro(REG_MODE1, (uint8_t)(acordado | MODE1_RESTART))) {
    return false;
  }

  _osciladorHz = osciladorHz;
  _frequenciaHz = frequenciaHz;
  _prescale = novoPrescale;
  defineErro(OK);
  return true;
}

bool Pca9685Direto::escreveMicrossegundos(uint8_t canal,
                                          uint16_t pulsoUs) {
  if (_osciladorHz == 0 || _frequenciaHz == 0) {
    defineErro(ARGUMENTO_INVALIDO);
    return false;
  }
  const uint16_t contas =
      microssegundosParaContagem(pulsoUs, _osciladorHz, _prescale);
  return escreveContagem(canal, 0, contas);
}

bool Pca9685Direto::escreveContagem(uint8_t canal, uint16_t liga,
                                    uint16_t desliga) {
  if (canal >= 16 || liga > 4095 || desliga > 4095) {
    defineErro(ARGUMENTO_INVALIDO);
    return false;
  }

  const uint8_t dados[4] = {
      (uint8_t)(liga & 0xFF), (uint8_t)((liga >> 8) & 0x0F),
      (uint8_t)(desliga & 0xFF), (uint8_t)((desliga >> 8) & 0x0F)};
  return escreveBloco((uint8_t)(REG_LED0_ON_L + 4U * canal), dados, 4);
}

bool Pca9685Direto::cortaCanal(uint8_t canal) {
  if (canal >= 16) {
    defineErro(ARGUMENTO_INVALIDO);
    return false;
  }
  const uint8_t dados[4] = {0, 0, 0, LED_FULL_OFF};
  return escreveBloco((uint8_t)(REG_LED0_ON_L + 4U * canal), dados, 4);
}

bool Pca9685Direto::leRegistro(uint8_t registro, uint8_t &valor) {
  _wire.beginTransmission(_endereco);
  if (_wire.write(registro) != 1) {
    defineErro(ARGUMENTO_INVALIDO);
    return false;
  }

  const uint8_t erro = _wire.endTransmission(false);
  if (erro != 0) {
    defineErro(erro);
    return false;
  }

  const uint8_t recebidos = _wire.requestFrom(_endereco, (uint8_t)1);
  if (recebidos != 1 || !_wire.available()) {
    defineErro(RESPOSTA_CURTA);
    return false;
  }

  valor = (uint8_t)_wire.read();
  defineErro(OK);
  return true;
}

bool Pca9685Direto::escreveRegistro(uint8_t registro, uint8_t valor) {
  return escreveBloco(registro, &valor, 1);
}

bool Pca9685Direto::escreveBloco(uint8_t registro, const uint8_t *dados,
                                 uint8_t tamanho) {
  _wire.beginTransmission(_endereco);
  if (_wire.write(registro) != 1 || _wire.write(dados, tamanho) != tamanho) {
    defineErro(ARGUMENTO_INVALIDO);
    return false;
  }

  const uint8_t erro = _wire.endTransmission();
  defineErro(erro);
  return erro == 0;
}
