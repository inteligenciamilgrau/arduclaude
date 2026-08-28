#pragma once

#include <Arduino.h>
#include <Wire.h>

/*
 * Driver minimo do PCA9685.
 *
 * A ideia aqui e deixar visiveis as poucas operacoes necessarias para servo,
 * sem depender de uma camada externa que esconda prescaler, arredondamentos
 * ou erros do barramento I2C.
 */
class Pca9685Direto {
 public:
  enum Erro : uint8_t {
    OK = 0,
    RESPOSTA_CURTA = 0xF0,
    ARGUMENTO_INVALIDO = 0xF1
  };

  Pca9685Direto(TwoWire &wire, uint8_t endereco);

  // Inicializa o barramento, corta todos os canais e configura a frequencia.
  bool begin(uint32_t osciladorHz, uint16_t frequenciaHz);
  bool conectado();

  bool configuraTempo(uint32_t osciladorHz, uint16_t frequenciaHz);
  bool escreveMicrossegundos(uint8_t canal, uint16_t pulsoUs);
  bool escreveContagem(uint8_t canal, uint16_t liga, uint16_t desliga);
  bool cortaCanal(uint8_t canal);

  bool leRegistro(uint8_t registro, uint8_t &valor);

  uint8_t ultimoErro() const { return _ultimoErro; }
  uint8_t prescale() const { return _prescale; }
  uint32_t osciladorHz() const { return _osciladorHz; }
  uint16_t frequenciaHz() const { return _frequenciaHz; }

  static uint8_t calculaPrescale(uint32_t osciladorHz, uint16_t frequenciaHz);
  static uint16_t microssegundosParaContagem(uint16_t pulsoUs,
                                             uint32_t osciladorHz,
                                             uint8_t prescale);

 private:
  static const uint8_t REG_MODE1 = 0x00;
  static const uint8_t REG_MODE2 = 0x01;
  static const uint8_t REG_LED0_ON_L = 0x06;
  static const uint8_t REG_PRESCALE = 0xFE;

  static const uint8_t MODE1_RESTART = 0x80;
  static const uint8_t MODE1_AI = 0x20;
  static const uint8_t MODE1_SLEEP = 0x10;
  static const uint8_t MODE2_OUTDRV = 0x04;
  static const uint8_t LED_FULL_OFF = 0x10;

  bool escreveRegistro(uint8_t registro, uint8_t valor);
  bool escreveBloco(uint8_t registro, const uint8_t *dados, uint8_t tamanho);
  void defineErro(uint8_t erro) { _ultimoErro = erro; }

  TwoWire &_wire;
  uint8_t _endereco;
  uint8_t _ultimoErro;
  uint8_t _prescale;
  uint32_t _osciladorHz;
  uint16_t _frequenciaHz;
};
