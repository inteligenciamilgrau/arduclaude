"""Testes sem hardware para abertura da garra e referencia meArm/PCA9685."""
import importlib
import os
import sys
import unittest

# tools/cmd.py e uma ferramenta do projeto, mas o Flask tambem carrega o
# modulo `cmd` da biblioteca padrao. Precarrega o modulo correto para o teste.
_PASTA_TOOLS = os.path.dirname(os.path.abspath(__file__))
_CAMINHOS_TOOLS = [p for p in sys.path if os.path.abspath(p) == _PASTA_TOOLS]
sys.path[:] = [p for p in sys.path if os.path.abspath(p) != _PASTA_TOOLS]
importlib.import_module("cmd")
sys.path[:0] = _CAMINHOS_TOOLS

from bancada_web import (
    Cameras,
    abertura_para_pulso,
    calcula_limites_angulares,
    carrega_juntas,
    criar_app,
    pulso_para_abertura,
)


class LinkFalso:
    porta = "TESTE"
    led = False
    erro = None
    conectado = True

    def __init__(self):
        self.comandos = []

    def enviar(self, comando):
        self.comandos.append(comando)
        return True

    def desde(self, _seq):
        return []


class ControleGarraTest(unittest.TestCase):
    def setUp(self):
        self.garra = carrega_juntas()["juntas"]["garra"]

    def test_extremos_fisicos_medidos(self):
        self.assertEqual(abertura_para_pulso(self.garra, 160), 1620)
        self.assertEqual(abertura_para_pulso(self.garra, 90), 1960)

    def test_sentido_e_invertido(self):
        self.assertGreater(
            abertura_para_pulso(self.garra, 90),
            abertura_para_pulso(self.garra, 160),
        )

    def test_meio_do_curso(self):
        self.assertEqual(abertura_para_pulso(self.garra, 125), 1790)
        self.assertAlmostEqual(pulso_para_abertura(self.garra, 1790), 125.0)

    def test_extensao_controlada_ate_180_graus(self):
        garra = dict(self.garra)
        garra.update({"min_us": 1523, "max_us": 1960})
        self.assertEqual(abertura_para_pulso(garra, 180), 1523)
        self.assertEqual(abertura_para_pulso(garra, 200), 1523)

    def test_limites_salvos_controlam_extremos_angulares(self):
        limite_fechado, limite_aberto = calcula_limites_angulares(self.garra)
        self.assertEqual(
            abertura_para_pulso(self.garra, limite_aberto + 100),
            self.garra["min_us"],
        )
        self.assertEqual(
            abertura_para_pulso(self.garra, limite_fechado - 100),
            self.garra["max_us"],
        )

    def test_limites_ficam_dentro_da_referencia_mearm(self):
        ref = self.garra["referencia"]
        self.assertGreaterEqual(self.garra["aberto_us"], ref["aberto_us_aprox"])
        self.assertLessEqual(self.garra["fechado_us"], ref["fechado_us_aprox"])

    def test_api_converte_abertura_sem_hardware(self):
        link = LinkFalso()
        cliente = criar_app(link, Cameras()).test_client()

        resposta = cliente.post(
            "/api/servo", json={"junta": "garra", "abertura_deg": 160}
        )

        self.assertEqual(resposta.status_code, 200)
        self.assertEqual(resposta.get_json()["us"], 1620)
        self.assertEqual(link.comandos, ["s 12 1620"])

    def test_api_permite_teto_de_teste_sem_hardware(self):
        link = LinkFalso()
        cliente = criar_app(link, Cameras()).test_client()
        _, limite_aberto = calcula_limites_angulares(self.garra)

        resposta = cliente.post(
            "/api/servo", json={"junta": "garra", "abertura_deg": limite_aberto}
        )

        self.assertEqual(resposta.status_code, 200)
        self.assertEqual(resposta.get_json()["us"], self.garra["min_us"])
        self.assertEqual(link.comandos, [f"s 12 {self.garra['min_us']}"])

    def test_api_envia_angulo_extrapolado_ao_link_serial_falso(self):
        link = LinkFalso()
        cliente = criar_app(link, Cameras()).test_client()
        _, limite_aberto = calcula_limites_angulares(self.garra)
        alvo = min(200.0, limite_aberto)
        esperado_us = abertura_para_pulso(self.garra, alvo)

        resposta = cliente.post(
            "/api/servo", json={"junta": "garra", "abertura_deg": alvo}
        )

        self.assertEqual(resposta.status_code, 200)
        self.assertEqual(resposta.get_json()["us"], esperado_us)
        self.assertEqual(link.comandos, [f"s 12 {esperado_us}"])


if __name__ == "__main__":
    unittest.main()
