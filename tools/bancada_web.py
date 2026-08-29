"""
Bancada web do arduclaude_v1 - camera + LED 13 + chat serial.

Este e o "cerebro no PC": o Arduino apenas recebe linha de texto e responde.
Aqui ficam a captura de video, o servidor HTTP e o estado da sessao.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/bancada_web.py --porta COM7 --cam 1

ATENCAO: a porta serial e exclusiva. Feche o `pio device monitor` antes,
senao a conexao falha com "Access is denied".
"""
import argparse
import json
import os
import threading
import time
from collections import deque

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import serial

import visao as mod_visao
from flask import Flask, Response, jsonify, request, send_from_directory

AQUI = os.path.dirname(os.path.abspath(__file__))
JUNTAS = os.path.join(AQUI, "juntas.json")
CAMERAS_CFG = os.path.join(AQUI, "cameras.json")


# mesmo limite que o firmware aplica; nada aqui pode passar disso
LIMITE_ELETRICO = (500, 2500)
# faixa inicial de uma junta virgem: estreita de proposito, pra calibrar
# abrindo aos poucos em vez de descobrir o batente na porrada
FAIXA_INICIAL = (1350, 1650)


def abertura_para_pulso(junta, abertura_deg):
    """Converte abertura ENTRE as garrinhas em pulso do servo.

    A montagem da garra e invertida: aumentar o pulso fecha as pincas. A
    calibracao explicita dos dois extremos evita confundir o angulo do eixo
    do servo com o angulo visual entre as garrinhas.
    """
    fechado_deg = float(junta["fechado_deg"])
    aberto_deg = float(junta["aberto_deg"])
    fechado_us = int(junta["fechado_us"])
    aberto_us = int(junta["aberto_us"])

    if aberto_deg <= fechado_deg or aberto_us == fechado_us:
        raise ValueError("calibracao angular da garra invalida")

    limite_fechado, limite_aberto = calcula_limites_angulares(junta)
    abertura = max(limite_fechado,
                   min(limite_aberto, float(abertura_deg)))
    fracao = (abertura - fechado_deg) / (aberto_deg - fechado_deg)
    pulso = round(fechado_us + fracao * (aberto_us - fechado_us))
    return max(int(junta["min_us"]), min(int(junta["max_us"]), pulso))


def pulso_para_abertura(junta, pulso_us):
    """Converte um pulso seguro na abertura angular visivel da garra."""
    fechado_deg = float(junta["fechado_deg"])
    aberto_deg = float(junta["aberto_deg"])
    fechado_us = int(junta["fechado_us"])
    aberto_us = int(junta["aberto_us"])

    if aberto_us == fechado_us:
        raise ValueError("calibracao angular da garra invalida")

    pulso = int(pulso_us)
    fracao = (pulso - fechado_us) / (aberto_us - fechado_us)
    return fechado_deg + fracao * (aberto_deg - fechado_deg)


def calcula_limites_angulares(junta, min_us=None, max_us=None):
    """Calcula os angulos previstos para os limites de pulso da garra.

    Na montagem atual, min_us e a maior abertura e max_us e o maior
    fechamento. A conta extrapola a reta dos dois pontos medidos; portanto o
    resultado e uma previsao ate o usuario medir o novo extremo na garra.
    """
    mn = int(junta["min_us"] if min_us is None else min_us)
    mx = int(junta["max_us"] if max_us is None else max_us)
    angulo_mn = pulso_para_abertura(junta, mn)
    angulo_mx = pulso_para_abertura(junta, mx)
    return min(angulo_mn, angulo_mx), max(angulo_mn, angulo_mx)


def carrega_juntas():
    """Le do disco a cada chamada: da pra recalibrar sem reiniciar o servidor."""
    try:
        with open(JUNTAS, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        return {"juntas": {}, "_erro": f"{exc}"}


def salva_juntas(cfg):
    """Grava em arquivo temporario e troca: nunca deixa o json pela metade."""
    tmp = JUNTAS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, JUNTAS)


# --------------------------------------------------------------------------
# Serial
# --------------------------------------------------------------------------
class LinkSerial:
    """Mantem a porta aberta e um historico de linhas com numero de sequencia.

    A leitura roda numa thread propria porque a placa fala quando quer
    (heartbeat, banner de boot) - nao daria pra ler apenas depois de escrever.
    O front-end faz polling de /api/log?desde=N e recebe so o que e novo.
    """

    def __init__(self, porta, baud=115200, historico=800):
        self.porta = porta
        self.baud = baud
        self.led = None
        # posicao real de cada canal, lida das respostas da placa - nao do que
        # o navegador achou que mandou. Comando vindo do terminal, de outra aba
        # ou de um script aparece aqui do mesmo jeito, e a interface espelha.
        self.servos = {}
        self.erro = None
        self.conectado = False
        self._ser = None
        self._lock = threading.Lock()
        self._linhas = deque(maxlen=historico)
        self._seq = 0
        self._parar = threading.Event()
        # desconexao PEDIDA pelo operador. Sem isso o supervisor reabriria a
        # porta 1.5s depois e o botao "desconectar" nao teria efeito nenhum -
        # o mesmo laco que salva de um replug atropelaria a decisao humana.
        self.desligado = False

    def portas_disponiveis(self):
        """Portas seriais que o sistema enxerga agora."""
        try:
            from serial.tools import list_ports
        except Exception:
            return []
        saida = []
        for p in list_ports.comports():
            saida.append({
                "porta": p.device,
                "descricao": (p.description or "").strip(),
                "fabricante": (p.manufacturer or "").strip(),
                # heuristica simples so para destacar na lista; nao filtra nada
                "provavel_arduino": any(
                    t in ((p.description or "") + (p.manufacturer or "")).lower()
                    for t in ("arduino", "ch340", "ch910", "wch", "usb-serial",
                              "silicon labs", "cp210", "ftdi")),
            })
        return saida

    def desconectar(self):
        """Fecha a porta e IMPEDE o supervisor de reabrir ate pedirem."""
        self.desligado = True
        self.conectado = False
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        self.servos = {}
        self.led = None
        self._registrar("sys", "desconectado a pedido")
        return True

    def conectar(self, porta=None):
        """Reabre - opcionalmente em outra porta. Devolve (ok, erro).

        Trocar de porta FECHA a atual e abre a nova. A primeira versao tinha um
        atalho "se ja estou conectado, devolve ok" que ignorava a porta pedida:
        conectado num COM Bluetooth, um pedido para COM99 (inexistente) voltava
        ok=true sem nunca tentar abrir nada. Trocava o rotulo, nao a conexao.
        """
        trocando = bool(porta) and porta != self.porta
        if self.conectado and not trocando:
            self.desligado = False
            return True, None
        if trocando and self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
            self.conectado = False
            self.servos = {}
            self.led = None
        if porta:
            self.porta = porta
        self.desligado = False
        ok = self._abrir()
        return ok, (None if ok else self.erro)

    def iniciar(self, prazo=6.0):
        """Sobe o supervisor, que mantem a porta aberta e reconecta sozinho.

        Durante a montagem do hardware a placa e desplugada varias vezes. Sem
        isso, cada desconexao exigiria reiniciar o servidor inteiro - e pior:
        depois do replug o Windows invalida o handle antigo, entao qualquer
        acesso a ele falha com ClearCommError ate ser reaberto do zero.
        """
        threading.Thread(target=self._loop_supervisor, daemon=True).start()
        fim = time.time() + prazo
        while time.time() < fim and not self.conectado:
            time.sleep(0.1)
        return self.conectado

    def _loop_supervisor(self):
        while not self._parar.is_set():
            # 'desligado' e desconexao pedida; o supervisor respeita e nao
            # reabre. Reconectar so por /api/conectar.
            if not self.conectado and not self.desligado:
                self._abrir()
            time.sleep(1.5)

    def _abrir(self):
        # descarta o handle velho: depois de um replug ele fica inutilizavel
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

        try:
            # write_timeout NAO e opcional: 'timeout' cobre so a LEITURA.
            # Escrever numa porta que ninguem drena - uma COM Bluetooth sem par,
            # ou uma placa travada - bloqueia para sempre, e a thread do Flask
            # que atende o pedido fica presa junto. Medido: um POST /api/conectar
            # numa COM Bluetooth pendurou os 25s inteiros do timeout do cliente.
            ser = serial.Serial(self.porta, self.baud, timeout=0.2, write_timeout=1.0)
        except Exception as exc:
            self.erro = f"{exc}"
            return False

        self._ser = ser
        self.erro = None
        self.conectado = True
        self._registrar("sys", f"conectado em {self.porta}")
        threading.Thread(target=self._loop_leitura, args=(ser,), daemon=True).start()
        # abrir a porta pulsa DTR e reseta o Uno; espera o bootloader sair
        time.sleep(2.0)
        self.enviar("status")
        return True

    def _registrar(self, direcao, texto):
        with self._lock:
            self._seq += 1
            self._linhas.append(
                {"seq": self._seq, "t": time.time(), "dir": direcao, "txt": texto}
            )

    def _loop_leitura(self, ser):
        buf = ""
        while not self._parar.is_set():
            if ser is not self._ser:
                return  # uma reconexao mais nova assumiu; esta thread sai
            try:
                dado = ser.read(256)
            except Exception as exc:
                self.erro = f"{exc}"
                self.conectado = False
                self._registrar("sys", "conexao perdida - reconectando...")
                return
            if not dado:
                continue
            buf += dado.decode("utf-8", errors="replace")
            while "\n" in buf:
                linha, buf = buf.split("\n", 1)
                linha = linha.strip()
                if linha:
                    self._sincroniza_led(linha)
                    self._sincroniza_servos(linha)
                    self._registrar("placa", linha)

    def _sincroniza_led(self, linha):
        """A placa e a fonte da verdade do estado do LED, nao o navegador."""
        if linha.startswith("< led "):
            self.led = linha.rsplit(" ", 1)[-1].upper() == "ON"
        elif "led=" in linha:
            for token in linha.split():
                if token.startswith("led="):
                    self.led = token.split("=", 1)[1].upper() == "ON"

    def _sincroniza_servos(self, linha):
        """Le a posicao dos canais das respostas da placa.

        Formatos aceitos:
          "< servo 12 = 1790us"          resposta a um comando
          "< pos: canal 12 = 1790us"     resposta ao 'pos'
          "< off: canal 3 solto"         canal desligado
          "< off: todos os canais soltos"
        """
        t = linha.split()
        try:
            if linha.startswith("< servo ") and len(t) >= 5:
                self.servos[int(t[2])] = int(t[4].rstrip("us"))
            elif linha.startswith("< mover canal ") and len(t) >= 6:
                # "< mover canal 15 -> 1780us em 700ms": registra o ALVO. Sem
                # isto o espelho ignora todo movimento suave e quem le a pose
                # recebe o valor antigo - e um laco de correcao fica calculando
                # o mesmo passo para sempre, sem nunca perceber que ja andou.
                self.servos[int(t[3])] = int(t[5].rstrip("us"))
            elif linha.startswith("< pos: canal ") and len(t) >= 6:
                self.servos[int(t[3])] = int(t[5].rstrip("us"))
            elif linha.startswith("< off: canal ") and len(t) >= 4:
                self.servos.pop(int(t[3]), None)
            elif linha.startswith("< off: todos"):
                self.servos.clear()
        except (ValueError, IndexError):
            pass  # linha inesperada nao deve derrubar a thread de leitura

    def enviar(self, cmd):
        if not self._ser or not self.conectado:
            return False
        try:
            self._ser.write((cmd + "\n").encode())
            self._ser.flush()
        except serial.SerialTimeoutException as exc:
            # ninguem esta drenando do outro lado. Nao e a mesma coisa que cabo
            # arrancado, mas tambem nao adianta insistir: sem write_timeout isso
            # aqui bloquearia para sempre e levaria junto a thread que chamou.
            self.erro = f"escrita expirou: {exc}"
            self.conectado = False
            self._registrar("sys", "escrita expirou - nada respondendo nessa porta")
            return False
        except Exception as exc:
            self.erro = f"{exc}"
            self.conectado = False
            self._registrar("sys", "conexao perdida - reconectando...")
            return False
        self._registrar("pc", cmd)
        return True

    def desde(self, seq):
        with self._lock:
            return [l for l in self._linhas if l["seq"] > seq]


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
"""Controles de imagem da webcam.

Travar exposicao e foco importa mais do que parece: com auto-exposicao ligada
a camera muda o brilho entre um frame e outro, e qualquer medida por visao
(area de mancha, limiar, deteccao de contorno) passa a variar sozinha. Para
medir com repetibilidade, desligue os automaticos e fixe os valores.

Na faixa de exposicao do DirectShow o valor e o log2 do tempo em segundos:
-6 = 1/64s, -7 = 1/128s, e assim por diante. Por isso a faixa e negativa.
"""
CONTROLES = {
    # Testado na C920 via DirectShow (tools/testa_controles_cam.py):
    # o driver aceita 0 e passa a reportar 2, mas o foco manual passa a
    # obedecer - ou seja, funciona, so nao devolve o valor que recebeu.
    "autofoco": {
        "prop": cv2.CAP_PROP_AUTOFOCUS, "tipo": "bool",
        "rotulo": "Autofoco", "ordem": 1,
        "dica": "desligue antes de usar o foco manual",
    },
    "foco": {
        "prop": cv2.CAP_PROP_FOCUS, "tipo": "faixa",
        "min": 0, "max": 255, "passo": 5,
        "rotulo": "Foco manual", "ordem": 2,
        "dica": "so vale com o autofoco desligado",
    },
    # CAP_PROP_AUTO_EXPOSURE nao existe na interface deste driver: fica preso
    # em -1 e ignora qualquer escrita. Nao ha controle para ele porque no
    # DirectShow escrever a exposicao manual JA tira a camera do automatico.
    "exposicao": {
        "prop": cv2.CAP_PROP_EXPOSURE, "tipo": "faixa",
        "min": -13, "max": -1, "passo": 1,
        "rotulo": "Exposicao manual", "ordem": 4,
        "dica": "log2 do tempo: -6 = 1/64s. mexer aqui ja tira do automatico",
    },
    "compensacao_luz": {
        "prop": cv2.CAP_PROP_BACKLIGHT, "tipo": "bool",
        "rotulo": "Compensacao de luz de fundo", "ordem": 5,
        "dica": "costuma derrubar o FPS; deixe desligada para medir",
    },
    "brilho": {
        "prop": cv2.CAP_PROP_BRIGHTNESS, "tipo": "faixa",
        "min": 0, "max": 255, "passo": 1, "rotulo": "Brilho", "ordem": 6,
    },
    "contraste": {
        "prop": cv2.CAP_PROP_CONTRAST, "tipo": "faixa",
        "min": 0, "max": 255, "passo": 1, "rotulo": "Contraste", "ordem": 7,
    },
    "saturacao": {
        "prop": cv2.CAP_PROP_SATURATION, "tipo": "faixa",
        "min": 0, "max": 255, "passo": 1, "rotulo": "Saturacao", "ordem": 8,
    },
    # Balanco de branco. Faltava, e custou caro: com a dominante ciano desta
    # cena o branco da mesa media saturacao 137 contra 152 da peca verde -
    # praticamente iguais, e nenhum filtro de cor conseguia separar os dois.
    # Corrigir o branco na CAMERA devolve a mesa para perto de cinza neutro e
    # faz a peca voltar a ser o unico objeto colorido da regiao.
    "auto_wb": {
        "prop": cv2.CAP_PROP_AUTO_WB, "tipo": "bool",
        "rotulo": "Balanco de branco automatico", "ordem": 10,
        "dica": "desligue antes de fixar a temperatura",
    },
    "temperatura_wb": {
        "prop": cv2.CAP_PROP_WB_TEMPERATURE, "tipo": "faixa",
        "min": 2000, "max": 8000, "passo": 100,
        "rotulo": "Temperatura de cor (K)", "ordem": 11,
        "dica": "menor = mais quente/amarelado; corrige dominante azulada",
    },
    "ganho": {
        "prop": cv2.CAP_PROP_GAIN, "tipo": "faixa",
        "min": 0, "max": 255, "passo": 1, "rotulo": "Ganho", "ordem": 9,
    },
}


class Camera:
    """Uma camera aberta, com thread de captura e controles proprios.

    A thread separada garante que o frame servido seja sempre o mais recente:
    se o MJPEG lesse do driver sob demanda, acumularia atraso no buffer do USB.
    """

    def __init__(self, indice):
        self.indice = indice
        self.erro = None
        # funcao opcional que desenha a sobreposicao de visao sobre o quadro
        self.anotador = None
        self._lock_ctrl = threading.Lock()
        self._parar = threading.Event()
        self._thread = None
        self._jpeg = None
        # Quadro CRU, antes da sobreposicao. A analise precisa dele: se ela
        # lesse o quadro ja anotado, veria o proprio desenho e realimentaria o
        # erro - o contorno traçado sobre a borda da placa entra na deteccao
        # seguinte e o quadrilatero encolhe a cada ciclo.
        self.frame_cru = None
        self._n = 0
        self._pendentes = {}
        self._valores = {}

    # ---- ciclo de vida ----
    def abrir(self, largura=1280, altura=720):
        cap = cv2.VideoCapture(self.indice, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            self.erro = f"camera {self.indice} nao abriu"
            return False
        # FOURCC antes da resolucao: e aqui que o driver escolhe o modo
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = cap.read()
        if not ok:
            cap.release()
            self.erro = f"camera {self.indice} abriu mas nao entregou frame"
            return False

        self.erro = None
        self._parar = threading.Event()
        self._thread = threading.Thread(target=self._loop,
                                        args=(cap, self._parar), daemon=True)
        self._thread.start()
        return True

    def fechar(self):
        if self._thread:
            self._parar.set()
            self._thread.join(timeout=2.0)
        self._thread = None
        self._jpeg = None

    def viva(self):
        return self._thread is not None and self._thread.is_alive()

    def _loop(self, cap, parar):
        self._le_controles(cap)
        while not parar.is_set():
            # aplicar entre frames evita mexer no driver durante um read()
            self._aplica_pendentes(cap)
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            self.frame_cru = frame
            if self.anotador is not None:
                try:
                    frame = self.anotador(frame.copy(), self.indice)
                except Exception:
                    pass   # sobreposicao nunca pode derrubar o video
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self._jpeg = jpg.tobytes()
                self._n += 1
        cap.release()

    # ---- controles de imagem ----
    def definir(self, nome, valor):
        """Enfileira um ajuste; quem aplica e a thread de captura."""
        if nome not in CONTROLES:
            return False
        with self._lock_ctrl:
            self._pendentes[nome] = float(valor)
        return True

    def abrir_config_nativa(self):
        """Pede o dialogo de propriedades do driver (DirectShow).

        Rede de seguranca para o que o OpenCV nao expoe. A janela abre na
        maquina que roda o servidor, nao no navegador.
        """
        with self._lock_ctrl:
            self._pendentes["__config_nativa__"] = 1.0
        return True

    def _aplica_pendentes(self, cap):
        with self._lock_ctrl:
            if not self._pendentes:
                return
            pend, self._pendentes = self._pendentes, {}

        if pend.pop("__config_nativa__", None) is not None:
            try:
                cap.set(cv2.CAP_PROP_SETTINGS, 1)
            except Exception:
                pass

        for nome, valor in pend.items():
            try:
                cap.set(CONTROLES[nome]["prop"], valor)
            except Exception:
                pass
        self._le_controles(cap)

    def _le_controles(self, cap):
        lidos = {}
        for nome, cfg in CONTROLES.items():
            try:
                lidos[nome] = cap.get(cfg["prop"])
            except Exception:
                lidos[nome] = None
        with self._lock_ctrl:
            self._valores = lidos

    def controles(self):
        """Definicoes + ultimo valor lido, para o front-end montar os campos."""
        with self._lock_ctrl:
            valores = dict(self._valores)
        saida = []
        for nome, cfg in sorted(CONTROLES.items(), key=lambda kv: kv[1]["ordem"]):
            item = {k: v for k, v in cfg.items() if k != "prop"}
            item["nome"] = nome
            item["valor"] = valores.get(nome)
            saida.append(item)
        return saida

    # ---- stream ----
    def stream(self):
        """Gerador MJPEG: emite apenas quando ha frame novo."""
        visto = -1
        ocioso = 0
        while True:
            if self._n != visto and self._jpeg is not None:
                visto = self._n
                ocioso = 0
                yield (b"--quadro\r\nContent-Type: image/jpeg\r\n\r\n"
                       + self._jpeg + b"\r\n")
            else:
                time.sleep(0.01)
                ocioso += 1
                if ocioso > 1000:  # ~10s sem frame novo: encerra o stream
                    return


class Cameras:
    """Registro de cameras abertas. VARIAS podem ficar ativas ao mesmo tempo.

    O receio de "duas webcams nao cabem no USB" vale para o modo NAO comprimido:
    720p30 em YUY2 pede ~55 MB/s por camera contra ~35 MB/s uteis do USB 2.0.
    Medido nesta bancada (tools/teste_duas_cameras.py): as duas C920 sustentam
    ~10fps cada simultaneamente, com zero falhas de leitura.

    Manter as duas abertas nao e so conveniencia: cada REABERTURA de camera
    devolve foco e exposicao ao padrao do driver, e isso ja invalidou medicao
    por visao varias vezes aqui. Camera que nao fecha nao perde a calibracao.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._cams = {}
        self.erro = None
        self.anotador = None

    def ativar(self, indice, largura=1280, altura=720):
        with self._lock:
            c = self._cams.get(indice)
            if c is not None and c.viva():
                return True
            c = Camera(indice)
            if not c.abrir(largura, altura):
                self.erro = c.erro
                return False
            c.anotador = self.anotador
            self._cams[indice] = c
            self.erro = None
            return True

    def desativar(self, indice):
        with self._lock:
            c = self._cams.pop(indice, None)
        if c is None:
            return False
        c.fechar()
        return True

    def get(self, indice):
        c = self._cams.get(indice)
        return c if (c is not None and c.viva()) else None

    def ativas(self):
        return sorted(i for i, c in self._cams.items() if c.viva())

    @property
    def indice(self):
        """Primeira ativa. Compatibilidade com quem espera uma camera so."""
        a = self.ativas()
        return a[0] if a else None

    def fechar_todas(self):
        for i in list(self._cams):
            self.desativar(i)


def listar_cameras():
    try:
        from pygrabber.dshow_graph import FilterGraph
        return [{"indice": i, "nome": n}
                for i, n in enumerate(FilterGraph().get_input_devices())]
    except Exception:
        return [{"indice": i, "nome": f"camera {i}"} for i in range(5)]


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
def criar_app(link, cams):
    app = Flask(__name__, static_folder=None)

    @app.get("/")
    def raiz():
        return send_from_directory(os.path.join(AQUI, "bancada"), "index.html")

    def _cam(idx):
        """Camera viva pelo indice, ou a primeira ativa se idx for None."""
        if idx is None:
            idx = cams.indice
        return (cams.get(idx) if idx is not None else None), idx

    def _mjpeg(c):
        return Response(c.stream(),
                        mimetype="multipart/x-mixed-replace; boundary=quadro")

    @app.get("/video")
    def video_padrao():
        c, _ = _cam(None)
        if c is None:
            return jsonify({"erro": "nenhuma camera ativa"}), 503
        return _mjpeg(c)

    @app.get("/video/<int:idx>")
    def video_idx(idx):
        c, _ = _cam(idx)
        if c is None:
            return jsonify({"erro": f"camera {idx} nao esta ativa"}), 404
        return _mjpeg(c)

    @app.get("/video/<int:idx>/cru")
    def video_cru(idx):
        """Um unico quadro CRU, sem sobreposicao, em JPEG.

        Existe porque toda ferramenta de diagnostico que lia /video media a
        propria tinta. Aconteceu tres vezes nesta bancada: a sobreposicao
        desenha a grade em VERDE e o marcador da cabeca em AZUL, e o stream
        redesenha o ultimo resultado disponivel - entao um detector de verde ou
        de azul rodando sobre o quadro anotado encontra o desenho da deteccao
        anterior e conclui que enxergou o objeto. O visao.py ja usava o quadro
        cru internamente; faltava expor isso para quem mede de fora.
        """
        c, _ = _cam(idx)
        if c is None:
            return jsonify({"erro": f"camera {idx} nao esta ativa"}), 404
        quadro = getattr(c, "frame_cru", None)
        if quadro is None:
            return jsonify({"erro": "sem quadro cru disponivel ainda"}), 503
        ok, buf = cv2.imencode(".jpg", quadro, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return jsonify({"erro": "falha ao codificar"}), 500
        return Response(buf.tobytes(), mimetype="image/jpeg")

    @app.get("/api/visao")
    def api_visao():
        v = getattr(cams, "visao", None)
        if v is None:
            return jsonify({"ligada": False, "erro": "visao nao iniciada"})
        return jsonify(v.estado())

    @app.post("/api/visao")
    def api_visao_toggle():
        v = getattr(cams, "visao", None)
        if v is None:
            return jsonify({"ok": False, "erro": "visao nao iniciada"}), 400
        d = request.get_json(silent=True) or {}
        if "ligada" in d:
            v.ligada = bool(d["ligada"])
        if "tcp_raio" in d:
            try:
                v.tcp_raio = float(d["tcp_raio"])
            except Exception:
                return jsonify({"ok": False, "erro": "tcp_raio invalido"}), 400
        if "tcp_angulo" in d:
            try:
                v.tcp_angulo = float(d["tcp_angulo"])
            except Exception:
                return jsonify({"ok": False, "erro": "tcp_angulo invalido"}), 400
        if "eixo_base" in d:
            try:
                ex, ey = d["eixo_base"]
                v.eixo_base = [float(ex), float(ey)]
            except Exception:
                return jsonify({"ok": False, "erro": "eixo_base invalido"}), 400
        # coeficientes do TCP por dois pontos: fracoes do vetor servo->adesivo,
        # ajustaveis ao vivo para acertar no olho sem reiniciar o servidor
        for chave in ("tcp_ao_longo", "tcp_perp", "grade_angulo", "grade_escala",
                      "grade_offset_x", "grade_offset_y"):
            if chave in d:
                try:
                    setattr(v, chave, float(d[chave]))
                except Exception:
                    return jsonify({"ok": False, "erro": f"{chave} invalido"}), 400

        return jsonify(v.estado())

    @app.get("/api/cameras")
    def api_cameras():
        return jsonify({"cameras": listar_cameras(),
                        "ativas": cams.ativas(),
                        "ativa": cams.indice})

    @app.post("/api/camera")
    def api_camera():
        """Liga ou desliga uma camera. Varias podem ficar ligadas juntas."""
        d = request.get_json(silent=True) or {}
        try:
            idx = int(d.get("indice"))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "erro": "indice invalido"}), 400
        if d.get("ativa", True):
            ok = cams.ativar(idx)
            return jsonify({"ok": ok, "erro": cams.erro, "ativas": cams.ativas()})
        cams.desativar(idx)
        return jsonify({"ok": True, "ativas": cams.ativas()})

    @app.get("/api/camera/controles")
    def api_controles_padrao():
        c, idx = _cam(request.args.get("cam", type=int))
        if c is None:
            return jsonify({"controles": [], "camera": None})
        return jsonify({"controles": c.controles(), "camera": idx})

    @app.get("/api/camera/<int:idx>/controles")
    def api_controles(idx):
        c, _ = _cam(idx)
        if c is None:
            return jsonify({"erro": f"camera {idx} nao esta ativa"}), 404
        return jsonify({"controles": c.controles(), "camera": idx})

    def _define(c, d):
        nome, valor = d.get("nome"), d.get("valor")
        if nome not in CONTROLES:
            return jsonify({"ok": False, "erro": "controle desconhecido"}), 400
        try:
            valor = float(valor)
        except (TypeError, ValueError):
            return jsonify({"ok": False, "erro": "valor invalido"}), 400
        return jsonify({"ok": c.definir(nome, valor)})

    @app.post("/api/camera/controles")
    def api_definir_controle_padrao():
        d = request.get_json(silent=True) or {}
        c, _ = _cam(d.get("cam"))
        if c is None:
            return jsonify({"ok": False, "erro": "nenhuma camera ativa"}), 400
        return _define(c, d)

    @app.post("/api/camera/<int:idx>/controles")
    def api_definir_controle(idx):
        c, _ = _cam(idx)
        if c is None:
            return jsonify({"ok": False, "erro": f"camera {idx} nao esta ativa"}), 404
        return _define(c, request.get_json(silent=True) or {})

    @app.post("/api/camera/config_nativa")
    def api_config_nativa_padrao():
        d = request.get_json(silent=True) or {}
        c, _ = _cam(d.get("cam"))
        if c is None:
            return jsonify({"ok": False, "erro": "nenhuma camera ativa"}), 400
        c.abrir_config_nativa()
        return jsonify({"ok": True, "aviso": "a janela abre na maquina do servidor"})

    @app.post("/api/camera/<int:idx>/config_nativa")
    def api_config_nativa(idx):
        c, _ = _cam(idx)
        if c is None:
            return jsonify({"ok": False, "erro": f"camera {idx} nao esta ativa"}), 404
        c.abrir_config_nativa()
        return jsonify({"ok": True, "aviso": "a janela abre na maquina do servidor"})

    # ---- serial: listar portas, conectar, desconectar ----
    @app.get("/api/portas")
    def api_portas():
        return jsonify({
            "portas": link.portas_disponiveis(),
            "atual": link.porta,
            "conectado": link.conectado,
            "desligado": link.desligado,
            "erro": link.erro,
        })

    @app.post("/api/conectar")
    def api_conectar():
        d = request.get_json(silent=True) or {}
        porta = (d.get("porta") or "").strip() or None
        ok, erro = link.conectar(porta)
        return (jsonify({"ok": True, "porta": link.porta}) if ok
                else (jsonify({"ok": False, "porta": link.porta, "erro": erro}), 400))

    @app.post("/api/desconectar")
    def api_desconectar():
        link.desconectar()
        return jsonify({"ok": True, "porta": link.porta})

    @app.get("/api/juntas")
    def api_juntas():
        cfg = carrega_juntas()
        garra = cfg.get("juntas", {}).get("garra")
        if garra and garra.get("calibrado"):
            limite_fechado, limite_aberto = calcula_limites_angulares(garra)
            garra["limite_fechado_deg"] = round(limite_fechado, 1)
            garra["limite_aberto_deg"] = round(limite_aberto, 1)
        cfg["_limite_eletrico"] = list(LIMITE_ELETRICO)
        cfg["_faixa_inicial"] = list(FAIXA_INICIAL)
        return jsonify(cfg)

    @app.post("/api/juntas/<nome>")
    def api_salvar_junta(nome):
        d = request.get_json(silent=True) or {}
        cfg = carrega_juntas()
        junta = cfg.get("juntas", {}).get(nome)
        if junta is None:
            return jsonify({"ok": False, "erro": "junta desconhecida"}), 404

        try:
            mn, mx = int(d["min_us"]), int(d["max_us"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"ok": False, "erro": "min_us/max_us invalidos"}), 400

        lo, hi = LIMITE_ELETRICO
        if not (lo <= mn < mx <= hi):
            return jsonify({"ok": False,
                            "erro": f"faixa precisa caber em {lo}..{hi} com min < max"}), 400

        centro = d.get("centro_us")
        centro = (mn + mx) // 2 if centro in (None, "") else int(centro)
        centro = max(mn, min(mx, centro))

        junta.update({
            "min_us": mn, "max_us": mx, "centro_us": centro,
            "calibrado": bool(d.get("calibrado", True)),
        })
        if nome == "garra" and "aberto_deg" in junta:
            limite_fechado, limite_aberto = calcula_limites_angulares(junta)
            junta["limite_fechado_deg"] = round(limite_fechado, 1)
            junta["limite_aberto_deg"] = round(limite_aberto, 1)
        try:
            salva_juntas(cfg)
        except Exception as exc:
            return jsonify({"ok": False, "erro": f"nao consegui gravar: {exc}"}), 500
        resposta = {"ok": True, "junta": junta}
        if nome == "garra" and "limite_aberto_deg" in junta:
            resposta.update({
                "limite_fechado_deg": junta["limite_fechado_deg"],
                "limite_aberto_deg": junta["limite_aberto_deg"],
            })
        return jsonify(resposta)

    # ---- cinematica: falar em milimetros em vez de microssegundos ----
    #
    # As ancoras us<->grau sao definidas A OLHO, com o braco posto na pose e o
    # botao "definir aqui". Tentei tirar por ajuste de arco na camera e falhou
    # tres vezes seguidas: arco raso da centro indeterminado, e um dos ajustes
    # passou na trava estatistica produzindo ancora de 3441us - impossivel, o
    # servo satura em 2500. Quem esta na bancada ve "a barra esta vertical"
    # melhor do que esse ajuste conseguia.
    def _cinematica():
        import cinematica
        # rele as escalas do disco a cada chamada: da para corrigir sentido ou
        # us_por_grau no juntas.json sem reiniciar o servidor
        cinematica.carrega_calibracao(JUNTAS)
        cfg = carrega_juntas()
        cin = cfg.get("cinematica") or {}
        refs = cin.get("referencias") or {}
        mapa, faltando, problemas = cinematica.calibra_de_referencias(refs)
        canais = {n: j["canal"] for n, j in cfg.get("juntas", {}).items()}
        return cinematica, cfg, refs, mapa, faltando, problemas, canais

    def _us_atuais(canais):
        # O espelho e chaveado por INT; vira string so na serializacao do JSON.
        # Comparar com str(canal) devolvia None para tudo, mesmo com o espelho
        # cheio - e o painel dizia "falta calibrar" quando o que faltava era ler.
        s = link.servos
        def le(c):
            for k in (c, str(c)):
                if k in s:
                    return int(s[k])
            return None
        return {n: le(c) for n, c in canais.items() if n != "garra"}

    @app.get("/api/cinematica")
    def api_cinematica():
        cinematica, cfg, refs, mapa, faltando, problemas, canais = _cinematica()
        us = _us_atuais(canais)
        ang = xyz = None
        if not faltando and all(us.get(j) is not None for j in ("base", "ombro", "cotovelo")):
            ang = {j: (us[j] - mapa[j][1]) / mapa[j][0] for j in ("base", "ombro", "cotovelo")}
            x, y, z = cinematica.direta(ang["base"], ang["ombro"], ang["cotovelo"])
            xyz = {"x": round(x, 1), "y": round(y, 1), "z": round(z, 1)}
            ang = {k: round(v, 1) for k, v in ang.items()}
        for nome, guardado in (refs or {}).items():
            for jn, u in (guardado or {}).items():
                jc = (cfg.get("juntas") or {}).get(jn) or {}
                lo, hi = jc.get("min_us"), jc.get("max_us")
                if lo is not None and not (int(lo) <= u <= int(hi)):
                    problemas.append(
                        f"referencia '{nome}': {jn} guardado em {u}us, fora do batente "
                        f"{lo}..{hi}. Reponha o braco dentro da faixa e grave de novo.")
        rmin, rmax = cinematica.alcance()
        return jsonify({
            "calibrado": not faltando,
            "faltando": faltando,
            "problemas": problemas,
            "us": us,
            "angulos": ang,
            "xyz": xyz,
            "referencias": {n: {"descricao": r["descricao"],
                                "angulos": r["angulos"],
                                "us": refs.get(n)}
                            for n, r in cinematica.REFERENCIAS.items()},
            "geometria": {"altura_ombro": cinematica.ALTURA_OMBRO,
                          "braco": cinematica.BRACO,
                          "antebraco": cinematica.ANTEBRACO,
                          "ferramenta_fora": cinematica.FERRAMENTA_FORA,
                          "ferramenta_baixo": cinematica.FERRAMENTA_BAIXO},
            "alcance_mm": [round(rmin), round(rmax)],
            "zona_proibida": cfg.get("zona_proibida"),
        })

    @app.post("/api/cinematica/referencia/<nome>")
    def api_cinematica_referencia(nome):
        cinematica, cfg, refs, _, _, _, canais = _cinematica()
        if nome not in cinematica.REFERENCIAS:
            return jsonify({"ok": False, "erro": "referencia desconhecida"}), 404
        us = _us_atuais(canais)
        alvo = cinematica.REFERENCIAS[nome]["angulos"]
        guardar = {j: us[j] for j in alvo if us.get(j) is not None}
        if len(guardar) < len(alvo):
            # Depois de um restart a placa reinicia (abrir a serial pulsa o DTR)
            # e o firmware sobe com todos os canais SOLTOS, sem PWM. Ate alguem
            # mexer um slider nao ha pulso nenhum para ancorar.
            sem = [j for j in alvo if us.get(j) is None]
            return jsonify({"ok": False,
                            "erro": (f"nao sei onde esta: {', '.join(sem)}. "
                                     "Depois de reiniciar a bancada a placa volta com "
                                     "os canais soltos - mexa os sliders dessas juntas "
                                     "uma vez para dar pulso a elas.")}), 400
        # Um pulso ALEM do batente nao e a pose que se ve: o servo para no
        # batente e o comando segue maior. Gravar isso como ancora mente sobre
        # a relacao us<->angulo - foi o que aconteceu com o cotovelo em 1925us
        # contra um batente de 1800.
        fora = []
        for jn, u in guardar.items():
            lo, hi = int(cfg["juntas"][jn]["min_us"]), int(cfg["juntas"][jn]["max_us"])
            if not (lo <= u <= hi):
                fora.append(f"{jn} em {u}us, fora de {lo}..{hi}")
        if fora:
            return jsonify({"ok": False,
                            "erro": ("nao gravo pulso alem do batente (" + "; ".join(fora)
                                     + "): o servo para no batente e o angulo real nao "
                                       "e o que o comando diz")}), 400
        cfg.setdefault("cinematica", {}).setdefault("referencias", {})[nome] = guardar
        try:
            salva_juntas(cfg)
        except Exception as exc:
            return jsonify({"ok": False, "erro": f"nao consegui gravar: {exc}"}), 500
        return jsonify({"ok": True, "referencia": nome, "us": guardar})

    @app.post("/api/cinematica/referencia/<nome>/ir")
    def api_cinematica_referencia_ir(nome):
        """Leva o braco ate a pose gravada, para o operador CONFERIR de olho.

        Uma ancora que ninguem verifica e so um numero: a primeira calibracao
        aqui foi gravada com o cotovelo 125us alem do batente e ninguem viu,
        porque nao havia como voltar aquela pose e olhar.
        """
        cinematica, cfg, refs, _, _, _, canais = _cinematica()
        guardado = (refs or {}).get(nome)
        if not guardado:
            return jsonify({"ok": False, "erro": f"referencia '{nome}' nao foi gravada"}), 404

        alvo = {}
        for jn, u in guardado.items():
            jc = cfg["juntas"][jn]
            lo, hi = int(jc["min_us"]), int(jc["max_us"])
            if not (lo <= u <= hi):
                return jsonify({"ok": False,
                                "erro": (f"{jn} guardado em {u}us, fora do batente "
                                         f"{lo}..{hi} - grave a referencia de novo")}), 400
            alvo[jn] = int(u)

        if ("ombro" in alvo and "cotovelo" in alvo
                and not cinematica.pose_segura(alvo["ombro"], alvo["cotovelo"])):
            return jsonify({"ok": False,
                            "erro": "a pose gravada viola o intertravamento"}), 400

        # Ordem importa: quem DESCE vai primeiro. Subir os dois de uma vez pode
        # passar pelo intertravamento no meio do caminho, mesmo com origem e
        # destino validos.
        s = link.servos
        def atual(jn):
            c = canais[jn]
            v = s.get(c, s.get(str(c)))
            return int(v) if v is not None else None
        descendo = [jn for jn in alvo if (a := atual(jn)) is not None and alvo[jn] < a]
        subindo = [jn for jn in alvo if jn not in descendo]
        for grupo in (descendo, subindo):
            for jn in grupo:
                link.enviar(f"m {canais[jn]} {alvo[jn]} 900")
            if grupo:
                time.sleep(1.1)
        return jsonify({"ok": True, "referencia": nome, "us": alvo,
                        "ordem": {"primeiro": descendo, "depois": subindo}})

    @app.post("/api/cinematica/ir")
    def api_cinematica_ir():
        d = request.get_json(silent=True) or {}
        cinematica, cfg, refs, mapa, faltando, problemas, canais = _cinematica()
        if faltando:
            return jsonify({"ok": False,
                            "erro": (("; ".join(problemas)) if problemas
                                     else f"falta calibrar: {', '.join(faltando)}")}), 400
        try:
            x, y, z = float(d["x"]), float(d["y"]), float(d["z"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"ok": False, "erro": "x/y/z invalidos"}), 400

        r = cinematica.inversa(x, y, z)
        if r is None:
            rmin, rmax = cinematica.alcance()
            return jsonify({"ok": False,
                            "erro": f"fora do alcance (raio util {rmin:.0f}..{rmax:.0f}mm)"}), 400
        ang = dict(zip(("base", "ombro", "cotovelo"), r))
        pulsos = {j: int(round(ang[j] * mapa[j][0] + mapa[j][1])) for j in ang}

        # limite mecanico de cada junta, o mesmo que o slider respeita
        for j, u in pulsos.items():
            jc = cfg["juntas"][j]
            if not (int(jc["min_us"]) <= u <= int(jc["max_us"])):
                return jsonify({"ok": False,
                                "erro": (f"{j} pediria {u}us, fora da faixa segura "
                                         f"{jc['min_us']}..{jc['max_us']}"),
                                "angulos": {k: round(v, 1) for k, v in ang.items()}}), 400
        if not cinematica.pose_segura(pulsos["ombro"], pulsos["cotovelo"]):
            return jsonify({"ok": False,
                            "erro": ("ombro e cotovelo altos juntos travam os dois servos "
                                     "e derrubam o trilho V+ - recusando")}), 400

        ms = int(d.get("ms", 800))
        for j in ("base", "ombro", "cotovelo"):
            link.enviar(f"m {canais[j]} {pulsos[j]} {ms}")
        return jsonify({"ok": True, "us": pulsos,
                        "angulos": {k: round(v, 1) for k, v in ang.items()}})

    @app.post("/api/servo")
    def api_servo():
        d = request.get_json(silent=True) or {}
        nome = d.get("junta")
        cfg = carrega_juntas().get("juntas", {}).get(nome)
        if not cfg:
            return jsonify({"ok": False, "erro": "junta desconhecida"}), 400
        if not cfg.get("calibrado"):
            return jsonify({"ok": False, "erro": "junta nao calibrada"}), 400
        try:
            if nome == "garra" and "abertura_deg" in d:
                us = abertura_para_pulso(cfg, d["abertura_deg"])
            else:
                us = int(d.get("us"))
        except (KeyError, TypeError, ValueError) as exc:
            erro = "abertura invalida" if "abertura_deg" in d else "us invalido"
            return jsonify({"ok": False, "erro": erro, "detalhe": str(exc)}), 400

        # o limite mecanico e reforcado AQUI tambem, nao so no slider:
        # o navegador pode mandar qualquer coisa, e a madeira nao perdoa
        us = max(int(cfg["min_us"]), min(int(cfg["max_us"]), us))

        # INTERTRAVAMENTO ombro/cotovelo. Cada uma sozinha vai ate 2000; o que
        # trava o braco e alto E esticado ao mesmo tempo, com as duas contra o
        # batente puxando ~1A cada e derrubando o trilho V+. Isso e uma
        # restricao ACOPLADA - min/max por junta e uma caixa, e caixa nao diz
        # "A ou B, nunca os dois". Vale aqui, no slider, que e por onde se
        # dirige o braco na mao.
        travado = None
        inter = carrega_juntas().get("intertravamento")
        if inter and nome in inter.get("juntas", []):
            import cinematica
            limiar = int(inter.get("limiar_us", 1800))
            outra = [x for x in inter["juntas"] if x != nome][0]
            canal_outra = carrega_juntas()["juntas"][outra]["canal"]
            s = link.servos
            atual_outra = s.get(canal_outra, s.get(str(canal_outra)))
            if atual_outra is not None:
                par = {nome: us, outra: int(atual_outra)}
                cortado = cinematica.limita_intertravado(
                    par["ombro"], par["cotovelo"], nome, limiar)
                if cortado != us:
                    travado = (f"cortado em {cortado}us: {outra} esta em "
                               f"{int(atual_outra)}us e so uma das duas pode passar "
                               f"de {limiar}")
                    us = cortado

        ok = link.enviar(f"s {cfg['canal']} {us}")
        resposta = {"ok": ok, "canal": cfg["canal"], "us": us}
        if travado:
            resposta["intertravamento"] = travado
        if nome == "garra" and "aberto_deg" in cfg:
            resposta["abertura_deg"] = round(pulso_para_abertura(cfg, us), 1)
        return jsonify(resposta)

    @app.post("/api/enviar")
    def api_enviar():
        cmd = ((request.get_json(silent=True) or {}).get("cmd") or "").strip()
        if not cmd:
            return jsonify({"ok": False, "erro": "comando vazio"}), 400
        return jsonify({"ok": link.enviar(cmd), "erro": link.erro})

    @app.get("/api/log")
    def api_log():
        desde = int(request.args.get("desde", 0))
        return jsonify({
            "linhas": link.desde(desde),
            "led": link.led,
            "servos": dict(link.servos),
            "conectado": link.conectado,
            "erro": link.erro,
            "porta": link.porta,
            "camera": cams.indice,
        })

    return app


def aplica_ajustes_camera(cams):
    """Reaplica foco/exposicao salvos. Camera reaberta volta ao padrao do
    driver, e cena escura faz a deteccao falhar sem motivo aparente."""
    try:
        with open(CAMERAS_CFG, encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception as exc:
        print(f"-- ajustes de camera: nao carregados ({exc})")
        return
    for idx in cams.ativas():
        ajustes = cfg.get(str(idx))
        c = cams.get(idx)
        if not ajustes or c is None:
            continue
        for nome, valor in ajustes.items():
            c.definir(nome, valor)
        print(f"-- camera {idx}: ajustes reaplicados ({', '.join(ajustes)})")


def main():
    p = argparse.ArgumentParser(description="Bancada web do arduclaude_v1")
    p.add_argument("--porta", default="COM7", help="porta serial do Arduino")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--cam", type=int, nargs="+", default=[1, 2],
                   help="indices das cameras a abrir (varias podem ficar ativas)")
    p.add_argument("--http", type=int, default=5000, help="porta do servidor web")
    args = p.parse_args()

    print("== bancada arduclaude_v1 ==")

    cams = Cameras()
    for idx in args.cam:
        print(f"-- camera {idx}: ", end="", flush=True)
        print("OK" if cams.ativar(idx) else f"FALHOU ({cams.erro})")
    if not cams.ativas():
        print("   nenhuma camera abriu - a interface sobe mesmo assim.")
    aplica_ajustes_camera(cams)

    # Sobreposicao de visao na PRIMEIRA camera da lista (a de cima): ela e a
    # que ve o plano da mesa, onde a placa de 87mm serve de regua. Desenhar no
    # servidor garante que a anotacao case pixel a pixel com o quadro que a
    # gerou - anotar no navegador mostraria defasagem como se fosse erro.
    v = mod_visao.Visao(cams, indice_topo=args.cam[0])
    cams.visao = v
    cams.anotador = v.desenhar
    for i in cams.ativas():
        c = cams.get(i)
        if c is not None:
            c.anotador = v.desenhar
    # recarrega a calibracao geometrica salva; sem isso ela se perde a cada
    # restart e o TCP volta para um chute
    try:
        with open(CAMERAS_CFG, encoding="utf-8") as f:
            cfg_v = json.load(f).get("visao", {})
        if "eixo_base" in cfg_v:
            v.eixo_base = [float(x) for x in cfg_v["eixo_base"]]
        if "tcp_raio" in cfg_v:
            v.tcp_raio = float(cfg_v["tcp_raio"])
        if "tcp_angulo" in cfg_v:
            v.tcp_angulo = float(cfg_v["tcp_angulo"])
        for chave in ("tcp_ao_longo", "tcp_perp"):
            if chave in cfg_v:
                setattr(v, chave, float(cfg_v[chave]))
        for chave in ("grade_angulo", "grade_escala",
                      "grade_offset_x", "grade_offset_y"):
            if chave in cfg_v:
                setattr(v, chave, float(cfg_v[chave]))
        print(f"-- calibracao do TCP: eixo={v.eixo_base} raio={v.tcp_raio} "
              f"angulo={v.tcp_angulo} ao_longo={v.tcp_ao_longo} perp={v.tcp_perp:.3f}")
        print(f"-- grade: offset=({v.grade_offset_x},{v.grade_offset_y})px "
              f"angulo={v.grade_angulo} escala={v.grade_escala} mm/px")
    except Exception as exc:
        print(f"-- calibracao do TCP: nao carregada ({exc})")

    v.iniciar()
    print(f"-- sobreposicao de visao na camera {args.cam[0]}: ligada")

    link = LinkSerial(args.porta, args.baud)
    print(f"-- serial {args.porta}: ", end="", flush=True)
    if link.iniciar():
        print("OK")
    else:
        print(f"ainda nao ({link.erro})")
        print("   o supervisor segue tentando a cada 1.5s - basta plugar a placa.")
        print("   se persistir, feche o monitor serial (pio device monitor).")

    print(f"\n-->  http://127.0.0.1:{args.http}\n")
    criar_app(link, cams).run(host="127.0.0.1", port=args.http,
                              threaded=True, debug=False)


if __name__ == "__main__":
    main()
