"""
Sobreposicao de visao no stream da bancada: mostra ao vivo o que esta sendo
detectado e as medidas em milimetros.

Desenhar no servidor (e nao no navegador) garante que a anotacao case pixel a
pixel com o quadro que a originou. Se fosse desenhado por cima no cliente,
qualquer defasagem entre quadro e deteccao apareceria como erro de alinhamento
que nao existe de verdade.

A deteccao roda numa thread propria, num ritmo mais lento que o video: analisar
todo quadro custaria caro e nao acrescenta nada, ja que a cena muda devagar. O
stream so desenha o ultimo resultado disponivel.

O que aparece:
  - placa MINDERA (87mm) com os 4 cantos e a grade do plano da mesa em cm
  - peca verde, com a coordenada da base dela em mm
  - regiao de penumbra candidata a sombra da garra
"""
import threading
import time

import cv2
import numpy as np

import plano_mesa

# Matiz MEDIDO em cima da peca: mediana 92, faixa 73..101 (escala 0-179 do
# OpenCV). Ela nao e verde puro, e verde-AZULADO. A faixa antiga ia so ate 90
# e cortava a maior parte dos pixels dela: o blob saia esfarelado, e o filtro
# de circularidade entao rejeitava justamente o alvo. Como bonus, esta faixa
# estreita exclui os verdes puros da bancada (sapo, elastico da base).
VERDE_MIN = np.array([40, 60, 40])
VERDE_MAX = np.array([100, 255, 255])
PECA_AREA = (150, 1500)
# Recorte da area util. Sem ele o filtro de verde pega o sapo de pelucia, o
# cobertor e a tralha da bancada - ja aconteceu, e a sobreposicao mostrou o
# erro na hora, marcando "peca" em cima do cobertor.
PECA_ROI = (400, 300, 900, 640)
# topo da peca: 14mm reais, ~40px de caixa nesta vista
LADO_ESPERADO_PX = 42.0

COR_PLACA = (0, 200, 255)
COR_GRADE = (120, 190, 110)
COR_PECA = (0, 0, 255)
COR_CABECA = (255, 90, 0)
# Corpo azul do servo da garra. E a CABECA do conjunto: o ponto que nao se
# move quando a pinca atua, e por isso a referencia estavel para alinhar.
# So virou detectavel depois de corrigir o balanco de branco.
AZUL_MIN = np.array([100, 90, 30])
AZUL_MAX = np.array([135, 255, 255])

# DOIS pontos na garra em vez de um. Ideia do dono da bancada, e resolve um
# problema de fundo: um ponto so nao carrega ORIENTACAO, entao a orientacao
# tinha de vir emprestada do eixo da base - e o eixo da base envelhece. Nesta
# sessao o braco se deslocou duas vezes (19px e 17.8px) e levou o TCP junto.
#
# Com dois pontos a orientacao e MEDIDA a cada quadro, e a distancia entre
# eles da a escala de graca. Os coeficientes ficam adimensionais:
#
#     TCP = A + a*(B - A) + b*perp(B - A)
#
# Como a e b multiplicam o proprio vetor entre os pontos, sao invariantes a
# escala e a rotacao: o braco pode andar na mesa, a camera pode mudar de zoom,
# e o TCP continua no lugar certo. Nenhuma dependencia de eixo_base.
#
# Separar os dois: o corpo do servo e azul ESCURO e saturado, o adesivo e azul
# CLARO e lavado. Medido no quadro cru desta bancada:
#     servo   H~109  S~153  V~64
#     adesivo H~ 93  S~ 88  V~124
# O brilho quase dobra e a saturacao cai pela metade - separa sem ambiguidade.
AZULADO_MIN = np.array([85, 60, 40])      # faixa larga: pega os dois
AZULADO_MAX = np.array([135, 255, 255])
ADESIVO_V_MIN = 95        # acima disso e adesivo (claro)
SERVO_V_MAX = 94          # abaixo disso e servo (escuro)
PONTO_AREA_MIN = 120

# TCP como combinacao dos dois pontos, em fracoes do vetor servo->adesivo.
# Ajustavel em /api/visao como qualquer outra calibracao.
TCP_AO_LONGO_PADRAO = 0.46      # quanto anda na direcao servo->adesivo
TCP_PERPENDICULAR_PADRAO = -0.65  # quanto anda na perpendicular
# O topo do recorte era 250, e com o braco alto (a pose de ENTREGA sobre o
# pote) a cabeca subia acima dele: o TCP simplesmente sumia do /api/visao.
# Pior que sumir, ele congelava a leitura anterior para quem lia em laco -
# um laco chegou a mandar base e cotovelo ate os maximos discutindo com um
# numero que tinha parado de responder. 120 cobre toda a altura util.
CABECA_ROI = (380, 120, 950, 650)

# EIXO da base no quadro da camera de cima, medido por varredura dedicada
# (tools/calibrar_base.py): 9 pontos, residuo 0.46 grau, instabilidade do
# centro 3.3% do raio. Este ponto NAO se move quando a base gira - e o unico
# ponto fixo do braco, e por isso serve de ancora.
EIXO_BASE = (397.2, 546.4)

# TCP (tool center point): o ponto entre as pincas onde o objeto vai ficar.
# E ELE que precisa coincidir com a peca - a cabeca e so a referencia
# observavel, e fica deslocada do ponto de pega.
#
# A garra aponta RADIALMENTE para fora do eixo da base - ela gira junto com
# ele. Entao o TCP e a cabeca deslocada por uma distancia fixa NESSA direcao,
# e a direcao se atualiza sozinha conforme a base roda. Sobra um unico numero
# para calibrar: quantos pixels adiante da cabeca fica o ponto de pega.
#
# A versao anterior usava um offset (dx,dy) FIXO em coordenadas de imagem.
# Isso so valeria com a base parada: girando, o deslocamento real gira e o
# offset fixo passa a apontar para o lugar errado. Medido aqui, a diferenca
# entre a direcao fixa e a radial chegou a 30 graus.
TCP_RAIO_PADRAO = 75.0
# A garra nao aponta exatamente na radial: ela esta montada girada em relacao
# ao plano do braco. Medido no quadro, a radial da -42 graus enquanto os dedos
# apontam para -12 - trinta graus de diferenca. Um unico angulo de montagem
# corrige isso sem quebrar a rotacao com a base: o TCP continua acompanhando
# o giro, so que deslocado deste offset constante.
TCP_ANGULO_PADRAO = 30.0
COR_TCP = (0, 165, 255)
COR_DUPLA = (255, 200, 60)   # ciano-claro, do adesivo e da reta entre os pontos
COR_TEXTO = (255, 255, 255)


class RastreadorPeca:
    """Segue a peca exigindo CONTINUIDADE no tempo.

    Um objeto fisico nao teleporta. Aceitar apenas candidatos proximos da
    ultima posicao descarta, de graca, confusoes que nenhum filtro de forma
    pega: aqui o elastico verde da base do robo chegou a se passar pela peca,
    e a medida parecia otima - desvio de 0.25px, candidato unico. Era precisa
    e errada, porque estava travada no objeto errado. O salto de 200px entre
    uma leitura e a seguinte era a unica pista, e so o tempo revela.

    Kalman completo seria exagero para um alvo parado: basta o portao de
    distancia (rejeita o impossivel) e uma media exponencial (absorve ruido).
    """

    def __init__(self, salto_max=70.0, alfa=0.35, paciencia=10,
                 margem_troca=0.35, persistencia=4):
        self.pos = None          # estimativa suavizada (x, y) da base
        self.caixa = None
        self.perdidos = 0
        self.salto_max = salto_max
        self.alfa = alfa
        self.paciencia = paciencia
        # O portao protege a trava - INCLUSIVE quando a trava esta errada.
        # Sem uma valvula de escape, um lock ruim se perpetua justamente
        # porque a correcao fica do lado de fora. Entao: candidato bem melhor,
        # de forma persistente, ganha o direito de assumir.
        self.margem_troca = margem_troca
        self.persistencia = persistencia
        self._rival = 0

    def atualiza(self, candidatos):
        """candidatos: lista de (score, x, y, bx, by, bw, bh). Menor score e melhor."""
        if not candidatos:
            self.perdidos += 1
            if self.perdidos > self.paciencia:
                self.pos, self.caixa = None, None
            return self.pos

        if self.pos is None:
            escolhido = min(candidatos)          # aquisicao: melhor score
        else:
            perto = [c for c in candidatos
                     if (c[1] - self.pos[0]) ** 2 + (c[2] - self.pos[1]) ** 2
                     <= self.salto_max ** 2]
            melhor_global = min(candidatos)
            if not perto:
                # nada plausivel perto: so troca se o de fora for bem melhor
                # de forma persistente - senao um quadro ruim sequestra a trava
                self._rival += 1
                self.perdidos += 1
                if self._rival >= self.persistencia:
                    escolhido = melhor_global
                    self.pos = None          # reancora sem suavizar
                    self._rival = 0
                elif self.perdidos > self.paciencia:
                    self.pos, self.caixa = None, None
                    return self.pos
                else:
                    return self.pos
            else:
                escolhido = min(perto)
                # candidato de fora significativamente melhor conta a favor da troca
                if melhor_global[0] < escolhido[0] - self.margem_troca:
                    self._rival += 1
                    if self._rival >= self.persistencia:
                        escolhido = melhor_global
                        self.pos = None
                        self._rival = 0
                else:
                    self._rival = 0

        _, x, y, bx, by, bw, bh = escolhido
        if self.pos is None:
            self.pos = (x, y)
        else:
            a = self.alfa
            self.pos = ((1 - a) * self.pos[0] + a * x,
                        (1 - a) * self.pos[1] + a * y)
        self.caixa = [int(bx), int(by), int(bw), int(bh)]
        self.perdidos = 0
        return self.pos


class Visao:
    """Detecta e guarda o ultimo resultado; o stream so desenha."""

    def __init__(self, cams, indice_topo=1, periodo=0.8):
        self.cams = cams
        self.indice_topo = indice_topo
        self.periodo = periodo
        self.ligada = True
        self._lock = threading.Lock()
        self._res = {"placa": None, "H": None, "peca": None, "erro": None, "t": 0.0}
        self.rastro = RastreadorPeca()
        # ajustavel em tempo real: calibrar isso pede varias tentativas
        # olhando o video, e reiniciar o servidor a cada palpite e caro
        self.tcp_raio = TCP_RAIO_PADRAO
        self.tcp_angulo = TCP_ANGULO_PADRAO
        self.tcp_ao_longo = TCP_AO_LONGO_PADRAO
        self.tcp_perp = TCP_PERPENDICULAR_PADRAO
        self.eixo_base = list(EIXO_BASE)
        self._parar = threading.Event()

    def iniciar(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        """Analisa CADA QUADRO NOVO, em vez de dormir um intervalo fixo.

        O ciclo completo (placa + peca + cabeca) custa ~10ms medidos, contra
        os 800ms de sleep que eu tinha posto por precaucao sem medir - ou seja,
        99% da latencia era espera inutil. Seguir o contador de quadros da
        camera da a menor latencia possivel e se auto-regula: se a analise
        ficar lenta, ela simplesmente pula quadros em vez de acumular atraso.
        """
        ultimo = -1
        while not self._parar.is_set():
            if not self.ligada:
                time.sleep(0.2)
                continue
            c = self.cams.get(self.indice_topo)
            if c is None or c._n == ultimo:
                time.sleep(0.01)
                continue
            ultimo = c._n
            try:
                self._analisa()
            except Exception as exc:
                with self._lock:
                    self._res["erro"] = f"{exc}"

    def _quadro(self):
        """Le o quadro CRU, nunca o anotado.

        Analisar o quadro ja desenhado cria realimentacao: o contorno tracado
        sobre a borda da placa e lido como parte dela na deteccao seguinte, e o
        quadrilatero encolhe a cada ciclo ate falhar. A grade verde desenhada
        tambem contamina o filtro de cor da peca.
        """
        c = self.cams.get(self.indice_topo)
        if c is None or c.frame_cru is None:
            return None
        return c.frame_cru.copy()

    def _analisa(self):
        img = self._quadro()
        if img is None:
            return
        h, w = img.shape[:2]
        cantos, erro = plano_mesa.acha_placa(img, (0, 0, w, h))
        H = None
        if cantos is not None:
            lados = [float(np.hypot(*(cantos[(i + 1) % 4] - cantos[i]))) for i in range(4)]
            # mesma guarda do plano_mesa: quadrilatero degenerado nao vira homografia
            if min(lados) > 10 and max(lados) / min(lados) <= 1.6:
                H = plano_mesa.homografia(cantos)
            else:
                cantos, erro = None, "quadrilatero degenerado"

        peca = self._acha_peca(img)
        cabeca = self._acha_cabeca(img)
        dupla = self._acha_dupla(img)
        with self._lock:
            self._res = {"placa": None if cantos is None else cantos.tolist(),
                         "H": None if H is None else H.tolist(),
                         "peca": peca, "cabeca": cabeca, "dupla": dupla,
                         "erro": erro, "t": time.time()}

    def _acha_dupla(self, img, roi=CABECA_ROI):
        """Os dois pontos azuis da garra: (servo escuro, adesivo claro).

        Devolve (A, B) ou None se algum dos dois nao aparecer. Um filtro largo
        pega os dois de uma vez e a separacao e por BRILHO - medir duas vezes
        com faixas de matiz diferentes daria dois detectores para manter, e
        matiz e o que menos separa esses dois azuis.
        """
        x0, y0, x1, y1 = roi
        hsv = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0),
                           cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, AZULADO_MIN, AZULADO_MAX)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        servo = adesivo = None
        for k in sorted(cont, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(k) < PONTO_AREA_MIN:
                break
            mm = cv2.moments(k)
            if mm["m00"] == 0:
                continue
            msk = np.zeros(m.shape, np.uint8)
            cv2.drawContours(msk, [k], -1, 255, -1)
            v = float(np.median(hsv[:, :, 2][msk > 0]))
            p = [round(x0 + mm["m10"] / mm["m00"], 1), round(y0 + mm["m01"] / mm["m00"], 1)]
            if v >= ADESIVO_V_MIN and adesivo is None:
                adesivo = p
            elif v <= SERVO_V_MAX and servo is None:
                servo = p
            if servo and adesivo:
                break
        if servo and adesivo:
            return servo, adesivo
        return None

    def _tcp_duplo(self, a, b):
        """TCP a partir dos dois pontos, sem usar o eixo da base."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        return (a[0] + self.tcp_ao_longo * dx + self.tcp_perp * (-dy),
                a[1] + self.tcp_ao_longo * dy + self.tcp_perp * dx)

    def _acha_cabeca(self, img, roi=CABECA_ROI):
        x0, y0, x1, y1 = roi
        hsv = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0),
                           cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, AZUL_MIN, AZUL_MAX)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = [x for x in c if cv2.contourArea(x) >= 150]
        if not c:
            return None
        mm = cv2.moments(max(c, key=cv2.contourArea))
        if mm["m00"] == 0:
            return None
        return [round(x0 + mm["m10"] / mm["m00"], 1),
                round(y0 + mm["m01"] / mm["m00"], 1)]

    def _acha_peca(self, img, roi=PECA_ROI):
        x0, y0, x1, y1 = roi
        img = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, VERDE_MIN, VERDE_MAX)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidatos = []
        for x in c:
            a = cv2.contourArea(x)
            if not (PECA_AREA[0] <= a <= PECA_AREA[1]):
                continue
            bx, by, bw, bh = cv2.boundingRect(x)
            if max(bw, bh) / max(1, min(bw, bh)) > 1.9:
                continue
            per = cv2.arcLength(x, True)
            # circularidade: a tampa da peca e redonda vista de cima; elastico
            # e sombra dao valores bem menores (0.1-0.3 contra ~0.6 medidos)
            circ = 4.0 * np.pi * a / (per * per) if per > 0 else 0.0
            if circ < 0.30:
                continue
            # Score combina circularidade E tamanho. So circularidade nao
            # bastou: o elastico verde da base do robo e pequeno mas redondo o
            # bastante para vencer, e o rastreador travou nele. O topo da peca
            # tem 14mm, o que da ~40px de caixa nesta vista - discriminador
            # bem mais forte que a forma sozinha.
            lado = max(bw, bh)
            erro_tam = abs(lado - LADO_ESPERADO_PX) / LADO_ESPERADO_PX
            score = erro_tam - circ            # menor score = melhor
            candidatos.append((score, bx + x0 + bw / 2.0, by + y0 + bh,
                               bx + x0, by + y0, bw, bh))

        pos = self.rastro.atualiza(candidatos)
        if pos is None or self.rastro.caixa is None:
            return None
        return self.rastro.caixa

    def estado(self):
        with self._lock:
            r = dict(self._res)
        saida = {"tcp_raio": self.tcp_raio, "tcp_angulo": self.tcp_angulo, "eixo_base": list(self.eixo_base),
                 "ligada": self.ligada, "camera": self.indice_topo,
                 "erro": r["erro"], "placa_ok": r["placa"] is not None,
                 "cabeca_px": r.get("cabeca")}
        # A PECA nao depende da CABECA. Estavam acoplados: peca_px, peca_centro_mm
        # e erro_mm ficavam todos dentro do "if cabeca", entao com o braco numa
        # pose em que a cabeca nao aparece a peca sumia da API mesmo estando
        # perfeitamente detectada e desenhada na tela. Quem consome via /api/visao
        # via None e concluia que a visao tinha quebrado.
        # So o erro_mm precisa dos dois - ele E a distancia entre eles.
        if r["peca"] and r["H"] is not None:
            bx, by, bw, bh = r["peca"]
            Hm = np.array(r["H"])
            saida["peca_px"] = [round(bx + bw / 2.0, 1), round(by + bh / 2.0, 1)]
            saida["peca_centro_mm"] = self._mm(Hm, (bx + bw / 2, by + bh / 2))
            saida["peca_mm"] = self._mm(Hm, (bx + bw / 2, by + bh))

        # TCP pelos DOIS pontos quando ambos aparecem - nao depende do eixo da
        # base, entao sobrevive ao braco se deslocar. O polar fica de reserva
        # para quando o adesivo estiver escondido.
        dupla = r.get("dupla")
        cab = r.get("cabeca")
        if dupla:
            a, b = dupla
            saida["servo_px"] = a
            saida["adesivo_px"] = b
            saida["tcp_origem"] = "dois pontos"
            t = self._tcp_duplo(a, b)
            saida["tcp_px"] = [round(t[0], 1), round(t[1], 1)]
            saida["tcp_ao_longo"] = self.tcp_ao_longo
            saida["tcp_perp"] = self.tcp_perp
        elif cab:
            saida["tcp_origem"] = "polar (adesivo nao visto)"
            t = self._tcp(cab)
            saida["tcp_px"] = [round(t[0], 1), round(t[1], 1)]
        if "tcp_px" in saida and "peca_centro_mm" in saida and r["H"] is not None:
            if True:
                t_mm = self._mm(np.array(r["H"]), saida["tcp_px"])
                c_mm = saida["peca_centro_mm"]
                saida["erro_mm"] = round(
                    ((c_mm[0] - t_mm[0]) ** 2 + (c_mm[1] - t_mm[1]) ** 2) ** 0.5, 1)
        return saida

    def _tcp(self, cab):
        """Cabeca deslocada para fora do eixo, girada pelo angulo de montagem."""
        vx, vy = cab[0] - self.eixo_base[0], cab[1] - self.eixo_base[1]
        n = (vx * vx + vy * vy) ** 0.5
        if n < 1e-6:
            return (cab[0], cab[1])
        ux, uy = vx / n, vy / n
        a = np.radians(self.tcp_angulo)
        ca, sa = np.cos(a), np.sin(a)
        rx, ry = ux * ca - uy * sa, ux * sa + uy * ca
        return (cab[0] + self.tcp_raio * rx, cab[1] + self.tcp_raio * ry)

    @staticmethod
    def _mm(H, p):
        q = cv2.perspectiveTransform(
            np.array([[[float(p[0]), float(p[1])]]], dtype=np.float32), H)[0][0]
        return [round(float(q[0]), 1), round(float(q[1]), 1)]

    # ---- desenho ----
    def desenhar(self, frame, indice):
        if not self.ligada or indice != self.indice_topo:
            return frame
        with self._lock:
            r = dict(self._res)
        if r["placa"] is None:
            cv2.putText(frame, "placa 87mm nao detectada", (14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255), 2)
            return frame

        cantos = np.array(r["placa"], dtype=np.float32)
        H = np.array(r["H"], dtype=np.float32) if r["H"] is not None else None
        cv2.polylines(frame, [cantos.astype(int)], True, COR_PLACA, 2)
        for i, c in enumerate(cantos):
            cv2.circle(frame, (int(c[0]), int(c[1])), 5, COR_PLACA, -1)

        if H is not None:
            self._grade(frame, H)
            cv2.putText(frame, "placa MINDERA 87mm = referencia do plano",
                        (int(cantos[:, 0].min()), int(cantos[:, 1].min()) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_PLACA, 1)

        cab = r.get("cabeca")
        dupla = r.get("dupla")
        tcp = None
        if dupla:
            # Dois pontos: desenha os dois e a reta entre eles, que E a
            # orientacao medida. Ver a reta na tela e o jeito rapido de
            # perceber que a deteccao trocou os pontos ou pegou algo errado.
            a, b = dupla
            ap = (int(a[0]), int(a[1]))
            bp = (int(b[0]), int(b[1]))
            cv2.line(frame, ap, bp, COR_DUPLA, 2)
            cv2.circle(frame, ap, 9, COR_CABECA, 2)
            cv2.putText(frame, "servo", (ap[0] - 42, ap[1] - 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COR_CABECA, 1)
            cv2.circle(frame, bp, 9, COR_DUPLA, 2)
            cv2.putText(frame, "adesivo", (bp[0] + 12, bp[1] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COR_DUPLA, 1)
            d = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            cv2.putText(frame, f"{d:.0f}px", (int((a[0]+b[0])/2) + 8,
                                              int((a[1]+b[1])/2) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COR_DUPLA, 1)
            tcp = self._tcp_duplo(a, b)
            tp = (int(tcp[0]), int(tcp[1]))
            cv2.line(frame, ap, tp, COR_TCP, 1)
            cv2.circle(frame, tp, 12, COR_TCP, 2)
            cv2.drawMarker(frame, tp, COR_TCP, cv2.MARKER_CROSS, 18, 2)
            cv2.putText(frame, "TCP", (tp[0] + 15, tp[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_TCP, 2)
            cv2.putText(frame, "TCP por 2 pontos", (tp[0] + 15, tp[1] + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COR_DUPLA, 1)
        elif cab:
            cp = (int(cab[0]), int(cab[1]))
            cv2.circle(frame, cp, 10, COR_CABECA, 2)
            cv2.putText(frame, "cabeca", (cp[0] - 26, cp[1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COR_CABECA, 1)
            tcp = self._tcp(cab)
            tp = (int(tcp[0]), int(tcp[1]))
            cv2.line(frame, cp, tp, COR_CABECA, 1)
            cv2.circle(frame, tp, 12, COR_TCP, 2)
            cv2.drawMarker(frame, tp, COR_TCP, cv2.MARKER_CROSS, 18, 2)
            cv2.putText(frame, "TCP", (tp[0] + 15, tp[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_TCP, 2)
            cv2.putText(frame, "TCP polar (sem adesivo)", (tp[0] + 15, tp[1] + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COR_CABECA, 1)

        if r["peca"]:
            bx, by, bw, bh = r["peca"]
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), COR_PECA, 2)
            base = (bx + bw // 2, by + bh)
            cv2.drawMarker(frame, base, COR_PECA, cv2.MARKER_CROSS, 16, 2)
            if H is not None:
                x, y = self._mm(H, base)
                cv2.putText(frame, f"peca base ({x:.0f}, {y:.0f}) mm",
                            (bx - 30, by + bh + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COR_TEXTO, 2)
                cv2.putText(frame, f"peca base ({x:.0f}, {y:.0f}) mm",
                            (bx - 30, by + bh + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COR_PECA, 1)
            # O que precisa ir a zero e a distancia TCP <-> CENTRO da peca.
            # Centro, e nao a base dela: o TCP fica na altura em que as pincas
            # abracam o objeto, nao no ponto em que ele toca a mesa.
            centro_peca = (bx + bw // 2, by + bh // 2)
            cv2.drawMarker(frame, centro_peca, COR_PECA, cv2.MARKER_TILTED_CROSS, 12, 1)
            if tcp:
                cv2.line(frame, (int(tcp[0]), int(tcp[1])), centro_peca, (0, 200, 200), 2)
                if H is not None:
                    cx, cy = self._mm(H, tcp)
                    px, py = self._mm(H, centro_peca)
                    d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
                    meio = (int((tcp[0] + centro_peca[0]) / 2),
                            int((tcp[1] + centro_peca[1]) / 2))
                    cv2.putText(frame, f"{d:.0f} mm", (meio[0] + 6, meio[1] - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                    cv2.putText(frame, f"{d:.0f} mm", (meio[0] + 6, meio[1] - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 220), 1)
        return frame

    def _grade(self, frame, H):
        """Grade de 1cm no plano da mesa, projetada de volta na imagem.

        Vale mais que um numero: se a grade acompanhar as bordas reais da mesa
        e ficar com celulas coerentes, a homografia esta boa. Se ela entortar
        ou 'derreter', a calibracao esta ruim e da para ver a olho nu.
        """
        Hi = np.linalg.inv(H)
        h, w = frame.shape[:2]
        pts = []
        # 2cm em vez de 1cm, e faixa curta: grade densa demais vira ruido
        # visual e esconde justamente o que deveria deixar conferir.
        LIM = 140
        for v in range(-LIM, LIM + 1, 20):
            pts.append([[float(-LIM), float(v)], [float(LIM), float(v)]])
            pts.append([[float(v), float(-LIM)], [float(v), float(LIM)]])
        arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(arr, Hi).reshape(-1, 2, 2)
        for (a, b) in proj:
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            if max(abs(a[0]), abs(b[0])) > 4 * w or max(abs(a[1]), abs(b[1])) > 4 * h:
                continue
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     COR_GRADE, 1, cv2.LINE_AA)
