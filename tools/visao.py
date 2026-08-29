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
PECA_AREA = (150, 9000)   # teto subido: a peca nova da 5361 (a antiga dava ~1000)
# Recorte da area util. Sem ele o filtro de verde pega o sapo de pelucia, o
# cobertor e a tralha da bancada - ja aconteceu, e a sobreposicao mostrou o
# erro na hora, marcando "peca" em cima do cobertor.
PECA_ROI = (450, 55, 900, 580)   # teto subido de y=140 para y=55: na altura de
# transporte a peca subia acima da janela e sumia justo quando eu precisava medir
# o desvio TCP-peca para acertar o pote. Sem esse numero a entrega vira chute.
# x1 apertado para 900: com 1080 entravam os verdes do canto superior direito
# (em x 930..975) e um deles passava nos filtros, roubando a trava. O pote fica
# em x~484 e a peca sempre abaixo de x~700, entao 900 sobra.
# quadros sem confirmacao apos os quais peca_px deixa de ser publicada
VALIDADE_PECA_QUADROS = 3
# topo da peca: 14mm reais, ~40px de caixa nesta vista
LADO_ESPERADO_PX = 97.0   # carretel verde grande; a peca antiga media 42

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
PONTO_AREA_MIN = 95   # com a erosao 3x3 o adesivo fica em ~154
# quanto de cada leitura nova entra na media; menor = mais suave, mais atraso
ALFA_SUAVE = 0.45

# TCP como combinacao dos dois pontos, em fracoes do vetor servo->adesivo.
# Ajustavel em /api/visao como qualquer outra calibracao.
# Triangulo EQUILATERO: 0.5 ao longo, -sqrt(3)/2 na perpendicular. Palpite do
# dono da bancada, confirmado - os tres lados deram 86.7px iguais.
COR_EIXO_BOCA = (255, 130, 255)   # eixo de aproximacao da garra
TCP_AO_LONGO_PADRAO = 0.8578
TCP_PERPENDICULAR_PADRAO = -0.9283  # ajustado no olho pelo dono da bancada
# Distancia servo<->adesivo no momento em que os coeficientes acima foram
# calibrados. O triangulo e rigido, entao essa distancia so muda se o adesivo
# SE MOVEU - e ai a calibracao caducou. Nesta bancada ele se soltou e a
# distancia passou de 86.7 para 126.6px, invalidando os coeficientes sem que
# nada avisasse. Guardar a assinatura transforma isso em aviso na tela.
DIST_DUPLA_CALIBRADA = 72.0
DIST_DUPLA_TOLERANCIA = 20.0
# A distancia entre os dois marcadores NAO e constante: ela cresce com a
# altura da garra, por perspectiva. Medido nesta bancada: 65.4px em z=26 e
# 80.1px em z=115, subindo suave. Um valor unico com tolerancia apertada
# acusaria descalibracao so por o braco ter subido. A faixa larga ainda
# pega o que interessa - a deteccao pular para outro azul da cena, que
# deslocava a distancia em ~30px de um quadro para o outro.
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
COR_EIXO = (200, 120, 255)   # roxo: ponto virtual, nao um objeto real
COR_GRADE_IK = (90, 220, 255)  # amarelo-claro: o mundo que a cinematica acredita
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
        self._dist_dupla = None
        self._dupla_suspeita = 0
        self._suave = {}          # media exponencial por ponto
        # GRADE DA CINEMATICA, em tres parametros com sentido fisico em vez de
        # uma matriz crua. A versao automatica derivava a matriz do eixo de
        # arco + pose de repouso + escala do modelo, e por isso HERDAVA o erro
        # de todos eles - a ultima da fila acumula. Ajustada a mao, ela vira
        # uma referencia independente: o operador alinha com o que ve.
        # Ancora no eixo da base (o ponto rosa) MAIS um deslocamento fino em
        # pixel. Assim a grade nao vira parametro solto: ela continua presa ao
        # eixo medido, e o offset serve para corrigir o resto no olho sem ter
        # de refazer a varredura de arco.
        self.grade_offset_x = 7.0     # px, a partir do eixo da base
        self.grade_offset_y = 14.0
        self.grade_angulo = -53.0     # direcao do +X, em graus no quadro
        self.grade_escala = 0.48      # mm por pixel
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
        # EROSAO ate o nucleo estavel. O adesivo e metalizado: a borda dele
        # cintila conforme a luz, e cada pixel de franja que entra ou sai puxa
        # o centroide. Medido com o braco PARADO: adesivo oscilava 1.58px de
        # desvio (5.5px de amplitude) contra 0.17px do corpo do servo, quase
        # dez vezes pior - e o TCP herdava isso inteiro. O miolo nao cintila.
        # 3x3, nao 5x5: com 5x5 o adesivo caia de 283 para 31 de area, abaixo
        # do minimo, e o _acha_dupla devolvia None - o TCP caia no polar em
        # silencio. Eu medi o ruido nesse estado e comemorei 0.12px que eram do
        # polar, nao dos dois pontos. Conferir tcp_origem faz parte da medida.
        # COSTURA antes de erodir. Em pose baixa e esticada o marcador de tras
        # aparece de esguelha e a mascara sai picada: medido, um dos dois virou
        # tres cacos de 68, 40 e 32px, todos abaixo do minimo de 95, e o par
        # nunca fechava - o TCP caia no polar em 14 de 14 quadros. Fechar com
        # 7x7 junta os cacos do MESMO marcador; os dois ficam a ~65px um do
        # outro, longe demais para se fundirem.
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pontos = []
        for k in sorted(cont, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(k) < PONTO_AREA_MIN:
                break
            mm = cv2.moments(k)
            if mm["m00"] == 0:
                continue
            msk = np.zeros(m.shape, np.uint8)
            cv2.drawContours(msk, [k], -1, 255, -1)
            pontos.append(([round(x0 + mm["m10"] / mm["m00"], 1),
                            round(y0 + mm["m01"] / mm["m00"], 1)],
                           float(np.median(hsv[:, :, 2][msk > 0]))))
            if len(pontos) == 2:
                break
        if len(pontos) < 2:
            return None
        servo, adesivo = self._papeis(pontos)
        if servo is None:
            return None
        # Triangulo RIGIDO: os tres pontos estao parafusados na mesma peca,
        # entao a distancia servo<->adesivo so pode variar DEVAGAR, acompanhando
        # a altura da garra. Salto brusco significa que a deteccao trocou de
        # alvo - pegou outro azul da cena. Mesma continuidade temporal que
        # salvou a deteccao da peca quando ela travou na alca verde da base.
        d = ((adesivo[0] - servo[0]) ** 2 + (adesivo[1] - servo[1]) ** 2) ** 0.5
        if self._dist_dupla is not None and abs(d - self._dist_dupla) > 40:
            self._dupla_suspeita += 1
            if self._dupla_suspeita < 3:      # exige persistencia para aceitar
                return None
        self._dupla_suspeita = 0
        self._dist_dupla = d
        # Media exponencial leve. O braco se move devagar entre analises, entao
        # o atraso que isso introduz e pequeno perto do ruido que remove.
        for nome, ponto in (("servo", servo), ("adesivo", adesivo)):
            ant = self._suave.get(nome)
            if ant is None:
                self._suave[nome] = list(ponto)
            else:
                for i in (0, 1):
                    ant[i] = ALFA_SUAVE * ponto[i] + (1 - ALFA_SUAVE) * ant[i]
        return ([round(v, 1) for v in self._suave["servo"]],
                [round(v, 1) for v in self._suave["adesivo"]])

    def _papeis(self, pontos):
        """Quem e o ponto A (servo) e quem e o B (adesivo), dados os dois blobs.

        Isso era decidido por BRILHO - escuro=servo, claro=adesivo - e
        funcionava enquanto os marcadores eram FISICAMENTE diferentes: um corpo
        de servo azul escuro e um adesivo metalizado claro. Com dois marcadores
        IGUAIS o criterio morre: os dois medem V~70, os dois caem em 'servo', o
        par nunca fecha e o TCP cai no polar sem avisar - foi exatamente o que
        aconteceu quando o adesivo da Intel foi trocado por um segundo ponto
        azul igual ao primeiro.

        Geometria separa sem depender de aparencia. Os dois marcadores estao
        montados um de cada lado do eixo do braco, entao o SINAL do afastamento
        perpendicular a esse eixo e fixo pela montagem - e sobrevive a rotacao
        da base, que gira os dois juntos. Distancia ate a base nao serviria:
        medida aqui, os dois ficam a 236 e 233px, praticamente empatados.
        """
        (p1, v1), (p2, v2) = pontos
        if self.eixo_base is not None:
            c = np.array([(p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0])
            u = c - np.array(self.eixo_base, dtype=float)
            n = float(np.linalg.norm(u))
            if n > 1e-6:
                u = u / n
                perp = np.array([-u[1], u[0]])
                s1 = float((np.array(p1, dtype=float) - c) @ perp)
                return (p1, p2) if s1 < 0 else (p2, p1)
        # sem eixo conhecido nao da para usar geometria: volta ao brilho
        if v1 >= ADESIVO_V_MIN and v2 <= SERVO_V_MAX:
            return p2, p1
        if v2 >= ADESIVO_V_MIN and v1 <= SERVO_V_MAX:
            return p1, p2
        return None, None

    def _eixo_boca(self, a, b):
        """(origem, direcao) do eixo de aproximacao da garra.

        Origem no PONTO MEDIO dos dois marcadores e direcao PERPENDICULAR ao
        segmento entre eles - os dois ficam um de cada lado da garra, entao a
        reta que os liga atravessa a boca e a normal dela e para onde a boca
        aponta. Eu usava (TCP - marcador A), que nao e nem uma coisa nem outra:
        saia enviesada para o lado do marcador A e mentia sobre o alinhamento.

        O sinal da normal vem do proprio TCP, que foi calibrado no vao entre as
        pincas: das duas normais possiveis, a valida e a que aponta para ele.
        """
        mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        vx, vy = b[0] - a[0], b[1] - a[1]
        n = (vx * vx + vy * vy) ** 0.5
        if n < 1e-6:
            return None
        ux, uy = -vy / n, vx / n
        t = self._tcp_duplo(a, b)
        if (t[0] - mx) * ux + (t[1] - my) * uy < 0:
            ux, uy = -ux, -uy
        return (mx, my), (ux, uy)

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
        # Nao publicar posicao que nenhum candidato confirmou ha varios quadros.
        # O rastreador segura a trava ate 'paciencia' quadros para conseguir
        # reancorar, mas quem consome nao distingue memoria de medida. Quando a
        # peca CAIU de lado ela parou de passar no teste de circularidade (0.27
        # contra 0.30) e o sistema seguiu publicando a ultima posicao com cara
        # de leitura boa: deu peca_robo (18.6, 11.4), dentro da propria base do
        # robo, e provavelmente foi ela nos saltos de 261px do laco visual.
        # Memoria velha e pior que ausencia - ausencia pelo menos para o laco.
        if self.rastro.perdidos > VALIDADE_PECA_QUADROS:
            return None
        return self.rastro.caixa

    def estado(self):
        with self._lock:
            r = dict(self._res)
        saida = {"tcp_raio": self.tcp_raio, "tcp_angulo": self.tcp_angulo, "eixo_base": list(self.eixo_base),
                 "grade_origem": [round(self.eixo_base[0] + self.grade_offset_x, 1),
                                  round(self.eixo_base[1] + self.grade_offset_y, 1)],
                 "grade_offset_x": self.grade_offset_x,
                 "grade_offset_y": self.grade_offset_y,
                 "grade_angulo": self.grade_angulo, "grade_escala": self.grade_escala,
                 "ligada": self.ligada, "camera": self.indice_topo,
                 "erro": r["erro"], "placa_ok": r["placa"] is not None,
                 "cabeca_px": r.get("cabeca")}
        # A PECA nao depende da CABECA. Estavam acoplados: peca_px, peca_centro_mm
        # e erro_mm ficavam todos dentro do "if cabeca", entao com o braco numa
        # pose em que a cabeca nao aparece a peca sumia da API mesmo estando
        # perfeitamente detectada e desenhada na tela. Quem consome via /api/visao
        # via None e concluia que a visao tinha quebrado.
        # So o erro_mm precisa dos dois - ele E a distancia entre eles.
        # PIXEL nao depende de homografia; so o MILIMETRO depende. Estavam
        # juntos, e o resultado era uma cascata: peca encostada na placa faz o
        # contorno dela sair com 5 ou 6 lados em vez de 4, a placa nao e
        # detectada, e a peca - perfeitamente visivel - sumia junto. Quem
        # consome via API concluia que a visao inteira tinha caido.
        if r["peca"]:
            bx, by, bw, bh = r["peca"]
            saida["peca_px"] = [round(bx + bw / 2.0, 1), round(by + bh / 2.0, 1)]
            # base da peca (onde ela toca a mesa) no referencial do ROBO
            saida["peca_robo"] = self.pixel_para_robo((bx + bw / 2.0, by + bh))
            if r["H"] is not None:
                Hm = np.array(r["H"])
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
            saida["tcp_robo"] = self.pixel_para_robo(t)
            dist = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            saida["dist_dupla"] = round(dist, 1)
            if abs(dist - DIST_DUPLA_CALIBRADA) > DIST_DUPLA_TOLERANCIA:
                saida["tcp_suspeito"] = (
                    f"adesivo a {dist:.0f}px do servo, calibrado com "
                    f"{DIST_DUPLA_CALIBRADA:.0f}px - o adesivo se moveu e os "
                    f"coeficientes do TCP nao valem mais")
            saida["tcp_ao_longo"] = self.tcp_ao_longo
            saida["tcp_perp"] = self.tcp_perp
        elif cab:
            saida["tcp_origem"] = "polar (adesivo nao visto)"
            t = self._tcp(cab)
            saida["tcp_px"] = [round(t[0], 1), round(t[1], 1)]
            saida["tcp_robo"] = self.pixel_para_robo(t)
        # erro em pixel sempre que os dois aparecem; em mm so com homografia
        if "tcp_px" in saida and "peca_px" in saida:
            saida["erro_px"] = round(float(np.hypot(
                saida["peca_px"][0] - saida["tcp_px"][0],
                saida["peca_px"][1] - saida["tcp_px"][1])), 1)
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
        sem_placa = r["placa"] is None
        if sem_placa:
            cv2.putText(frame, "placa 87mm nao detectada - sem milimetros,",
                        (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2)
            cv2.putText(frame, "mas peca e TCP continuam em pixel",
                        (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2)

        H = np.array(r["H"], dtype=np.float32) if r["H"] is not None else None
        if not sem_placa:
            cantos = np.array(r["placa"], dtype=np.float32)
            cv2.polylines(frame, [cantos.astype(int)], True, COR_PLACA, 2)
            for c in cantos:
                cv2.circle(frame, (int(c[0]), int(c[1])), 5, COR_PLACA, -1)
            if H is not None and self.grade_escala is None:
                self._grade(frame, H)
                cv2.putText(frame, "placa MINDERA 87mm = referencia do plano",
                            (int(cantos[:, 0].min()), int(cantos[:, 1].min()) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_PLACA, 1)

        self._grade_ik(frame)

        # EIXO DA BASE desenhado: e um ponto VIRTUAL, calculado por varredura
        # de arco, e foi o numero que mais envelheceu nesta bancada - o braco
        # se deslocou duas vezes numa sessao e levou o eixo junto, sem nada na
        # tela denunciando. Desenhado, basta olhar: se a cruz nao estiver sobre
        # o parafuso central do robo, a calibracao caducou.
        ex, ey = int(self.eixo_base[0]), int(self.eixo_base[1])
        cv2.drawMarker(frame, (ex, ey), COR_EIXO, cv2.MARKER_TILTED_CROSS, 20, 2)
        cv2.circle(frame, (ex, ey), 7, COR_EIXO, 1)
        cv2.putText(frame, "eixo da base (calculado)", (ex + 14, ey + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COR_EIXO, 1)

        cab = r.get("cabeca")
        # centro da peca calculado ANTES do bloco do TCP: o eixo da boca precisa
        # dele para mostrar o afastamento lateral, mas a peca so e desenhada
        # depois. Centro, e nao a base: e na altura do centro que as pincas
        # abracam o objeto.
        peca_centro = None
        if r["peca"]:
            _bx, _by, _bw, _bh = r["peca"]
            peca_centro = (_bx + _bw / 2.0, _by + _bh / 2.0)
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
            # EIXO DA BOCA: a reta que sai da garra para a frente. E ela que
            # diz se ja esta alinhado - o que precisa zerar nao e a distancia
            # ate a peca e sim o afastamento LATERAL dela em relacao a este
            # eixo. Zerado o lateral, o resto e so avancar em linha reta, e
            # avancar num sentido so nao paga folga (que custa ~10mm a cada
            # inversao). Sem a reta desenhada eu ficava perseguindo a distancia
            # total, que mistura as duas coisas.
            eu = self._eixo_boca(a, b)
            if eu is not None:
                (ox, oy), (ux, uy) = eu
                cv2.circle(frame, (int(ox), int(oy)), 4, COR_EIXO_BOCA, -1)
                p1 = (int(ox - ux * 30), int(oy - uy * 30))
                p2 = (int(ox + ux * 250), int(oy + uy * 250))
                cv2.line(frame, p1, p2, COR_EIXO_BOCA, 1, cv2.LINE_AA)
                cv2.putText(frame, "eixo da boca", (p2[0] + 6, p2[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, COR_EIXO_BOCA, 1,
                            cv2.LINE_AA)
                if peca_centro is not None:
                    dx = peca_centro[0] - ox
                    dy = peca_centro[1] - oy
                    lado = dx * (-uy) + dy * ux          # o que precisa zerar
                    frente = dx * ux + dy * uy           # o que so precisa avancar
                    pe = (int(ox + ux * frente), int(oy + uy * frente))
                    cv2.line(frame, pe, (int(peca_centro[0]), int(peca_centro[1])),
                             COR_EIXO_BOCA, 2, cv2.LINE_AA)
                    cv2.putText(frame, f"lado {lado:+.0f}px", (pe[0] + 8, pe[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, f"lado {lado:+.0f}px", (pe[0] + 8, pe[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_EIXO_BOCA, 1,
                                cv2.LINE_AA)
                    cv2.putText(frame, f"frente {frente:.0f}px", (pe[0] + 8, pe[1] + 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, f"frente {frente:.0f}px", (pe[0] + 8, pe[1] + 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_EIXO_BOCA, 1,
                                cv2.LINE_AA)
            cv2.line(frame, (ex, ey), tp, COR_EIXO, 1, cv2.LINE_AA)
            raio = ((tp[0] - ex) ** 2 + (tp[1] - ey) ** 2) ** 0.5
            mx, my = (ex + tp[0]) // 2, (ey + tp[1]) // 2
            cv2.putText(frame, f"r={raio:.0f}px", (mx + 6, my),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COR_EIXO, 1)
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
                # Halo com espessura IMPAR em relacao ao texto (3 contra 1), nao
                # 2 contra 1: o traco cresce para os dois lados, entao uma
                # diferenca de 1 sobra meio pixel de um lado so e o texto
                # aparece torto dentro do proprio contorno. Mesmo par usado
                # logo abaixo no texto dos milimetros, que sai alinhado.
                txt = f"peca base ({x:.0f}, {y:.0f}) mm"
                org = (bx - 30, by + bh + 22)
                cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            COR_TEXTO, 3, cv2.LINE_AA)
                cv2.putText(frame, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            COR_PECA, 1, cv2.LINE_AA)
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

    def pixel_para_robo(self, p):
        """Pixel -> (x, y) em mm no referencial do ROBO, pela grade ajustada.

        A grade era so desenho: bonita e inutil, porque ninguem a lia na hora
        de converter. Aqui ela vira a ponte de verdade - e como o operador a
        alinha no olho contra as marcas de 100mm do papel, a conversao para de
        herdar o erro do modelo (elos, ancoras, escala) e passa a depender so
        do que se ve.
        """
        if self.eixo_base is None:
            return None
        a = np.radians(self.grade_angulo)
        ux = np.array([np.cos(a), np.sin(a)])
        uy = np.array([-ux[1], ux[0]])
        d = np.array([p[0] - (self.eixo_base[0] + self.grade_offset_x),
                      p[1] - (self.eixo_base[1] + self.grade_offset_y)], dtype=float)
        return [round(float(d @ ux) * self.grade_escala, 1),
                round(float(d @ uy) * self.grade_escala, 1)]

    def _grade_ik(self, frame, passo=25, xs=(0, 225), ys=(-100, 175)):
        """Grade X,Y da CINEMATICA projetada no chao.

        Nao e o mundo real: e o mundo que o modelo acredita. Desenhada por
        cima da mesa, ela deixa visivel o que antes so aparecia como erro de
        movimento - se as linhas nao caem onde deveriam, a calibracao esta
        mentindo, e da para ver antes de mandar o braco.
        """
        # ANCORADA no eixo da base (o ponto rosa). A origem da cinematica E o
        # eixo de rotacao, por definicao - entao ela nao e parametro livre:
        # deriva de onde o eixo foi medido. Sobram angulo e escala para ajuste.
        if self.eixo_base is None:
            return
        origem = (self.eixo_base[0] + self.grade_offset_x,
                  self.eixo_base[1] + self.grade_offset_y)
        a = np.radians(self.grade_angulo)
        ux = np.array([np.cos(a), np.sin(a)])
        uy = np.array([-ux[1], ux[0]])
        M = np.zeros((3, 2))
        M[0] = ux / self.grade_escala      # 1mm em X -> pixels
        M[1] = uy / self.grade_escala
        M[2] = np.array(origem, dtype=np.float64)
        h, w = frame.shape[:2]

        def px(x, y):
            p = np.array([x, y, 1.0]) @ M
            return int(round(p[0])), int(round(p[1]))

        for x in range(xs[0], xs[1] + 1, passo):
            cv2.line(frame, px(x, ys[0]), px(x, ys[1]), COR_GRADE_IK, 1, cv2.LINE_AA)
        for y in range(ys[0], ys[1] + 1, passo):
            cv2.line(frame, px(xs[0], y), px(xs[1], y), COR_GRADE_IK, 1, cv2.LINE_AA)
        # eixos e origem do modelo
        o = px(0, 0)
        cv2.circle(frame, o, 8, COR_GRADE_IK, 2)
        cv2.putText(frame, "(0,0) da cinematica", (o[0] + 12, o[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COR_GRADE_IK, 1)
        cv2.arrowedLine(frame, o, px(100, 0), COR_GRADE_IK, 2, tipLength=0.08)
        cv2.putText(frame, "+X", px(108, 0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COR_GRADE_IK, 2)
        cv2.arrowedLine(frame, o, px(0, 100), COR_GRADE_IK, 2, tipLength=0.08)
        cv2.putText(frame, "+Y", px(0, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COR_GRADE_IK, 2)
        for x in range(xs[0], xs[1] + 1, 50):
            for y in range(ys[0], ys[1] + 1, 50):
                p = px(x, y)
                if 0 <= p[0] < w and 0 <= p[1] < h:
                    cv2.putText(frame, f"{x},{y}", (p[0] + 3, p[1] - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.32, COR_GRADE_IK, 1)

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
