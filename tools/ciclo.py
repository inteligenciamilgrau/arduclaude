"""
Ciclo completo: acha a peca, pega, leva ate o pote e solta.

Tudo aqui foi aprendido apanhando na bancada. As decisoes que parecem
arbitrarias sao as que custaram caro:

EIXO DA BOCA. O que precisa zerar nao e a distancia ate a peca, e o
afastamento LATERAL dela em relacao a reta que sai da garra. Distancia total
mistura duas coisas de naturezas diferentes: o lado exige manobra, a frente e
so avancar. O eixo nasce no PONTO MEDIO dos dois marcadores e aponta na
PERPENDICULAR ao segmento entre eles - foi o dono da bancada que corrigiu isso;
antes eu usava (TCP - marcador A), que sai enviesado e mente sobre o
alinhamento.

NAO SE PERSEGUE O 'LADO' DIRETAMENTE. Corrigir o lado gira a base, e girar a
base gira o proprio eixo contra o qual o lado e medido - a referencia se mexe
junto com a correcao e o laco oscila (medido: 147 -> 97 -> 107 -> -145 -> -182
px). Por isso a mira e um ALVO FIXO NA IMAGEM: o ponto que fica alinhado e
ATRAS_PX atras da peca. Contra alvo parado o laco converge liso
(127.9 -> 27.2 -> 13.4 -> 9.7px).

ZONA MORTA. Passo no mesmo sentido e fiel ate ~2mm; INVERTER o sentido custa
~10mm de curso comandado (mandar 10mm para tras rende 1.3mm reais). Entao:
todo passo curto leva CORRIDA_MM de corrida antes, e a aproximacao final e um
recuo unico seguido de avanco continuo - assim a folga e paga uma vez so.

CONFERIR TODO MOVIMENTO. A folga engole comandos em silencio e o programa segue
achando que andou. Aqui cada deslocamento e comparado com o que a matriz previa.

APERTO. Detectar o contato nao basta para segurar: contato em 2175us, fechar
+50 escorregou duas vezes, +150 segurou o transporte inteiro.

SO QUADROS COM OS DOIS PONTOS. Quando o TCP cai na definicao polar de reserva
ele vira outro ponto, ~60px longe. Misturar as duas definicoes numa mediana
envenena a medida sem dar erro nenhum.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/ciclo.py --ensaiar      # so mede e planeja, nao pega
    "$PY" tools/ciclo.py --executar
    "$PY" tools/ciclo.py --executar --pote 505,96
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

BASE = "http://127.0.0.1:5000"
CANAL_GARRA = 12

Z_TRABALHO = 53.0        # altura em que as pincas abracam o corpo da peca
Z_TRANSPORTE = 120.0     # passa por cima da borda do pote e mantem a peca no ROI
ATRAS_PX = 60.0          # de quanto atras da peca o avanco comeca
PASSO_AVANCO_MM = 6.0
CORRIDA_MM = 30.0        # > 10mm de folga, com margem
APERTO_ALEM_US = 150     # alem do contato; +50 escorrega
GARRA_ABERTA_US = 1950   # 1900 e o batente; abaixo disso a placa reinicia
GARRA_TETO_US = 2400
MEXEU_PX = 4.0           # peca se deslocou = encostei nela


def post(rota, dados, timeout=25):
    req = urllib.request.Request(
        BASE + rota, data=json.dumps(dados).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        return json.loads(e.read().decode())


def cmd(linha):
    return post("/api/enviar", {"cmd": linha})


def quadro():
    b = urllib.request.urlopen(BASE + "/video/1/cru", timeout=20).read()
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def ler(n=9, espera=0.13, assentar=True):
    """Mediana de n leituras, SO dos quadros em que o TCP veio dos dois pontos.

    Antes de medir, ESPERA A LEITURA PARAR DE MUDAR. Os marcadores passam por
    media exponencial (alfa 0.45), entao depois de um movimento a posicao
    publicada ainda vem correndo atras da real por varios quadros. Esperar um
    tempo fixo e apostar; quem decide quando a imagem assentou e a propria
    imagem. Sem isso a mediana pega o transiente e o laco corrige em cima de
    lag - foi o dono da bancada que apontou.
    """
    if assentar:
        t0 = time.time()
        hist = []
        while time.time() - t0 < 6.0:
            d = json.load(urllib.request.urlopen(BASE + "/api/visao", timeout=8))
            if d.get("tcp_origem") == "dois pontos" and d.get("tcp_px"):
                hist.append(np.array(d["tcp_px"]))
                if len(hist) >= 4:
                    u = np.array(hist[-4:])
                    if float(np.max(np.linalg.norm(u - u.mean(0), axis=1))) < 0.6:
                        break
            time.sleep(0.12)
    campos = {"tcp_px": [], "peca_px": [], "servo_px": [], "adesivo_px": []}
    for _ in range(n):
        d = json.load(urllib.request.urlopen(BASE + "/api/visao", timeout=8))
        if d.get("tcp_origem") == "dois pontos":
            for k in campos:
                if d.get(k):
                    campos[k].append(d[k])
        time.sleep(espera)
    o = {k: (np.median(np.array(v), 0) if len(v) >= 4 else None)
         for k, v in campos.items()}
    if o["servo_px"] is None or o["adesivo_px"] is None:
        return None
    a, b = o["servo_px"], o["adesivo_px"]
    mid = (a + b) / 2.0
    v = b - a
    u = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    if (o["tcp_px"] - mid) @ u < 0:
        u = -u
    o["mid"], o["u"], o["nlat"] = mid, u, np.array([-u[1], u[0]])
    o["frente_tcp"] = float((o["tcp_px"] - mid) @ u)
    if o["peca_px"] is not None:
        w = o["peca_px"] - mid
        o["lado"] = float(w @ o["nlat"])
        o["frente"] = float(w @ u)
    return o


class Braco:
    def __init__(self):
        c = json.load(urllib.request.urlopen(BASE + "/api/cinematica", timeout=10))
        if not c.get("xyz"):
            raise SystemExit("cinematica sem pose - mexa os sliders uma vez "
                             "(depois de reiniciar a placa os canais ficam soltos)")
        self.x, self.y, self.z = c["xyz"]["x"], c["xyz"]["y"], c["xyz"]["z"]
        self.M = None

    def ir(self, x=None, y=None, z=None, ms=700, espera=1.7):
        alvo = dict(x=float(self.x if x is None else x),
                    y=float(self.y if y is None else y),
                    z=float(self.z if z is None else z), ms=ms)
        r = post("/api/cinematica/ir", alvo)
        if r.get("ok"):
            self.x, self.y, self.z = alvo["x"], alvo["y"], alvo["z"]
            time.sleep(espera)
        return r

    def desloca(self, d, ms=700):
        """Anda (dx, dy) mm. Passo curto ganha corrida no MESMO eixo do passo.

        O destino e calculado ANTES da corrida. Escrito na ordem obvia - recuar
        e depois somar o passo - a corrida ja tinha mexido self.x, e o passo saia
        30mm curto: o alinhamento quicava 122 -> 52 -> 63 -> 52px em vez de
        convergir, e eu culpei o ganho.
        """
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return {"ok": True}
        destino = (self.x + d[0], self.y + d[1])
        if n < 15.0:
            u = d / n
            self.ir(destino[0] - u[0] * CORRIDA_MM,
                    destino[1] - u[1] * CORRIDA_MM, ms=ms)
        return self.ir(destino[0], destino[1], ms=ms)

    def longe_dos_batentes(self, folga=45):
        """Nenhuma junta pode estar colada num limite na hora de sondar."""
        c = json.load(urllib.request.urlopen(BASE + "/api/cinematica", timeout=10))
        j = json.load(open("tools/juntas.json", encoding="utf-8"))["juntas"]
        for n, u in (c.get("us") or {}).items():
            if n not in j or u is None:
                continue
            lo, hi = int(j[n]["min_us"]), int(j[n]["max_us"])
            if u - lo < folga or hi - u < folga:
                print(f"    {n} em {u}us, a menos de {folga}us do limite "
                      f"{lo}..{hi} - sondar aqui da medida falsa")
                return False
        return True

    def mede_matriz(self, verboso=True):
        """d(pixel do TCP)/d(mm comandado). Sondas de 20mm, acima da zona morta,
        cada uma com a corrida NO SEU PROPRIO eixo - se a corrida for diagonal a
        folga come a coluna e o condicionamento explode (medido: 23)."""
        if not self.longe_dos_batentes():
            return None
        x0, y0 = self.x, self.y
        cols = []
        for dx, dy in ((20.0, 0.0), (0.0, 20.0)):
            self.ir(x0 - (CORRIDA_MM if dx else 0), y0 - (CORRIDA_MM if dy else 0))
            self.ir(x0, y0)
            a = ler()
            self.ir(x0 + dx, y0 + dy)
            b = ler()
            if a is None or b is None:
                return None
            andou = float(np.linalg.norm(b["tcp_px"] - a["tcp_px"]))
            if andou < 8.0:
                # Sonda que nao anda nao e medida, e zero disfarcado de dado. Com
                # o braco encostado num batente as duas colunas saem nulas, a
                # matriz vira lixo e o laco empurra o braco AINDA MAIS contra o
                # batente. Aconteceu: sondas de 25mm rendendo 0.1px.
                print(f"    sonda ({dx:+.0f},{dy:+.0f}) andou so {andou:.1f}px - "
                      f"provavelmente batente. Afaste o braco dos limites.")
                return None
            cols.append((b["tcp_px"] - a["tcp_px"]) / 20.0)
            self.ir(x0 - (CORRIDA_MM if dx else 0), y0 - (CORRIDA_MM if dy else 0))
            self.ir(x0, y0)
        M = np.column_stack(cols)
        cond = float(np.linalg.cond(M))
        if verboso:
            print(f"    matriz mm->px: {np.linalg.norm(cols[0]):.2f} e "
                  f"{np.linalg.norm(cols[1]):.2f} px/mm, condicionamento {cond:.1f}")
        if cond > 8:
            print("    condicionamento alto demais - as duas direcoes ficaram "
                  "quase paralelas; nao da para inverter com confianca")
            return None
        self.M = M
        return M

    def mm_para(self, e_px, ganho=0.55, teto=35.0):
        d = np.linalg.solve(self.M, e_px) * ganho
        n = float(np.linalg.norm(d))
        return d / n * teto if n > teto else d


def recolher_e_subir(braco, z_alvo, passos=((150, 90), (135, 100), (125, 115), (120, 125))):
    """Recolhe o raio ANTES de subir. A ordem importa e nao e detalhe.

    Altura e distancia juntas disparam o intertravamento: com o braco esticado
    o ombro e o cotovelo ficam altos ao mesmo tempo, os dois servos travam e o
    trilho V+ cai. Medido: em raio 178 e z=100 o ombro estava em 1791us e
    QUALQUER passo que estendesse mais era recusado - nao dava para sondar, e
    matriz sem sonda vira lixo que empurra o braco ainda mais contra o limite.

    Recolhendo primeiro, o ombro volta para perto de 90 graus (1791 -> 1289us) e
    dali ele sobe. Regra do dono da bancada: 'ombro perto de 90 graus sobe mais
    alto'. Nesta pose o mesmo movimento que era recusado passou a ser livre.
    """
    import math
    for raio, z in passos:
        if z > z_alvo:
            break
        ang = math.atan2(braco.y, braco.x)
        braco.ir(raio * math.cos(ang), raio * math.sin(ang), z, ms=850, espera=2.0)
    return braco


def verde_perto(img, pos, raio=70):
    """Ha uma mancha verde perto deste ponto? Usado para conferir a pegada.

    Separacao peca-TCP nao basta como prova: ao subir, a peca sai da janela de
    busca e o rastreador reancora em outro verde, e a separacao explode mesmo
    com a peca firme na garra. O teste honesto e olhar se ela sumiu do lugar
    onde estava na mesa.
    """
    h = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(h, np.array([40, 60, 40]), np.array([100, 255, 255]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 600:
            continue
        if float(np.hypot(ce[k][0] - pos[0], ce[k][1] - pos[1])) < raio:
            return True
    return False


def acha_pote(img):
    """O pote e o buraco escuro mais REDONDO do quadro.

    Ordenar por area pegou o objeto errado duas vezes (a base do robo, um
    microfone). O discriminador que funciona e o quanto a mancha PREENCHE o
    circulo que a envolve: o pote deu 0.87, os impostores 0.5 a 0.74.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(g, 70, 255, cv2.THRESH_BINARY_INV)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(m, 8)
    melhor = None
    for k in range(1, n):
        a = st[k, cv2.CC_STAT_AREA]
        if not (12000 <= a <= 70000):
            continue
        w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        if max(w, h) / max(1, min(w, h)) > 1.3:
            continue
        cheio = a / (np.pi * (max(w, h) / 2.0) ** 2)
        if melhor is None or cheio > melhor[0]:
            melhor = (cheio, ce[k], max(w, h))
    return None if melhor is None else (np.array(melhor[1]), melhor[0], melhor[2])


def aponta(braco, alvo_px, rotulo, tol=15.0, voltas=12):
    """Leva o TCP ate um ponto FIXO da imagem. Alvo parado, laco estavel."""
    for k in range(voltas):
        s = ler()
        if s is None:
            print(f"    {rotulo}: perdi o TCP"); return None
        e = alvo_px - s["tcp_px"]
        n = float(np.linalg.norm(e))
        print(f"    {rotulo} {k+1:2}: {n:6.1f}px do alvo")
        if n < tol:
            return s
        prev = braco.M @ braco.mm_para(e)
        antes = s["tcp_px"]
        if not braco.desloca(braco.mm_para(e)).get("ok"):
            print(f"    {rotulo}: fora do alcance"); return None
        s2 = ler()
        if s2 is not None:
            andou = float(np.linalg.norm(s2["tcp_px"] - antes))
            raz = andou / max(1e-6, float(np.linalg.norm(prev)))
            if raz < 0.25:
                print(f"        (so {raz*100:.0f}% do previsto - zona morta)")
    return ler()


def ciclo(args):
    braco = Braco()
    print("1) abrindo a garra e procurando a peca")
    cmd(f"m {CANAL_GARRA} {GARRA_ABERTA_US} 700")
    time.sleep(1.4)
    s = ler(13)
    if s is None or s.get("peca_px") is None:
        print("   nao vejo a peca (ou o TCP). Confira o ROI e a iluminacao.")
        return 1
    print(f"   peca em {np.round(s['peca_px'],1)}   TCP em {np.round(s['tcp_px'],1)}")
    onde_estava = s["peca_px"].copy()   # para conferir a pegada depois

    img = quadro()
    if args.pote:
        pote = np.array([float(v) for v in args.pote.split(",")])
        print(f"   pote informado: {pote}")
    else:
        achou = acha_pote(img)
        if achou is None:
            print("   nao achei o pote; passe --pote x,y")
            return 1
        pote, cheio, diam = achou
        print(f"   pote em {np.round(pote,1)}  (preenchimento {cheio:.2f}, "
              f"diametro ~{diam}px)")

    z_trab = float(args.z) if args.z else Z_TRABALHO
    print(f"2) descendo para z={z_trab:.0f} e medindo a matriz ali")
    for z in [x for x in (95.0, 75.0, 62.0, z_trab) if x >= z_trab]:
        if not braco.ir(z=z).get("ok"):
            print(f"   z={z} recusado"); return 1
    if braco.mede_matriz() is None:
        return 1

    if args.ensaiar:
        s = ler()
        print(f"3) ENSAIO: lado {s['lado']:+.1f}px, "
              f"falta {s['frente']-s['frente_tcp']:+.1f}px ate a boca")
        print("   (nao vou pegar; use --executar)")
        return 0

    print(f"3) indo para o ponto de partida, alinhado e {ATRAS_PX:.0f}px atras")
    for k in range(12):
        s = ler()
        if s is None or s.get("peca_px") is None:
            print("   perdi a peca"); return 1
        # alvo recalculado a cada volta porque 'u' gira junto com a base, mas
        # e sempre um PONTO da imagem - laco contra alvo parado nao oscila
        alvo = (s["peca_px"] - s["u"] * (s["frente_tcp"] + ATRAS_PX)
                + (s["tcp_px"] - s["mid"]))
        e = alvo - s["tcp_px"]
        n = float(np.linalg.norm(e))
        print(f"   partida {k+1:2}: {n:6.1f}px do alvo   lado {s['lado']:+6.1f}px")
        if n < 12.0 and abs(s["lado"]) < 8.0:
            break
        if not braco.desloca(braco.mm_para(e)).get("ok"):
            print("   ponto de partida fora do alcance"); return 1
    s = ler()
    if s is None or abs(s["lado"]) > 10.0:
        lado = "?" if s is None else f"{s['lado']:+.1f}px"
        print(f"   nao alinhei (lado {lado}). Avancar torto empurra a peca - "
              f"prefiro parar aqui.")
        return 1
    print(f"   partida: lado {s['lado']:+.1f}px, falta {s['frente']-s['frente_tcp']:.1f}px")

    print("4) recuo unico (paga a folga) e avanco continuo")
    mmfr = np.linalg.solve(braco.M, s["u"])
    mmfr /= np.linalg.norm(braco.M @ mmfr)
    braco.ir(braco.x - mmfr[0] * CORRIDA_MM, braco.y - mmfr[1] * CORRIDA_MM)
    base = ler()["peca_px"].copy()
    chegou = False
    for k in range(26):
        s = ler()
        if s is None or s.get("peca_px") is None:
            print("   perdi a peca no avanco"); break
        mmfr = np.linalg.solve(braco.M, s["u"])
        mmfr /= np.linalg.norm(braco.M @ mmfr)
        braco.ir(braco.x + mmfr[0] * PASSO_AVANCO_MM,
                 braco.y + mmfr[1] * PASSO_AVANCO_MM, espera=1.5)
        s = ler()
        if s is None or s.get("peca_px") is None:
            break
        mexeu = float(np.linalg.norm(s["peca_px"] - base))
        falta = s["frente"] - s["frente_tcp"]
        print(f"   {k+1:2}: lado {s['lado']:+5.1f}  falta {falta:+6.1f}px  "
              f"peca mexeu {mexeu:4.1f}px")
        if mexeu > MEXEU_PX:
            print("      empurrei a peca - recuando um passo")
            braco.ir(braco.x - mmfr[0] * PASSO_AVANCO_MM,
                     braco.y - mmfr[1] * PASSO_AVANCO_MM)
            chegou = True
            break
        if falta <= 2:
            chegou = True
            break
    if not chegou:
        print("   nao cheguei na boca")
        return 1

    print("5) fechando em degraus ate o contato, depois o abraco")
    base = ler()["peca_px"].copy()
    u = GARRA_ABERTA_US
    contato = None
    while u < GARRA_TETO_US:
        u += 25
        cmd(f"m {CANAL_GARRA} {u} 400")
        time.sleep(0.9)
        s = ler(7)
        if s is None or s.get("peca_px") is None:
            continue
        if float(np.linalg.norm(s["peca_px"] - base)) > 2.0:
            contato = u
            break
    if contato is None:
        # Peca fina fecha DENTRO do vao sem tocar em nada - foi o que o carretel
        # pequeno fez: as pincas se fecharam em volta do talo e ele ficou intacto
        # em pe. Nesse caso o que segura nao e o aperto, e a tampa larga apoiada
        # em cima das pincas. Entao vale fechar tudo e deixar a subida julgar.
        print(f"   nenhum contato ate {u}us - talvez o objeto seja mais fino que "
              f"o vao. Fechando tudo e deixando a subida decidir.")
        contato = GARRA_TETO_US - APERTO_ALEM_US
    aperto = min(GARRA_TETO_US, contato + APERTO_ALEM_US)
    cmd(f"m {CANAL_GARRA} {aperto} 400")
    time.sleep(1.2)
    print(f"   contato em {contato}us, fechei ate {aperto}us")

    print(f"6) recolhendo e subindo ate z={Z_TRANSPORTE:.0f}")
    braco.ir(z=80.0, ms=900, espera=1.9)
    recolher_e_subir(braco, Z_TRANSPORTE)
    if verde_perto(quadro(), onde_estava):
        print(f"   a peca continua na mesa em {np.round(onde_estava,0)} - nao peguei")
        return 1
    print(f"   lugar na mesa vazio: a peca subiu junto")

    print("7) levando ao pote")
    if braco.mede_matriz() is None:
        return 1
    s = ler()
    desvio = (s["tcp_px"] - s["peca_px"]) if s.get("peca_px") is not None \
        else np.array([8.0, 3.0])
    if aponta(braco, pote + desvio, "pote", tol=18.0) is None:
        return 1

    print("8) soltando")
    for v in range(int(braco.z * 0) + 2250, GARRA_ABERTA_US - 1, -100):
        cmd(f"m {CANAL_GARRA} {max(v, GARRA_ABERTA_US)} 500")
        time.sleep(0.7)
    cmd(f"m {CANAL_GARRA} {GARRA_ABERTA_US} 500")
    time.sleep(1.2)
    print("   solto. ciclo completo.")
    return 0


def main():
    p = argparse.ArgumentParser(description="Ciclo completo de pega e entrega")
    p.add_argument("--executar", action="store_true")
    p.add_argument("--ensaiar", action="store_true", help="mede e planeja, nao pega")
    p.add_argument("--pote", help="x,y em pixel, se a deteccao errar")
    p.add_argument("--z", help="altura de trabalho (a peca pequena pede ~26, "
                               "a grande ~53)")
    a = p.parse_args()
    if not (a.executar or a.ensaiar):
        p.print_help()
        return 0
    return ciclo(a)


if __name__ == "__main__":
    sys.exit(main())
