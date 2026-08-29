"""
Sobe a garra na VERTICAL, compensando com o cotovelo o avanco do ombro.

O problema: no paralelogramo do MeArm o ombro nao levanta a garra para cima -
levanta numa DIAGONAL para frente. Medido no mapa desta bancada, cada +100us
de ombro empurra a garra de 15px (embaixo) a 88px (em cima) para longe da
base, enquanto levanta so 13 a 28px. Ou seja: perto do topo o movimento e
mais para frente do que para cima.

Isso nao atrapalha um braco vazio, mas arruina a subida COM a peca: nos
primeiros milimetros ela mal saiu da mesa, presa pela haste fina, e o
componente para frente a arrasta e a desalinha - foi o que derrubou as
tentativas anteriores.

A correcao: a cada passo de ombro, recuar o cotovelo o tanto que cancela o
avanco. Quanto? Vem do MAPA MEDIDO, nao de comprimento de elo:

    dx = (dx/dombro)*d_ombro + (dx/dcot)*d_cot = 0
    d_cot = -(dx/dombro)/(dx/dcot) * d_ombro

A razao nao e constante - vai de -0.24 embaixo a -2.09 em cima. Por isso ela
e recalculada a cada passo, com a jacobiana local nos k vizinhos da pose
atual. Uma razao fixa acertaria uma altura e erraria as outras.

Malha fechada por cima do feedforward: a razao vem de um ajuste local e o
braco tem folga, entao depois de cada passo a cabeca e MEDIDA na camera
lateral e o residuo em x volta como correcao. O feedforward tira o grosso, a
medida tira o resto.

Referencia = a CABECA (corpo azul do servo da garra), nao a peca: a peca fica
escondida entre as pincas durante a subida, e a cabeca e rigidamente ligada a
garra - o paralelogramo mantem a orientacao, entao as duas transladam juntas.

Saturacao: em certa altura o cotovelo chega ao limite e nao ha mais como
cancelar o avanco. O script avisa em vez de fingir que compensou.

Medido nesta bancada, subindo de ombro 1140 a 1840 com a garra fechada:

    so ombro          deriva -121px para frente,  subiu 199px
    com compensacao   deriva  +13px,              subiu 235px

Nove vezes menos deriva - e sobe MAIS, porque recuar o cotovelo nesta
geometria tambem levanta a garra. A deriva so aparece acima de ombro 1290:
ate ai o movimento e praticamente vertical.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/subir.py --mapa mapa_cabeca.json --ate 1840
    "$PY" tools/subir.py --mapa mapa_cabeca.json --ate 1840 --executar
"""
import argparse
import json
import os
import sys
import time
import urllib.request

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

BASE = "http://127.0.0.1:5000"
SOI, EOI = b"\xff\xd8\xff", b"\xff\xd9"
# ATENCAO: canal 13 e o OMBRO e canal 14 e o COTOVELO. A configuracao
# original tinha os dois trocados. Verificado por foto: mover o 13 tomba
# a barra inteira (ombro); mover o 14 gira so o antebraco (cotovelo).
# Nada quebrou ate a cinematica porque tudo aqui e empirico, pose->pixel:
# o mapa nao liga para o NOME da junta, so para qual canal move o que.
CANAL = {"base": 15, "ombro": 13, "cotovelo": 14, "garra": 12}
JUNTAS = ("base", "ombro", "cotovelo")
# O piso do cotovelo e o que limita ate onde da para compensar: quando ele
# satura, a subida volta a ser a nao-compensada e a peca escorrega. Medido:
# com piso 1400 a saturacao chegava em ombro 1600 e a deriva pulava de -6px
# para +25px dali para cima. 1220 foi verificado na camera lateral com o
# ombro alto: sem colisao com a estrutura.
LIMITE = {"base": (1440, 2100), "ombro": (1220, 2250), "cotovelo": (1000, 2100)}

# y0 era 120 e a cabeca subia acima dele com o ombro alto, derrubando
# varreduras inteiras por falta de pontos. 40 cobre a altura util.
ROI_CAM2 = (150, 40, 750, 600)
AZUL_MIN, AZUL_MAX = np.array([100, 90, 30]), np.array([135, 255, 255])

# Passo pequeno de proposito: o instante critico e o primeiro, quando a peca
# acaba de sair da mesa. Uma tentativa perdida aqui usou 60us no primeiro
# passo (o dobro dos 30us que funcionaram) e a peca escapou.
PASSO_INICIAL = 30
PASSO_MAX = 110
CRESCIMENTO = 20          # o passo cresce a medida que a peca fica estavel
DURACAO_MS = 850
TOL_X = 3.0               # px de deriva lateral aceita antes de corrigir

# Quanto do feedforward aplicar. Acima de ombro 1740 o mapa acaba e a razao
# vira extrapolacao: ela chegou a -1.29 onde o comportamento medido era -0.9,
# e o resultado foi a garra PASSAR do ponto - a deriva saiu de -12px para
# +52px, sempre para o mesmo lado. Amortecer o calculo e deixar a medida
# fechar a conta troca um erro sistematico por um residuo que o laco corrige.
GANHO_FF = 0.7
CORRECAO_MAX = 80.0       # o teto de 40 estava cortando a correcao pela metade
                          # justamente nos passos em que a deriva era maior


def envia(cmd, timeout=25):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def le_pose():
    d = json.load(urllib.request.urlopen(BASE + "/api/log?desde=999999", timeout=20))
    s = d.get("servos", {})
    return {j: int(s.get(str(CANAL[j]), 0)) for j in JUNTAS}


def quadro(cam=2, timeout=25):
    dados = b""
    with urllib.request.urlopen(f"{BASE}/video/{cam}", timeout=timeout) as r:
        fim = time.time() + timeout
        while time.time() < fim:
            p = r.read(8192)
            if not p:
                break
            dados += p
            i = dados.find(SOI)
            if i >= 0:
                f = dados.find(EOI, i + 3)
                if f >= 0:
                    return cv2.imdecode(np.frombuffer(dados[i:f + 2], np.uint8),
                                        cv2.IMREAD_COLOR)
    return None


def cabeca(cam=2):
    """Centroide do corpo azul do servo da garra na vista lateral."""
    img = quadro(cam)
    if img is None:
        return None
    x0, y0, x1, y1 = ROI_CAM2
    hsv = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, AZUL_MIN, AZUL_MAX)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cont = [c for c in cont if cv2.contourArea(c) >= 150]
    if not cont:
        return None
    mm = cv2.moments(max(cont, key=cv2.contourArea))
    return np.array([x0 + mm["m10"] / mm["m00"], y0 + mm["m01"] / mm["m00"]])


def jacobiano(mapa, pose, k=8):
    """d(pixel cam2)/d(pulso), ajustado nos k vizinhos do mapa."""
    P, X = [], []
    for a in mapa["amostras"]:
        if not a.get("cam2"):
            continue
        P.append([a["pose"][j] for j in JUNTAS])
        X.append(a["cam2"][:2])
    P, X = np.array(P, float), np.array(X, float)
    d = np.linalg.norm(P - np.array([pose[j] for j in JUNTAS], float), axis=1)
    idx = np.argsort(d)[:k]
    A = np.hstack([P[idx], np.ones((len(idx), 1))])
    coef, *_ = np.linalg.lstsq(A, X[idx], rcond=None)
    return coef[:3]        # linhas: base, ombro, cotovelo | colunas: x, y


def limita(nome, v):
    lo, hi = LIMITE[nome]
    return int(max(lo, min(hi, round(v))))


def main():
    p = argparse.ArgumentParser(description="Sobe a garra na vertical")
    p.add_argument("--mapa", required=True)
    p.add_argument("--ate", type=int, required=True, help="ombro final em us")
    p.add_argument("--executar", action="store_true")
    p.add_argument("--sem-malha", action="store_true",
                   help="so feedforward, sem medir a cabeca entre os passos")
    args = p.parse_args()

    mapa = json.load(open(args.mapa, encoding="utf-8"))
    pose = le_pose()
    print("pose atual: " + "  ".join(f"{j}={pose[j]}" for j in JUNTAS))

    ref = None if args.sem_malha else cabeca()
    if ref is None and not args.sem_malha:
        print("cabeca nao encontrada na camera lateral; seguindo so com feedforward")
        args.sem_malha = True
    if ref is not None:
        print(f"cabeca de referencia na cam2: ({ref[0]:.1f}, {ref[1]:.1f})")
    print(f"alvo: ombro {pose['ombro']} -> {args.ate}\n")

    if not args.executar:
        print("(use --executar para subir)")
        return 0

    passo = PASSO_INICIAL
    saturou = False
    n = 0
    while pose["ombro"] < args.ate:
        n += 1
        d_ombro = min(passo, args.ate - pose["ombro"])
        J = jacobiano(mapa, pose)
        do_x, dc_x = J[1, 0], J[2, 0]
        razao = 0.0 if abs(dc_x) < 1e-6 else -do_x / dc_x
        d_cot = GANHO_FF * razao * d_ombro

        novo_o = limita("ombro", pose["ombro"] + d_ombro)
        alvo_c = pose["cotovelo"] + d_cot
        novo_c = limita("cotovelo", alvo_c)
        if abs(novo_c - alvo_c) > 1.0 and not saturou:
            saturou = True
            print("   ! cotovelo no limite: daqui pra cima nao da mais para")
            print("     cancelar o avanco. A peca ja esta alta e estavel.")

        envia(f"m {CANAL['ombro']} {novo_o} {DURACAO_MS}")
        envia(f"m {CANAL['cotovelo']} {novo_c} {DURACAO_MS}")
        time.sleep(DURACAO_MS / 1000.0 + 0.35)
        pose["ombro"], pose["cotovelo"] = novo_o, novo_c

        msg = (f"  {n:2}  ombro {novo_o:4}  cotovelo {novo_c:4}  "
               f"(razao {razao:+.2f}, d_cot {d_cot:+.0f})")

        if not args.sem_malha:
            pos = cabeca()
            if pos is None:
                msg += "   cabeca: -"
            else:
                dx = pos[0] - ref[0]
                dy = pos[1] - ref[1]
                msg += f"   deriva x {dx:+6.1f}px   subiu {-dy:6.1f}px"
                if abs(dx) > TOL_X and abs(dc_x) > 1e-6 and not saturou:
                    corr = max(-CORRECAO_MAX, min(CORRECAO_MAX, -dx / dc_x))
                    novo = limita("cotovelo", pose["cotovelo"] + corr)
                    if novo != pose["cotovelo"]:
                        envia(f"m {CANAL['cotovelo']} {novo} 500")
                        time.sleep(0.75)
                        pose["cotovelo"] = novo
                        msg += f" -> cot {novo}"
        print(msg)
        passo = min(PASSO_MAX, passo + CRESCIMENTO)

    if not args.sem_malha:
        pos = cabeca()
        if pos is not None:
            print(f"\nfinal: deriva x {pos[0]-ref[0]:+.1f}px, "
                  f"subiu {ref[1]-pos[1]:.1f}px")
    print("pose final: " + "  ".join(f"{j}={pose[j]}" for j in JUNTAS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
