"""
Aproxima a garra da peca minimizando o erro, em malha fechada.

Ideia central: o ponto que precisa coincidir com o alvo nao e a cabeca da
garra, e sim um PONTO VIRTUAL entre as pincas - onde o objeto vai ficar
quando elas fecharem. Em robotica esse ponto e o TCP (tool center point).

Por que nao mirar a cabeca: ela e a referencia observavel e estavel, mas fica
deslocada do ponto de pega. E o deslocamento GIRA junto com o braco - medido
aqui, variou de (+29,-30) a (+51,-28) px conforme a base rodava. Mirar a
cabeca no alvo alinha a coisa errada.

O TCP vem da propria sobreposicao de visao (/api/visao), nao e recalculado
aqui. Duplicar o calculo abriria espaco para o laco mirar num ponto e o video
mostrar outro - e ai um desacordo entre os dois viraria caca ao fantasma.
Uma fonte so de verdade.

Nessa sobreposicao o TCP e POLAR em torno do eixo da base: direcao medida a
partir da linha eixo->cabeca, mais um angulo fixo de montagem. Por isso ele
gira junto com o braco. Uma versao anterior usava offset (dx,dy) fixo em
pixels e so acertava numa pose.

Minimizacao: mede o erro, estima a sensibilidade local (quanto cada junta
move o TCP na imagem) a partir do mapa, resolve o passo e aplica com
movimento SUAVE. Repete. Erros de folga, distorcao e modelo entram como
residuo da iteracao seguinte, nao como erro final.

Ordem: primeiro a BASE, que centraliza lateralmente e e a junta de maior
alcance; so depois cotovelo e ombro. Corrigir tudo junto faria a base grande
mascarar os ajustes finos.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/aproximar.py --mapa mapa_cabeca.json
    "$PY" tools/aproximar.py --mapa mapa_cabeca.json --executar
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
LIMITE = {"base": (1440, 2100), "ombro": (1400, 2050), "cotovelo": (1000, 1800)}

ROI_CAM1 = (380, 250, 950, 650)
AZUL_MIN, AZUL_MAX = np.array([100, 90, 30]), np.array([135, 255, 255])
VERDE_MIN, VERDE_MAX = np.array([40, 60, 40]), np.array([100, 255, 255])

# Offset fixo cabeca->TCP, medido com a pinca fechada no maximo.
# Antes eu obtinha a direcao acionando a pinca a cada iteracao, o que custava
# ~1.2s por volta so para descobrir para onde a garra apontava. Com o offset
# fixo o laco nao precisa mexer na pinca: fica muito mais rapido, e o pequeno
# erro de nao girar o offset com a base e absorvido pela iteracao seguinte.
TCP_OFFSET = np.array([63.0, -26.0])
PASSO_MAX_US = 90          # limite por iteracao: erro de modelo vira passo errado
TOLERANCIA_PX = 12.0
DURACAO_MS = 700


def envia(cmd, timeout=25):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def quadro(cam=1, timeout=25):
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


def _centroide(img, lo, hi, area_min, roi=ROI_CAM1):
    x0, y0, x1, y1 = roi
    hsv = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, lo, hi)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = [x for x in c if cv2.contourArea(x) >= area_min]
    if not c:
        return None
    mm = cv2.moments(max(c, key=cv2.contourArea))
    if mm["m00"] == 0:
        return None
    return np.array([x0 + mm["m10"] / mm["m00"], y0 + mm["m01"] / mm["m00"]])


def cabeca(img):
    return _centroide(img, AZUL_MIN, AZUL_MAX, 150)


def peca(img):
    """Centro da peca na imagem - o ponto que o TCP precisa alcancar."""
    x0, y0, x1, y1 = ROI_CAM1
    hsv = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, VERDE_MIN, VERDE_MAX)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    melhor, melhor_s = None, -1
    for x in c:
        a = cv2.contourArea(x)
        if not (150 <= a <= 1500):
            continue
        bx, by, bw, bh = cv2.boundingRect(x)
        if max(bw, bh) / max(1, min(bw, bh)) > 1.9:
            continue
        per = cv2.arcLength(x, True)
        circ = 4.0 * np.pi * a / (per * per) if per > 0 else 0.0
        if circ > melhor_s:
            # CENTRO da peca, nao a base: o TCP fica na altura em que as
            # pincas abracam o objeto, nao onde ele toca a mesa.
            melhor_s, melhor = circ, (x0 + bx + bw / 2.0, y0 + by + bh / 2.0)
    return None if melhor is None else np.array(melhor)


def pincas():
    """Centroide do que se move ao acionar a pinca: da a DIRECAO da garra."""
    envia(f"s {CANAL['garra']} 2100")
    time.sleep(0.6)
    a = quadro()
    envia(f"s {CANAL['garra']} 2400")
    time.sleep(0.6)
    b = quadro()
    if a is None or b is None:
        return None, None
    x0, y0, x1, y1 = ROI_CAM1
    ga = cv2.GaussianBlur(cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gb = cv2.GaussianBlur(cv2.cvtColor(b[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    m = ((cv2.absdiff(ga, gb) > 18).astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = [x for x in c if cv2.contourArea(x) >= 150]
    if not c:
        return None, b
    mm = cv2.moments(max(c, key=cv2.contourArea))
    return np.array([x0 + mm["m10"] / mm["m00"], y0 + mm["m01"] / mm["m00"]]), b


def jacobiano(mapa, pose_atual, k=8):
    """d(pixel)/d(pulso) local, ajustado nos k vizinhos do mapa.

    Local porque a relacao nao e linear no espaco todo, mas e bem aproximada
    por um plano na vizinhanca. Vem do mapa MEDIDO, entao ja embute folga,
    paralelogramo e distorcao.
    """
    P, X = [], []
    for a in mapa["amostras"]:
        if not a.get("cam1"):
            continue
        P.append([a["pose"][j] for j in JUNTAS])
        X.append(a["cam1"][:2])
    P, X = np.array(P, float), np.array(X, float)
    d = np.linalg.norm(P - np.array(pose_atual, float), axis=1)
    idx = np.argsort(d)[:k]
    A = np.hstack([P[idx], np.ones((len(idx), 1))])
    coef, *_ = np.linalg.lstsq(A, X[idx], rcond=None)
    return coef[:3]        # (3 juntas x 2 pixels)


def visao():
    return json.load(urllib.request.urlopen(BASE + "/api/visao", timeout=20))


def le_pose():
    d = json.load(urllib.request.urlopen(BASE + "/api/log?desde=999999", timeout=20))
    s = d.get("servos", {})
    return [int(s.get(str(CANAL[j]), 0)) for j in JUNTAS]


def main():
    p = argparse.ArgumentParser(description="Aproxima a garra da peca minimizando o erro")
    p.add_argument("--mapa", required=True)
    p.add_argument("--iteracoes", type=int, default=6)
    p.add_argument("--executar", action="store_true")
    p.add_argument("--so-base", action="store_true",
                   help="corrige apenas a base (centraliza lateralmente)")
    p.add_argument("--sem-ombro", action="store_true",
                   help="corrige base e cotovelo, deixando o ombro parado - "
                        "usado ao alternar descida e realinhamento, para o "
                        "laco nao desfazer a altura ja conquistada")
    args = p.parse_args()

    mapa = json.load(open(args.mapa, encoding="utf-8"))

    for it in range(1, args.iteracoes + 1):
        v = visao()
        tcp_px, peca_px = v.get("tcp_px"), v.get("peca_px")
        if not tcp_px or not peca_px:
            print(f"  it {it}: deteccao incompleta "
                  f"(tcp={tcp_px is not None} peca={peca_px is not None})")
            return 1
        tcp = np.array(tcp_px, float)
        alvo = np.array(peca_px, float)
        erro = alvo - tcp
        n = float(np.linalg.norm(erro))
        mm = v.get("erro_mm")
        print(f"  it {it}: tcp=({tcp[0]:.0f},{tcp[1]:.0f}) "
              f"peca=({alvo[0]:.0f},{alvo[1]:.0f})  "
              f"erro={n:5.1f}px" + (f" ({mm:.1f}mm)" if mm is not None else ""))

        if n <= TOLERANCIA_PX:
            print(f"\nconvergiu: erro {n:.1f}px dentro da tolerancia")
            return 0

        pose = le_pose()
        J = jacobiano(mapa, pose)
        if args.so_base:
            idx_j = [0]
        elif args.sem_ombro:
            idx_j = [0, 2]          # base e cotovelo; ombro segura a altura
        else:
            idx_j = [0, 1, 2]
        J_uso = J[idx_j]
        # passo amortecido: erro de modelo vira passo errado, entao vai devagar
        passo, *_ = np.linalg.lstsq(J_uso.T, erro, rcond=None)
        passo = np.clip(passo, -PASSO_MAX_US, PASSO_MAX_US)

        nova = list(pose)
        for k, i in enumerate(idx_j):
            j = JUNTAS[i]
            nova[i] = int(np.clip(pose[i] + passo[k], *LIMITE[j]))
        print("        passo -> " + "  ".join(
            f"{j}:{pose[i]}->{nova[i]}" for i, j in enumerate(JUNTAS)))

        if not args.executar:
            print("\n(use --executar para aplicar)")
            return 0
        for i, j in enumerate(JUNTAS):
            if nova[i] != pose[i]:
                envia(f"m {CANAL[j]} {nova[i]} {DURACAO_MS}")
        time.sleep(DURACAO_MS / 1000.0 + 0.5)

    print("\nlimite de iteracoes atingido")
    return 2


if __name__ == "__main__":
    sys.exit(main())
