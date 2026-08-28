"""
Localiza a garra e a peca verde na vista DE CIMA.

A garra e localizada pelo proprio movimento: abre e fecha, e a regiao que
muda e' ela. Isso e' mais robusto que cor nessa vista - o branco da mesa em
sombra puxa para o azul e o filtro de cor devolve dezenas de manchas falsas.
Movimento nao tem esse problema: so a garra se move quando eu mando.

A peca verde e' achada por matiz, mas com dois filtros que a distinguem dos
outros verdes da bancada (sapo de pelucia, tigela, elastico do robo):
tamanho compativel com os 14mm do topo e forma aproximadamente circular.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/localiza.py            # imprime as duas posicoes e a distancia
    "$PY" tools/localiza.py --marcado saida.jpg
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

CANAL_GARRA = 12
GARRA_A, GARRA_B = 2100, 2400      # aberta / fechada, faixa calibrada

VERDE_MIN = np.array([35, 70, 40])
VERDE_MAX = np.array([90, 255, 255])
# O topo da peca tem 14mm e mede ~29x24px nesta vista, area ~440. A faixa e'
# estreita de proposito: o sapo de pelucia na borda esquerda tem partes verdes
# de ~990px que passavam numa faixa larga e venciam por serem MAIORES.
PECA_AREA = (250, 750)
PECA_RAZAO_MAX = 1.8               # largura/altura: a peca e' quase redonda de cima
# Area util da bancada. O sapo (x<150) e a tigela (y<180) ficam de fora - eles
# nao vao a lugar nenhum, entao recortar e' mais honesto que afrouxar filtro.
ROI_PADRAO = (420, 150, 1150, 680)


def envia(cmd, timeout=25):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def quadro(descartar=2, timeout=25):
    """Puxa um JPEG do stream. Descarta os primeiros para nao pegar buffer velho."""
    img = None
    for _ in range(descartar + 1):
        dados = b""
        with urllib.request.urlopen(BASE + "/video", timeout=timeout) as r:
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
                        buf = np.frombuffer(dados[i:f + 2], dtype=np.uint8)
                        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                        break
    if img is None:
        raise SystemExit("nao consegui puxar quadro")
    return img


def acha_garra(acomoda=0.8):
    """Move a garra e devolve o centroide da regiao que mudou."""
    envia(f"s {CANAL_GARRA} {GARRA_A}")
    time.sleep(acomoda)
    a = quadro()
    envia(f"s {CANAL_GARRA} {GARRA_B}")
    time.sleep(acomoda)
    b = quadro()

    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    m = ((cv2.absdiff(ga, gb) > 25).astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = sorted((x for x in c if cv2.contourArea(x) >= 100),
               key=cv2.contourArea, reverse=True)
    if not c:
        return None, b
    mm = cv2.moments(c[0])
    if mm["m00"] == 0:
        return None, b
    return (mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]), b


def acha_peca(img, roi=ROI_PADRAO, verboso=False):
    """Verde de tamanho e forma compativeis com a peca; ignora os outros verdes."""
    x1, y1, x2, y2 = roi
    recorte = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(recorte, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, VERDE_MIN, VERDE_MAX)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidatos, rejeitados = [], []
    for x in c:
        a = cv2.contourArea(x)
        bx, by, bw, bh = cv2.boundingRect(x)
        razao = max(bw, bh) / max(1, min(bw, bh))
        alvo = (x1 + bx + bw / 2.0, y1 + by + bh / 2.0)
        if not (PECA_AREA[0] <= a <= PECA_AREA[1]):
            rejeitados.append((alvo, int(a), round(razao, 2), "area"))
            continue
        if razao > PECA_RAZAO_MAX:
            rejeitados.append((alvo, int(a), round(razao, 2), "forma"))
            continue
        candidatos.append((a, alvo[0], alvo[1], bw, bh))

    if verboso:
        for r in rejeitados[:6]:
            print(f"    rejeitado em ({r[0][0]:.0f},{r[0][1]:.0f}) area={r[1]} "
                  f"razao={r[2]} -> {r[3]}")
    if not candidatos:
        return None
    # entre os que passam, o mais proximo da area esperada da peca
    esperada = 440.0
    candidatos.sort(key=lambda t: abs(t[0] - esperada))
    _, cx, cy, bw, bh = candidatos[0]
    return (cx, cy, bw, bh)


def main():
    p = argparse.ArgumentParser(description="Localiza garra e peca (vista de cima)")
    p.add_argument("--marcado")
    p.add_argument("--mm-por-px", type=float, default=0.48)
    p.add_argument("--roi", nargs=4, type=int, default=list(ROI_PADRAO))
    p.add_argument("-v", "--verboso", action="store_true",
                   help="mostra os verdes descartados e o motivo")
    args = p.parse_args()

    garra, img = acha_garra()
    peca = acha_peca(img, tuple(args.roi), args.verboso)

    if garra is None:
        print("garra: NAO localizada (ela chegou a se mover?)")
    else:
        print(f"garra : ({garra[0]:6.1f}, {garra[1]:6.1f})")
    if peca is None:
        print("peca  : NAO localizada")
    else:
        print(f"peca  : ({peca[0]:6.1f}, {peca[1]:6.1f})   {int(peca[2])}x{int(peca[3])}px")

    if garra and peca:
        dx, dy = peca[0] - garra[0], peca[1] - garra[1]
        dist = float(np.hypot(dx, dy))
        print(f"falta : dx={dx:+7.1f}px  dy={dy:+7.1f}px  dist={dist:6.1f}px"
              f"  ({dist * args.mm_por_px:5.1f}mm)")

    if args.marcado and img is not None:
        vis = img.copy()
        if garra:
            cv2.circle(vis, (int(garra[0]), int(garra[1])), 10, (255, 0, 0), -1)
        if peca:
            cv2.circle(vis, (int(peca[0]), int(peca[1])), 16, (0, 0, 255), 3)
        if garra and peca:
            cv2.line(vis, (int(garra[0]), int(garra[1])),
                     (int(peca[0]), int(peca[1])), (0, 140, 255), 2)
        cv2.imwrite(args.marcado, vis)
        print(f"marcado: {args.marcado}")
    return 0 if (garra and peca) else 1


if __name__ == "__main__":
    sys.exit(main())
