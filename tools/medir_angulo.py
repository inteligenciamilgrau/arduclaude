"""
Mede o angulo de abertura entre as duas garrinhas a partir de uma foto.

Metodo: as pincas sao duas pecas simetricas e escuras contra a mesa clara.
Otsu separa madeira de mesa; as duas maiores manchas de area PARECIDA sao as
pincas (a simetria e o que as distingue da sombra e do corpo do servo). O eixo
principal de cada mancha da a direcao do dedo, e a diferenca e a abertura.

Contorno + eixo principal e mais robusto que Hough aqui: a peca e um blob
solido, nao uma linha fina, e madeira clara sobre mesa branca gera pouca borda.

Valide sempre num pulso de angulo CONHECIDO antes de confiar no desconhecido.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/medir_angulo.py foto.jpg --roi 420 440 720 710 --marcado saida.jpg
"""
import argparse
import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

AREA_MINIMA = 2000
# as duas pincas sao simetricas: areas muito diferentes indicam que peguei
# a sombra ou o corpo do servo no lugar de um dedo
TOLERANCIA_SIMETRIA = 0.45


def eixo(contorno):
    """Direcao do eixo principal do contorno, em graus 0..180."""
    vx, vy, x0, y0 = cv2.fitLine(contorno, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return float(np.degrees(np.arctan2(vy, vx)) % 180.0), (float(x0), float(y0)), (float(vx), float(vy))


def separacao(a1, a2):
    """Menor angulo entre duas direcoes nao orientadas."""
    d = abs(a1 - a2)
    return min(d, 180.0 - d)


def segmenta(roi):
    """Isola as duas pincas pela SATURACAO, escolhendo o limiar pela simetria.

    Por que saturacao e nao brilho: a sombra na mesa e mais escura que a mesa,
    entao um limiar por brilho agrupa sombra + pincas numa mancha so. Ja a
    madeira e bege (tem cor) e a sombra e cinza puro (saturacao ~0), o que
    separa os dois de forma limpa.

    Por que varrer o limiar em vez de fixar: o valor certo muda com a luz. Como
    sabemos que as duas pincas tem area parecida, da pra usar a simetria como
    criterio e deixar o proprio script escolher - fica robusto a mudanca de
    iluminacao sem precisar recalibrar na mao.
    """
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    melhor = (0.0, None, [], None)
    for limiar in range(30, 126, 5):
        m = cv2.threshold(sat, limiar, 255, cv2.THRESH_BINARY)[1]
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, nucleo)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted((c for c in cnts if cv2.contourArea(c) >= AREA_MINIMA),
                      key=cv2.contourArea, reverse=True)
        if len(cnts) < 2:
            continue
        razao = cv2.contourArea(cnts[1]) / cv2.contourArea(cnts[0])
        if razao > melhor[0]:
            melhor = (razao, limiar, cnts, (cnts[0], cnts[1]))

    razao, limiar, cnts, par = melhor
    if par is not None and razao < 1.0 - TOLERANCIA_SIMETRIA:
        par = None
    return cnts, par, limiar, razao


def main():
    p = argparse.ArgumentParser(description="Mede o angulo entre as garrinhas")
    p.add_argument("foto")
    p.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"), required=True)
    p.add_argument("--marcado", help="salva o recorte com os eixos achados")
    p.add_argument("--escala", type=float, default=3.0)
    args = p.parse_args()

    img = cv2.imread(args.foto)
    if img is None:
        raise SystemExit(f"nao consegui ler {args.foto}")

    x1, y1, x2, y2 = args.roi
    roi = cv2.resize(img[y1:y2, x1:x2], None, fx=args.escala, fy=args.escala,
                     interpolation=cv2.INTER_CUBIC)

    contornos, par, limiar, razao = segmenta(roi)

    print(f"limiar de saturacao escolhido: {limiar}  (simetria {razao:.2f})")
    print(f"manchas acima de {AREA_MINIMA}px: {len(contornos)}")
    for i, c in enumerate(contornos[:5], 1):
        ang, _, _ = eixo(c)
        print(f"  mancha {i}: area={int(cv2.contourArea(c)):7}  eixo={ang:6.1f} graus")

    marcado = roi.copy()
    cv2.drawContours(marcado, contornos[:4], -1, (90, 90, 90), 2)

    if par is None:
        print("\nnao achei duas manchas simetricas.")
        print("as pincas podem estar encostadas (fechadas) e viraram uma mancha so.")
        codigo = 1
    else:
        a1, (px1, py1), (vx1, vy1) = eixo(par[0])
        a2, (px2, py2), (vx2, vy2) = eixo(par[1])
        abertura = separacao(a1, a2)
        for (px, py, vx, vy) in ((px1, py1, vx1, vy1), (px2, py2, vx2, vy2)):
            t = 400
            cv2.line(marcado, (int(px - vx * t), int(py - vy * t)),
                     (int(px + vx * t), int(py + vy * t)), (0, 0, 255), 3)
        cv2.drawContours(marcado, list(par), -1, (0, 255, 255), 3)
        print(f"\neixos das duas pincas : {a1:.1f} e {a2:.1f} graus")
        print(f"ABERTURA ENTRE ELAS   : {abertura:.1f} graus")
        codigo = 0

    if args.marcado:
        cv2.imwrite(args.marcado, marcado)
        print(f"marcado: {args.marcado}")
    return codigo


if __name__ == "__main__":
    sys.exit(main())
