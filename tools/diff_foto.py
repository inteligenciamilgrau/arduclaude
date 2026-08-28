"""
Compara duas fotos e diz se (e onde) alguma coisa se mexeu.

Serve pra confirmar movimento de servo sem depender de olhar duas imagens
quase iguais: mede pixels alterados e marca a regiao que mudou.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/diff_foto.py antes.jpg depois.jpg --marcado saida.jpg
"""
import argparse
import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

# ruido de sensor da webcam costuma ficar abaixo disso
LIMIAR = 32
MIN_PIXELS = 400


def main():
    p = argparse.ArgumentParser(description="Detecta movimento entre duas fotos")
    p.add_argument("antes")
    p.add_argument("depois")
    p.add_argument("--marcado", help="salva a foto 'depois' com a mudanca destacada")
    p.add_argument("--limiar", type=int, default=LIMIAR)
    args = p.parse_args()

    a = cv2.imread(args.antes)
    b = cv2.imread(args.depois)
    if a is None or b is None:
        raise SystemExit("nao consegui ler as duas imagens")
    if a.shape != b.shape:
        raise SystemExit(f"tamanhos diferentes: {a.shape} vs {b.shape}")

    # desfoque leve antes de comparar: mata ruido de compressao JPEG
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    d = cv2.absdiff(ga, gb)

    mascara = (d > args.limiar).astype(np.uint8) * 255
    # abertura: descarta pixels isolados, mantem blocos de verdade
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    alterados = int((mascara > 0).sum())
    total = mascara.size
    print(f"pixels alterados : {alterados}  ({100.0 * alterados / total:.3f}% do quadro)")
    print(f"diferenca maxima : {int(d.max())} (limiar {args.limiar})")

    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)[:5]

    marcado = b.copy()
    regioes = 0
    for c in contornos:
        if cv2.contourArea(c) < 150:
            continue
        x, y, w, h = cv2.boundingRect(c)
        regioes += 1
        print(f"  regiao {regioes}: x={x} y={y} {w}x{h}px  area={int(cv2.contourArea(c))}")
        cv2.rectangle(marcado, (x, y), (x + w, y + h), (0, 0, 255), 2)

    if args.marcado:
        cv2.imwrite(args.marcado, marcado)
        print(f"marcado: {args.marcado}")

    moveu = alterados >= MIN_PIXELS
    print("\n=> MOVIMENTO DETECTADO" if moveu else "\n=> NADA SE MEXEU")
    return 0 if moveu else 1


if __name__ == "__main__":
    sys.exit(main())
