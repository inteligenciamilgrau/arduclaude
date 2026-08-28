"""
Verifica se as duas C920 rodam ao mesmo tempo no mesmo USB.

O medo de "duas webcams nao cabem" vem do modo NAO COMPRIMIDO: a 720p30 em
YUY2 cada camera pede ~55 MB/s, e o USB 2.0 entrega ~35 MB/s no total - duas
nao cabem de jeito nenhum. Mas a C920 comprime MJPEG em hardware, e ai cada
uma consome uns 3-6 MB/s. O que decide e o FOURCC.

Este teste abre as duas forcando MJPEG e mede o FPS real de cada uma durante
alguns segundos. Se as duas sustentarem taxa util, da para servir as duas ao
vivo e parar de trocar (cada troca reseta foco e exposicao).

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/teste_duas_cameras.py 1 2
"""
import os
import sys
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2

LARGURA, ALTURA = 1280, 720
SEGUNDOS = 6.0
FPS_MINIMO = 8.0


def abre(indice, mjpeg=True):
    cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    if mjpeg:
        # precisa vir ANTES da resolucao: o driver escolhe o modo aqui
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def fourcc_lido(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


def mede(caps, segundos=SEGUNDOS):
    contagem = {i: 0 for i in caps}
    falhas = {i: 0 for i in caps}
    fim = time.time() + segundos
    while time.time() < fim:
        for i, cap in caps.items():
            ok, frame = cap.read()
            if ok and frame is not None:
                contagem[i] += 1
            else:
                falhas[i] += 1
    return contagem, falhas


def main():
    indices = [int(a) for a in sys.argv[1:]] or [1, 2]
    print(f"== abrindo cameras {indices} em MJPEG {LARGURA}x{ALTURA} ==")

    caps = {}
    for i in indices:
        cap = abre(i)
        if cap is None:
            print(f"  camera {i}: NAO abriu")
            continue
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  camera {i}: aberta  fourcc={fourcc_lido(cap)}  {w}x{h}  "
              f"primeiro frame={'ok' if ok else 'FALHOU'}")
        if ok:
            caps[i] = cap
        else:
            cap.release()

    if len(caps) < 2:
        print("\nnao consegui abrir duas ao mesmo tempo.")
        for c in caps.values():
            c.release()
        return 1

    print(f"\n== lendo das {len(caps)} simultaneamente por {SEGUNDOS:.0f}s ==")
    contagem, falhas = mede(caps)
    ok_geral = True
    for i in caps:
        fps = contagem[i] / SEGUNDOS
        estado = "OK" if fps >= FPS_MINIMO else "BAIXO"
        if fps < FPS_MINIMO:
            ok_geral = False
        print(f"  camera {i}: {contagem[i]:4} frames = {fps:5.1f} fps  "
              f"falhas={falhas[i]:3}  {estado}")

    for c in caps.values():
        c.release()

    print()
    if ok_geral:
        print("AS DUAS SUSTENTAM taxa util simultaneamente.")
        print("-> da para servir as duas ao vivo e parar de alternar.")
    else:
        print("uma delas ficou abaixo do minimo util.")
        print("-> manter uma ativa por vez, ou baixar a resolucao de uma delas.")
    return 0 if ok_geral else 2


if __name__ == "__main__":
    sys.exit(main())
