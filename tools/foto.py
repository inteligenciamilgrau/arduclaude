"""
Tira um snapshot das cameras da bancada.

Dois modos, porque a camera ativa fica presa no servidor da bancada:

    --http           pega um frame do stream que a bancada ja esta servindo
    --cam N          abre a camera N direto (so funciona se ela estiver livre)

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/foto.py --http --saida foto_ativa.jpg
    "$PY" tools/foto.py --cam 2 --saida foto_cam2.jpg
"""
import argparse
import os
import sys
import time
import urllib.request

SOI = b"\xff\xd8\xff"   # inicio de JPEG
EOI = b"\xff\xd9"       # fim de JPEG


def do_http(base, cam=None, timeout=10):
    """Extrai um JPEG completo do multipart MJPEG da bancada.

    Passe `cam` para escolher a camera. Sem isso, /video devolve a PRIMEIRA
    ativa - e com duas cameras abertas isso ja causou medir uma enquanto se
    ajustava a outra.
    """
    caminho = "/video" if cam is None else f"/video/{int(cam)}"
    dados = b""
    with urllib.request.urlopen(base + caminho, timeout=timeout) as r:
        fim = time.time() + timeout
        while time.time() < fim:
            pedaco = r.read(8192)
            if not pedaco:
                break
            dados += pedaco
            ini = dados.find(SOI)
            if ini >= 0:
                f = dados.find(EOI, ini + 3)
                if f >= 0:
                    return dados[ini:f + 2]
    raise SystemExit("nao consegui extrair um JPEG do stream")


def do_camera(indice, largura=1280, altura=720, descarta=10):
    """Abre a camera direto. Descarta os primeiros frames pro auto-exposicao assentar."""
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    import cv2

    cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"camera {indice} nao abriu (em uso pela bancada?)")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)

    quadro = None
    for _ in range(descarta):
        ok, f = cap.read()
        if ok:
            quadro = f
        time.sleep(0.05)
    cap.release()

    if quadro is None:
        raise SystemExit(f"camera {indice} nao entregou frame")
    ok, jpg = cv2.imencode(".jpg", quadro, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise SystemExit("falha ao codificar JPEG")
    return jpg.tobytes()


def main():
    p = argparse.ArgumentParser(description="Snapshot das cameras da bancada")
    p.add_argument("--http", action="store_true", help="pega do stream da bancada")
    p.add_argument("--base", default="http://127.0.0.1:5000")
    p.add_argument("--cam", type=int,
                   help="indice da camera; com --http escolhe qual stream, "
                        "sem --http abre a camera direto")
    p.add_argument("--saida", required=True)
    args = p.parse_args()

    if args.http:
        jpg = do_http(args.base, args.cam)
    elif args.cam is not None:
        jpg = do_camera(args.cam)
    else:
        p.error("escolha --http [--cam N] ou --cam N")

    with open(args.saida, "wb") as f:
        f.write(jpg)
    print(f"{args.saida}  ({len(jpg) // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
