"""
Varre uma junta em passos pequenos e acha o batente pela camera.

A ideia: fotografa a cada passo e mede quanto a imagem mudou. Enquanto a
junta anda, o deslocamento por passo se mantem. Quando ela encosta no
batente, o deslocamento despenca - e ai o servo esta travando, nao andando.
Nesse momento a varredura para e recua para o ultimo passo que andou.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/varrer.py --canal 12 --de 1950 --ate 2400 --passo 50
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

AQUI = os.path.dirname(os.path.abspath(__file__))
BASE = "http://127.0.0.1:5000"
# um passo que mexe menos que esta fracao do passo de referencia = batente
FRACAO_BATENTE = 0.35


def envia(cmd):
    req = urllib.request.Request(
        BASE + "/api/enviar",
        data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def foto(caminho):
    subprocess.run([sys.executable, os.path.join(AQUI, "foto.py"),
                    "--http", "--saida", caminho],
                   check=True, capture_output=True)


def movimento(a, b):
    """Devolve quantos pixels mudaram entre duas fotos."""
    r = subprocess.run([sys.executable, os.path.join(AQUI, "diff_foto.py"), a, b],
                       capture_output=True, text=True)
    for linha in r.stdout.splitlines():
        if "pixels alterados" in linha:
            return int(linha.split(":")[1].split("(")[0].strip())
    return 0


def main():
    p = argparse.ArgumentParser(description="Acha o batente de uma junta pela camera")
    p.add_argument("--canal", type=int, required=True)
    p.add_argument("--de", type=int, required=True)
    p.add_argument("--ate", type=int, required=True)
    p.add_argument("--passo", type=int, default=50)
    p.add_argument("--espera", type=float, default=0.6, help="s de acomodacao por passo")
    args = p.parse_args()

    passo = args.passo if args.ate > args.de else -args.passo
    tmp = tempfile.mkdtemp(prefix="varre_")

    print(f"-- canal {args.canal}: {args.de} -> {args.ate} de {passo}us em {passo}us")
    envia(f"s {args.canal} {args.de}")
    time.sleep(1.0)
    anterior = os.path.join(tmp, f"p_{args.de}.jpg")
    foto(anterior)

    referencia = None
    historico = []
    seguro = args.de

    us = args.de
    while (us + passo <= args.ate) if passo > 0 else (us + passo >= args.ate):
        us += passo
        envia(f"s {args.canal} {us}")
        time.sleep(args.espera)
        atual = os.path.join(tmp, f"p_{us}.jpg")
        foto(atual)

        mov = movimento(anterior, atual)
        historico.append((us, mov))
        if referencia is None:
            referencia = max(mov, 1)
        frac = mov / referencia
        marca = "BATENTE" if frac < FRACAO_BATENTE else "andou"
        print(f"   {us:5}us  mov={mov:6}px  {frac*100:5.1f}% do 1o passo  {marca}")

        if frac < FRACAO_BATENTE:
            print(f"\n-- encostou. recuando para {seguro}us")
            envia(f"s {args.canal} {seguro}")
            break
        seguro = us
        anterior = atual
    else:
        print(f"\n-- chegou em {us}us sem encostar")

    print(f"\nultimo valor que andou de verdade: {seguro}us")
    print("sugestao de limite (com 20us de margem):",
          seguro - 20 if passo > 0 else seguro + 20)
    return 0


if __name__ == "__main__":
    sys.exit(main())
