"""
Inverte o mapa: dado um alvo na imagem, acha a pose que leva a garra ate ele.

O mapa foi medido, nao calculado - entao folga, paralelogramo, relacao da
ligacao e distorcao da lente ja estao embutidos em cada amostra. Inverter e
so procurar: qual pose colocou a garra mais perto do ponto desejado.

Nao ha extrapolacao. Se o alvo cai fora da nuvem de amostras, o script diz
isso em vez de inventar uma pose - um mapa so responde por onde foi medido.

O refino local usa os vizinhos: com as k poses mais proximas, ajusta um plano
local pose->pixel e resolve o residuo. Isso interpola DENTRO da regiao medida,
que e onde o dado sustenta a conta.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/ir_para.py --mapa mapa.json --alvo 721 472
    "$PY" tools/ir_para.py --mapa mapa.json --alvo 721 472 --executar
"""
import argparse
import json
import sys
import time
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:5000"
# ATENCAO: canal 13 e o OMBRO e canal 14 e o COTOVELO. A configuracao
# original tinha os dois trocados. Verificado por foto: mover o 13 tomba
# a barra inteira (ombro); mover o 14 gira so o antebraco (cotovelo).
# Nada quebrou ate a cinematica porque tudo aqui e empirico, pose->pixel:
# o mapa nao liga para o NOME da junta, so para qual canal move o que.
CANAL = {"base": 15, "ombro": 13, "cotovelo": 14, "garra": 12}
RECUO = 120
JUNTAS = ("base", "ombro", "cotovelo")


def envia(cmd, timeout=25):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def carrega(caminho, cam):
    d = json.load(open(caminho, encoding="utf-8"))
    poses, pix = [], []
    for a in d["amostras"]:
        p = a.get(f"cam{cam}")
        if not p:
            continue
        poses.append([a["pose"][j] for j in JUNTAS])
        pix.append(p[:2])
    return np.array(poses, float), np.array(pix, float), d


def dentro_da_nuvem(pix, alvo, margem=1.05):
    """Alvo dentro do envelope medido? Fora dele o mapa nao tem o que dizer."""
    c = pix.mean(axis=0)
    d_alvo = np.hypot(*(alvo - c))
    d_max = np.hypot(*(pix - c).T).max()
    return d_alvo <= d_max * margem, d_alvo, d_max


def refina(poses, pix, alvo, k=6):
    """Ajusta pixel ~ A*pose + b nos k vizinhos e resolve para o alvo.

    Local de proposito: a relacao pose->pixel nao e linear no espaco todo, mas
    e bem aproximada por um plano na vizinhanca de cada ponto.
    """
    d = np.hypot(*(pix - alvo).T)
    idx = np.argsort(d)[:k]
    P, X = poses[idx], pix[idx]
    A = np.hstack([P, np.ones((len(P), 1))])
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)     # (4x2)
    M, b = coef[:3], coef[3]
    # resolve M^T * dpose = alvo - previsto, em torno da melhor amostra
    base_pose = P[0]
    previsto = base_pose @ M + b
    delta, *_ = np.linalg.lstsq(M.T, alvo - previsto, rcond=None)
    return base_pose + delta, idx, previsto


def main():
    p = argparse.ArgumentParser(description="Acha a pose que leva a garra ao alvo")
    p.add_argument("--mapa", required=True)
    p.add_argument("--alvo", nargs=2, type=float, required=True, metavar=("X", "Y"))
    p.add_argument("--cam", type=int, default=1)
    p.add_argument("--executar", action="store_true")
    args = p.parse_args()

    poses, pix, d = carrega(args.mapa, args.cam)
    alvo = np.array(args.alvo, float)
    print(f"mapa: {len(poses)} amostras uteis na camera {args.cam}")

    ok, d_alvo, d_max = dentro_da_nuvem(pix, alvo)
    print(f"alvo a {d_alvo:.0f}px do centro da nuvem (raio medido {d_max:.0f}px)")
    if not ok:
        print("\nALVO FORA DA REGIAO MEDIDA.")
        print("  O mapa so responde por onde foi medido; extrapolar aqui seria")
        print("  inventar. Mapeie incluindo essa regiao antes de mirar nela.")
        return 1

    dist = np.hypot(*(pix - alvo).T)
    i = int(np.argmin(dist))
    print(f"\namostra mais proxima: {dist[i]:.0f}px")
    print("  pose  " + "  ".join(f"{j}={int(poses[i][n])}" for n, j in enumerate(JUNTAS)))
    print(f"  garra em ({pix[i][0]:.0f}, {pix[i][1]:.0f})")

    sug, idx, previsto = refina(poses, pix, alvo)
    sug_int = [int(round(v)) for v in sug]
    print(f"\nrefinado com {len(idx)} vizinhos:")
    print("  pose  " + "  ".join(f"{j}={sug_int[n]}" for n, j in enumerate(JUNTAS)))

    lim = {"base": (1500, 2100), "ombro": (1400, 1900), "cotovelo": (1240, 1800)}
    fora = [j for n, j in enumerate(JUNTAS)
            if not (lim[j][0] <= sug_int[n] <= lim[j][1])]
    if fora:
        print(f"  ATENCAO: fora da faixa segura -> {', '.join(fora)}")
        print("  nao vou executar; ajuste o alvo ou amplie o mapa.")
        return 2

    if not args.executar:
        print("\n(use --executar para mover ate essa pose)")
        return 0

    print("\nexecutando, sempre chegando por baixo (folga consistente)...")
    for n, j in enumerate(JUNTAS):
        envia(f"s {CANAL[j]} {max(500, sug_int[n] - RECUO)}")
    time.sleep(0.8)
    for n, j in enumerate(JUNTAS):
        envia(f"s {CANAL[j]} {sug_int[n]}")
    time.sleep(1.2)
    print("pose aplicada.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
