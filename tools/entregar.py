"""
Leva a peca ate o pote separando ALINHAMENTO de DISTANCIA.

A ideia e do dono da bancada e e a decomposicao certa para este braco: o TCP
ja e polar em torno do eixo da base, entao o erro se parte em duas metades
que caem uma em cada junta.

    angulo (alinhamento)  -> BASE, sozinha
    raio   (distancia)    -> COTOVELO

Minimizar as duas juntas num erro 2D acoplado faz a base grande mascarar o
ajuste fino e o laco cair em quinas de limite - foi o que aconteceu antes.
Separado, o alinhamento fechou de 30.4 para 0.06 graus em tres passos.

As metades nao sao perfeitamente independentes: o arco do cotovelo tem centro
em (419, 469), nao no eixo da base (381, 556). Por isso estender mexe um
pouco no angulo tambem, e o laco ALTERNA as duas em vez de resolver cada uma
uma vez so.

TRAVA DE LEITURA CONGELADA. Esta e a licao cara desta bancada. Quando o braco
sobe muito, a cabeca sai do recorte de busca e o /api/visao para de publicar o
TCP - e quem le em laco recebe o ultimo valor bom, nao um erro. Um laco assim
mandou base e cotovelo ate os maximos corrigindo um erro que nunca mudava,
porque estava discutindo com um numero morto. Aqui, todo passo comandado tem
de produzir mudanca mensuravel na leitura; se nao produzir, o laco PARA e diz
o motivo. Precisao sem resposta nao e convergencia, e teimosia.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/entregar.py                  # so mede e mostra
    "$PY" tools/entregar.py --executar
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.request

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

BASE = "http://127.0.0.1:5000"
# ATENCAO: canal 13 e o OMBRO e canal 14 e o COTOVELO. A configuracao
# original tinha os dois trocados. Verificado por foto: mover o 13 tomba
# a barra inteira (ombro); mover o 14 gira so o antebraco (cotovelo).
# Nada quebrou ate a cinematica porque tudo aqui e empirico, pose->pixel:
# o mapa nao liga para o NOME da junta, so para qual canal move o que.
CANAL = {"base": 15, "ombro": 13, "cotovelo": 14, "garra": 12}
LIMITE = {"base": (1440, 2100), "ombro": (1220, 2250), "cotovelo": (1000, 2100)}

# Da calibracao da base: mais us = angulo mais negativo no quadro.
GRAUS_POR_US = -0.0950   # recalibrado: 10.53 us/grau

TOL_ANGULO = 0.6      # graus
TOL_RAIO = 9.0        # px
PASSO_BASE_MAX = 140
PASSO_COT_MAX = 90

# Trava de leitura congelada: um passo comandado tem de mover a leitura pelo
# menos isso, senao a medida nao esta acompanhando o braco.
MOVIMENTO_MINIMO_PX = 2.0

SOI, EOI = b"\xff\xd8\xff", b"\xff\xd9"


def envia(cmd, timeout=25):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def pose():
    s = json.load(urllib.request.urlopen(BASE + "/api/log?desde=999999", timeout=20))["servos"]
    return {n: int(s[str(c)]) for n, c in CANAL.items() if str(c) in s}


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


def acha_pote(img):
    """O pote e o objeto ESCURO e REDONDO do quadro."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = cv2.inRange(g, 0, 70)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    melhor = None
    for c in cont:
        a = cv2.contourArea(c)
        if a < 3000:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        circ = a / (math.pi * r * r)
        if melhor is None or circ > melhor[0]:
            melhor = (circ, np.array([cx, cy]), r)
    return melhor


def visao():
    return json.load(urllib.request.urlopen(BASE + "/api/visao", timeout=20))


def polar(p, eixo):
    v = np.asarray(p, float) - eixo
    return math.hypot(*v), math.degrees(math.atan2(v[1], v[0]))


def leitura(pote):
    """(raio, angulo) do TCP e do pote, ou None se o TCP nao esta visivel."""
    d = visao()
    if "tcp_px" not in d:
        return None
    eixo = np.array(d["eixo_base"], float)
    return polar(d["tcp_px"], eixo), polar(pote, eixo)


def limita(nome, v):
    lo, hi = LIMITE[nome]
    return int(max(lo, min(hi, round(v))))


def main():
    p = argparse.ArgumentParser(description="Leva a peca ate o pote")
    p.add_argument("--executar", action="store_true")
    p.add_argument("--iteracoes", type=int, default=10)
    p.add_argument("--soltar", action="store_true",
                   help="abre a garra ao chegar")
    args = p.parse_args()

    img = quadro(1)
    achado = acha_pote(img)
    if achado is None:
        print("nao achei o pote no quadro.")
        return 1
    circ, pote, raio_pote = achado
    print(f"pote em ({pote[0]:.0f}, {pote[1]:.0f}), borda {raio_pote:.0f}px "
          f"(circularidade {circ:.2f})")

    st = leitura(pote)
    if st is None:
        print("TCP nao visivel: a cabeca esta fora do recorte de busca.")
        print("  baixe o ombro ate ela reaparecer antes de entregar.")
        return 2
    (rt, at), (rp, ap) = st
    print(f"TCP  raio {rt:6.1f}  angulo {at:+7.2f}")
    print(f"POTE raio {rp:6.1f}  angulo {ap:+7.2f}")
    print(f"\nfalta: alinhamento {ap-at:+.2f} graus   distancia {rp-rt:+.1f}px")

    if not args.executar:
        print("\n(use --executar para ir)")
        return 0

    # px de raio por us de cotovelo: medido agora, com uma sonda curta, em vez
    # de constante fixa - o ganho muda com a pose.
    k_cot = None

    for i in range(args.iteracoes):
        st = leitura(pote)
        if st is None:
            print("  TCP sumiu (cabeca fora do recorte). Parando: daqui pra")
            print("  frente eu estaria corrigindo contra um valor congelado.")
            return 3
        (rt, at), (rp, ap) = st
        d_ang, d_raio = ap - at, rp - rt
        pz = pose()
        print(f"  {i+1:2}  angulo {d_ang:+6.2f}g  raio {d_raio:+6.1f}px   "
              f"base={pz['base']} ombro={pz['ombro']} cot={pz['cotovelo']}")

        if abs(d_ang) < TOL_ANGULO and abs(d_raio) < TOL_RAIO:
            print("  CHEGOU")
            break

        # --- metade 1: alinhamento, com a base ---
        if abs(d_ang) > TOL_ANGULO:
            antes = at
            b = limita("base", pz["base"] +
                       max(-PASSO_BASE_MAX, min(PASSO_BASE_MAX, d_ang / GRAUS_POR_US)))
            if b != pz["base"]:
                envia(f"m {CANAL['base']} {b} 800")
                time.sleep(1.5)
                st = leitura(pote)
                if st is None:
                    print("  TCP sumiu apos girar a base. Parando.")
                    return 3
                if abs(st[0][1] - antes) < 0.15:
                    print(f"  a base foi de {pz['base']} a {b} e o angulo nao mudou.")
                    print("  leitura congelada ou junta no batente. Parando.")
                    return 4

        # --- metade 2: distancia, com o cotovelo ---
        st = leitura(pote)
        if st is None:
            print("  TCP sumiu. Parando.")
            return 3
        (rt, at), (rp, ap) = st
        d_raio = rp - rt
        if abs(d_raio) < TOL_RAIO:
            continue
        pz = pose()
        if k_cot is None:
            sonda = 50 if d_raio > 0 else -50
            c = limita("cotovelo", pz["cotovelo"] + sonda)
            envia(f"m {CANAL['cotovelo']} {c} 800")
            time.sleep(1.7)
            st2 = leitura(pote)
            if st2 is None:
                print("  TCP sumiu na sonda do cotovelo. Parando.")
                return 3
            dr = st2[0][0] - rt
            if abs(dr) < MOVIMENTO_MINIMO_PX:
                print(f"  o cotovelo foi de {pz['cotovelo']} a {c} e o raio mudou")
                print(f"  so {dr:+.1f}px. Leitura congelada ou junta no batente. Parando.")
                return 4
            k_cot = dr / (c - pz["cotovelo"])
            print(f"      ganho medido: {k_cot:+.3f} px de raio por us de cotovelo")
            continue
        antes_r = rt
        c = limita("cotovelo", pz["cotovelo"] +
                   max(-PASSO_COT_MAX, min(PASSO_COT_MAX, d_raio / k_cot)))
        if c != pz["cotovelo"]:
            envia(f"m {CANAL['cotovelo']} {c} 800")
            time.sleep(1.7)
            st = leitura(pote)
            if st is None:
                print("  TCP sumiu apos mover o cotovelo. Parando.")
                return 3
            if abs(st[0][0] - antes_r) < MOVIMENTO_MINIMO_PX:
                print(f"  o cotovelo foi de {pz['cotovelo']} a {c} e o raio nao mudou.")
                print("  leitura congelada ou junta no batente. Parando.")
                return 4
    else:
        print("  limite de iteracoes.")

    st = leitura(pote)
    if st:
        (rt, at), (rp, ap) = st
        print(f"\nfinal: alinhamento {ap-at:+.2f} graus   distancia {rp-rt:+.1f}px")
    print("pose:", pose())

    if args.soltar:
        print("soltando")
        for us in (2400, 2300, 2200, 2100):
            envia(f"m {CANAL['garra']} {us} 400")
            time.sleep(0.6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
