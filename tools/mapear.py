"""
Mapeia o espaco de trabalho: varre poses e registra onde a garra REALMENTE
aparece nas duas cameras.

Por que mapear em vez de modelar: prever a garra a partir de um modelo exige
encadear homografia, cinematica do paralelogramo, relacao da ligacao e
jacobiana - e cada elo traz erro proprio, que se soma. Medindo, todos esses
efeitos (inclusive folga e distorcao da lente) ficam embutidos no dado. Para
alcancar um alvo, procura-se na tabela em vez de calcular.

Deteccao da garra: ela se identifica MOVENDO. Abrir e fechar a pinca e
comparar os quadros isola a garra sem depender de cor - o que importa aqui
porque na vista de cima o branco em sombra puxa para o azul e um filtro de
cor devolve dezenas de manchas falsas. Um unico acionamento serve as duas
cameras, entao o custo e o mesmo de mapear uma so.

Folga: aproximar sempre pelo MESMO lado. Antes de cada pose cada junta vai a
um valor abaixo do alvo e sobe ate ele. Sem isso, a mesma pose comandada
vindo de cima ou de baixo para em lugares diferentes - medido nesta bancada:
70px (~34mm) de diferenca so por inverter o sentido.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/mapear.py --saida mapa.json
    "$PY" tools/mapear.py --saida mapa.json --rapido    # grade menor, para testar
"""
import argparse
import itertools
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
GARRA_A, GARRA_B = 2100, 2400      # aberta / fechada
RECUO = 120                        # us abaixo do alvo, para aproximar sempre subindo

# Recortes onde a garra pode aparecer em cada camera. Recortar importa: sem
# isso o diff pega sombra da bancada, reflexo e movimento de fundo.
ROI = {1: (380, 250, 950, 650), 2: (150, 120, 750, 600)}

# A CABECA da garra (corpo azul do servo) e a referencia certa: ela e o ponto
# invariante do conjunto - nao se move quando a pinca atua. O centroide do
# movimento, usado antes, fica sobre os DEDOS e portanto deslocado para fora,
# e pior: o deslocamento gira junto com a garra. Medido nesta bancada, o vies
# entre os dois era de 57px.
#
# Rastrear por cor tambem dispensa acionar a pinca a cada pose: uma foto no
# lugar de duas fotos mais dois comandos.
AZUL_MIN = np.array([100, 90, 30])
AZUL_MAX = np.array([135, 255, 255])
AZUL_AREA_MIN = 150

# Na vista lateral, y maior = garra mais baixa. A peca toca a mesa por volta
# de y=496, entao acima desse valor a garra esta rente ao tampo.
CAM2_Y_MESA = 496
CAM2_Y_SEGURO = 430          # com folga confortavel para varrer de lado

GRADE = {
    "base":     [1658, 1758, 1858, 1958],
    "ombro":    [1450, 1600, 1750],
    "cotovelo": [1250, 1350, 1450],
}
# Exploracao: com a garra ALTA nao ha o que esbarrar, entao vale varrer a
# lateral inteira. As poses baixas ficam para a grade conservadora.
GRADE_AMPLA = {
    "base":     [1558, 1658, 1758, 1858, 1958, 2058],
    "ombro":    [1400, 1550, 1700, 1850],
    "cotovelo": [1500, 1620, 1740],
}
GRADE_RAPIDA = {
    "base":     [1758, 1908],
    "ombro":    [1500, 1700],
    "cotovelo": [1300, 1420],
}


def envia(cmd, timeout=25):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def quadro(cam, timeout=25):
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


def vai_para(pose, acomoda=0.7):
    """Leva as juntas a pose, sempre chegando por baixo (folga consistente)."""
    for nome, alvo in pose.items():
        envia(f"s {CANAL[nome]} {max(500, alvo - RECUO)}")
    time.sleep(acomoda)
    for nome, alvo in pose.items():
        envia(f"s {CANAL[nome]} {alvo}")
    time.sleep(acomoda + 0.4)


def acha_cabeca(cams=(1, 2)):
    """Centroide do corpo azul do servo da garra, em cada camera.

    So funciona porque o balanco de branco foi corrigido: com a dominante
    ciano anterior, o azul do servo se confundia com a mesa e o filtro
    devolvia dezenas de manchas falsas.
    """
    saida = {}
    for c in cams:
        img = quadro(c)
        if img is None:
            saida[c] = None
            continue
        x0, y0, x1, y1 = ROI[c]
        hsv = cv2.cvtColor(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 0),
                           cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, AZUL_MIN, AZUL_MAX)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cont = [x for x in cont if cv2.contourArea(x) >= AZUL_AREA_MIN]
        if not cont:
            saida[c] = None
            continue
        maior = max(cont, key=cv2.contourArea)
        mm = cv2.moments(maior)
        saida[c] = [round(x0 + mm["m10"] / mm["m00"], 1),
                    round(y0 + mm["m01"] / mm["m00"], 1),
                    int(cv2.contourArea(maior))]
    return saida


def acha_garra(cams=(1, 2), acomoda=0.6):
    """Fallback: um acionamento da pinca e diferenca entre quadros."""
    envia(f"s {CANAL['garra']} {GARRA_A}")
    time.sleep(acomoda)
    a = {c: quadro(c) for c in cams}
    envia(f"s {CANAL['garra']} {GARRA_B}")
    time.sleep(acomoda)
    b = {c: quadro(c) for c in cams}

    saida = {}
    for c in cams:
        if a[c] is None or b[c] is None:
            saida[c] = None
            continue
        x0, y0, x1, y1 = ROI[c]
        ga = cv2.GaussianBlur(cv2.cvtColor(a[c][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        gb = cv2.GaussianBlur(cv2.cvtColor(b[c][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
        m = ((cv2.absdiff(ga, gb) > 18).astype(np.uint8)) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cont = [x for x in cont if cv2.contourArea(x) >= 150]
        if not cont:
            saida[c] = None
            continue
        maior = max(cont, key=cv2.contourArea)
        mm = cv2.moments(maior)
        saida[c] = [round(x0 + mm["m10"] / mm["m00"], 1),
                    round(y0 + mm["m01"] / mm["m00"], 1),
                    int(cv2.contourArea(maior))]
    return saida


def main():
    p = argparse.ArgumentParser(description="Mapeia o espaco de trabalho")
    p.add_argument("--saida", required=True)
    p.add_argument("--rapido", action="store_true")
    p.add_argument("--amplo", action="store_true",
                   help="varre mais longe; so seguro com a garra alta")
    args = p.parse_args()

    grade = GRADE_RAPIDA if args.rapido else (GRADE_AMPLA if args.amplo else GRADE)
    poses = list(itertools.product(grade["base"], grade["ombro"], grade["cotovelo"]))
    print(f"== mapeando {len(poses)} poses ==")
    print(f"   base     {grade['base']}")
    print(f"   ombro    {grade['ombro']}")
    print(f"   cotovelo {grade['cotovelo']}")
    print()

    amostras, falhas = [], 0
    t0 = time.time()
    for i, (b, o, co) in enumerate(poses, 1):
        pose = {"base": b, "ombro": o, "cotovelo": co}
        vai_para(pose)
        pos = acha_cabeca()
        if pos.get(1) is None or pos.get(2) is None:
            pos = acha_garra()      # fallback quando o azul nao aparece
        ok = pos.get(1) is not None and pos.get(2) is not None
        if not ok:
            falhas += 1
        # aval de seguranca pela lateral: quanto sobra ate o tampo
        folga = None
        if pos.get(2):
            folga = round(CAM2_Y_MESA - pos[2][1], 1)
        amostras.append({"pose": pose, "cam1": pos.get(1), "cam2": pos.get(2),
                         "folga_px": folga,
                         "seguro_lateral": None if folga is None
                         else bool(pos[2][1] < CAM2_Y_SEGURO)})
        c1 = pos.get(1); c2 = pos.get(2)
        fg = amostras[-1]["folga_px"]
        sg = amostras[-1]["seguro_lateral"]
        print(f"  {i:3}/{len(poses)}  base={b} ombro={o} cotovelo={co}  "
              f"cam1={'-' if not c1 else f'({c1[0]:.0f},{c1[1]:.0f})'}  "
              f"cam2={'-' if not c2 else f'({c2[0]:.0f},{c2[1]:.0f})'}  "
              f"folga={'-' if fg is None else f'{fg:5.0f}px'} "
              f"{'' if sg is None else ('livre' if sg else 'BAIXA')}")

    dt = time.time() - t0
    with open(args.saida, "w", encoding="utf-8") as f:
        json.dump({"_sobre": "mapa empirico pose->posicao da garra nas duas cameras",
                   "roi": {str(k): v for k, v in ROI.items()},
                   "grade": grade, "recuo_us": RECUO,
                   "amostras": amostras}, f, indent=2, ensure_ascii=False)

    print(f"\n{len(amostras)} amostras em {dt:.0f}s  ({falhas} com falha de deteccao)")
    print(f"salvo em {args.saida}")

    # cobertura: quanto do quadro o braco varre em cada camera
    for c in (1, 2):
        pts = [a[f"cam{c}"] for a in amostras if a.get(f"cam{c}")]
        if len(pts) >= 2:
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            print(f"  camera {c}: {len(pts)} pontos, "
                  f"x {min(xs):.0f}..{max(xs):.0f}  y {min(ys):.0f}..{max(ys):.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
