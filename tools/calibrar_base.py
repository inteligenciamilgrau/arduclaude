"""
Calibra a base usando a camera: rastreia a garra ao longo do arco e mede
quantos GRAUS POR MICROSSEGUNDO o servo realmente entrega.

Por que a base e a junta certa para isso: ela gira em torno de um eixo
vertical, entao a garra descreve um arco no plano da mesa, que a camera de
cima mede sem distorcao de perspectiva. Ombro e cotovelo giram em torno de
eixos horizontais e vem "em direcao a lente" - a perspectiva comprime o
movimento e a leitura mente.

Alvo de rastreio: o servo AZUL da garra. E o unico objeto de azul saturado
na bancada, entao um filtro de matiz o isola sem depender de iluminacao.

Metodo:
  1. varre a base em passos, localizando o servo azul em cada passo
  2. ajusta um circulo aos pontos - o centro e o eixo de rotacao da base
  3. converte cada ponto no angulo em torno desse centro
  4. ajusta uma reta angulo x pulso -> graus por microssegundo

O resultado serve para tres coisas: achar o meio geometrico da base, dar um
ponto de partida para ombro e cotovelo (mesmo chip, mesmo prescale, mesma
familia de servo) e conferir a temporizacao - um SG90 com pulso correto faz
cerca de 10,3us por grau, ou seja ~0,097 graus por us.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/calibrar_base.py --canal 15 --de 1500 --ate 2100 --passo 50
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

BASE = "http://127.0.0.1:5000"
SOI, EOI = b"\xff\xd8\xff", b"\xff\xd9"

# azul do corpo do servo em HSV (matiz do OpenCV vai de 0 a 179)
AZUL_MIN = np.array([95, 90, 40])
AZUL_MAX = np.array([130, 255, 255])
AREA_MINIMA = 300


def envia(cmd, timeout=20):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def quadro(timeout=20):
    """Puxa um JPEG do stream da bancada e devolve como imagem."""
    dados = b""
    with urllib.request.urlopen(BASE + "/video", timeout=timeout) as r:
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
                    buf = np.frombuffer(dados[ini:f + 2], dtype=np.uint8)
                    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise SystemExit("nao consegui puxar quadro do stream")


def acha_azul(img, roi=None):
    """Centroide da maior mancha azul saturada dentro da ROI; None se nao achar.

    A ROI nao e luxo: ha outros SG90 azuis na bancada (um sobressalente dentro
    do pote), e eles sao maiores e estao PARADOS. Sem recorte, o rastreador
    trava no objeto errado e devolve o mesmo ponto em todos os pulsos - o que
    passa despercebido se ninguem conferir o espalhamento.
    """
    if roi is not None:
        x1, y1, x2, y2 = roi
        recorte = img[y1:y2, x1:x2]
    else:
        x1, y1 = 0, 0
        recorte = img

    hsv = cv2.cvtColor(cv2.GaussianBlur(recorte, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, AZUL_MIN, AZUL_MAX)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= AREA_MINIMA]
    if not cnts:
        return None, 0
    c = max(cnts, key=cv2.contourArea)
    mm = cv2.moments(c)
    if mm["m00"] == 0:
        return None, 0
    return (x1 + mm["m10"] / mm["m00"], y1 + mm["m01"] / mm["m00"]), cv2.contourArea(c)


def linearidade(pontos):
    """Quanto os pontos se parecem com uma RETA. 0 = reta perfeita.

    Guarda contra o caso traicoeiro: ajustar circulo a pontos quase colineares
    e um problema mal-condicionado - o centro dispara para o lado, o raio vira
    numero sem significado, e mesmo assim o RESIDUO fica baixo, porque a reta
    e' bem descrita. O resultado sai com cara de medida boa.

    Foi exatamente o que aconteceu no ombro do MeArm: o paralelogramo existe
    para manter a garra na vertical, entao ela anda quase em linha reta e nao
    descreve arco nenhum em torno do eixo do ombro.

    Razao entre os dois valores singulares da nuvem centrada: o menor mede o
    espalhamento perpendicular a direcao principal.
    """
    p = np.asarray(pontos, dtype=float)
    p = p - p.mean(axis=0)
    s = np.linalg.svd(p, compute_uv=False)
    return float(s[1] / s[0]) if s[0] > 0 else 0.0


def instabilidade_centro(pontos):
    """Quanto o centro ajustado passeia ao remover um ponto (fracao do raio).

    Mede diretamente se o centro esta DETERMINADO pelos dados, que e o que
    importa - e o que o residuo nao diz. Valor baixo: arco bem condicionado.
    Valor alto: os pontos nao definem um circulo, so parecem definir.
    """
    # Com 4 pontos ou menos o jackknife nao tem o que testar: tirar um deixa
    # 3, que definem um circulo EXATAMENTE, entao o deslocamento medido seria
    # sempre zero e a guarda aprovaria qualquer coisa. Guarda que nao consegue
    # testar precisa REPROVAR, nao aprovar - foi assim que dois arcos de 3
    # pontos passaram aqui com centros em (92,963) e (1263,-289).
    if len(pontos) < 5:
        return 1.0
    cx, cy, r = ajusta_circulo(pontos)
    if r <= 0:
        return 1.0
    pior = 0.0
    for i in range(len(pontos)):
        sub = pontos[:i] + pontos[i + 1:]
        if len(sub) < 3:
            continue
        c2x, c2y, _ = ajusta_circulo(sub)
        pior = max(pior, math.hypot(c2x - cx, c2y - cy))
    return pior / r


def ajusta_circulo(pontos):
    """Circulo por minimos quadrados (algebrico, de Kasa). Devolve (cx, cy, r)."""
    p = np.asarray(pontos, dtype=float)
    x, y = p[:, 0], p[:, 1]
    A = np.column_stack([x, y, np.ones(len(p))])
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r = math.sqrt(sol[2] + cx ** 2 + cy ** 2)
    return cx, cy, r


def main():
    p = argparse.ArgumentParser(description="Calibra a base por visao")
    p.add_argument("--canal", type=int, default=15)
    p.add_argument("--de", type=int, default=1500)
    p.add_argument("--ate", type=int, default=2100)
    p.add_argument("--passo", type=int, default=50)
    p.add_argument("--acomoda", type=float, default=1.2)
    p.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
                   help="recorte da area de trabalho do braco (exclui servos parados)")
    p.add_argument("--marcado", help="salva o arco tracado sobre a ultima foto")
    p.add_argument("--salvar", help="grava eixo, raio e escala em json")
    args = p.parse_args()

    passo = args.passo if args.ate > args.de else -args.passo
    pulsos, pontos = [], []

    print(f"-- varrendo canal {args.canal}: {args.de} -> {args.ate} de {passo} em {passo}us")
    us = args.de
    ultima = None
    while (us <= args.ate) if passo > 0 else (us >= args.ate):
        envia(f"s {args.canal} {us}")
        time.sleep(args.acomoda)
        quadro(); img = quadro()          # o primeiro descarta buffer velho
        ponto, area = acha_azul(img, args.roi)
        if ponto is None:
            print(f"   {us}us  -> garra azul nao localizada")
        else:
            pulsos.append(us)
            pontos.append(ponto)
            ultima = img
            print(f"   {us}us  -> garra em ({ponto[0]:6.1f}, {ponto[1]:6.1f})  area={int(area)}")
        us += passo

    if len(pontos) < 4:
        raise SystemExit("pontos insuficientes para ajustar o arco")

    # GUARDA 1: o alvo precisa ter se MOVIDO. Se o espalhamento e desprezivel,
    # o rastreador travou num objeto parado e todo o resto seria ruido ajustado
    # a ruido - com aparencia de resultado.
    arr = np.asarray(pontos)
    espalhamento = float(np.hypot(*(arr.max(axis=0) - arr.min(axis=0))))
    print(f"\nespalhamento dos pontos: {espalhamento:.1f}px")
    if espalhamento < 40:
        raise SystemExit(
            "ABORTADO: o ponto rastreado praticamente nao se moveu.\n"
            "  O filtro azul provavelmente travou num servo PARADO da bancada.\n"
            "  Use --roi para recortar so a area onde o braco se move.")

    # GUARDA 3: o centro precisa estar DETERMINADO pelos dados.
    #
    # O residuo nao serve para isso. Num caminho quase reto o circulo ajusta
    # com residuo baixo e mesmo assim o centro e o raio nao significam nada -
    # o erro sai com cara de medida boa. Reajustar deixando um ponto de fora
    # por vez mede a coisa certa: se o centro passeia, ele nao foi determinado.
    #
    # Medido nesta bancada: base 10.8% do raio (bom), ombro 95.3% (degenerado,
    # porque o paralelogramo move a garra quase em linha reta).
    lin = linearidade(pontos)
    inst = instabilidade_centro(pontos)
    print(f"linearidade do caminho     : {lin:.3f}  (0 = reta)")
    print(f"instabilidade do centro    : {100 * inst:.1f}% do raio  (limite 30%)")
    if inst > 0.30:
        raise SystemExit(
            "ABORTADO: o centro do circulo nao esta determinado pelos dados.\n"
            "  Tirar um unico ponto o desloca demais - sinal de caminho quase\n"
            "  reto. Centro, raio e graus/us sairiam sem significado fisico,\n"
            "  ainda que com residuo baixo.\n"
            "  Para esta junta, rastreie o ANGULO DA BARRA em vez da posicao\n"
            "  da garra: a barra gira de verdade em torno do eixo da junta.")

    cx, cy, r = ajusta_circulo(pontos)
    print(f"\neixo de rotacao da base (no quadro): ({cx:.1f}, {cy:.1f})  raio={r:.1f}px")

    angs = np.array([math.degrees(math.atan2(y - cy, x - cx)) for x, y in pontos])
    angs = np.unwrap(np.radians(angs))
    angs = np.degrees(angs)

    pl = np.array(pulsos, dtype=float)
    coef = np.polyfit(pl, angs, 1)
    graus_por_us = coef[0]
    residuo = angs - np.polyval(coef, pl)

    print("\npulso -> angulo no arco:")
    for u, a, res in zip(pulsos, angs, residuo):
        print(f"   {u}us  {a:8.2f} graus   (residuo {res:+5.2f})")

    print(f"\ngraus por microssegundo : {graus_por_us:.4f}")
    print(f"microssegundos por grau : {1.0 / abs(graus_por_us):.2f}")
    print(f"curso de {args.de} a {args.ate}us : {abs(np.polyval(coef, args.ate) - np.polyval(coef, args.de)):.1f} graus")
    print(f"erro tipico do ajuste   : {residuo.std():.2f} graus")

    # GUARDA 2: um ajuste com residuo grande nao descreve os dados. Sem isso,
    # o numero de us/grau sai bonito e mente.
    if residuo.std() > 5.0:
        print("\nAJUSTE RUIM: o residuo tipico passa de 5 graus.")
        print("Os pontos nao caem num arco limpo - nao vou concluir nada sobre")
        print("temporizacao a partir daqui. Confira o rastreio com --marcado.")
        return 1

    esperado = 10.3
    medido = 1.0 / abs(graus_por_us)
    desvio = 100.0 * (medido - esperado) / esperado
    print(f"\nreferencia SG90 com pulso correto: ~{esperado} us/grau")
    print(f"medido: {medido:.2f} us/grau  ({desvio:+.1f}%)")
    if abs(desvio) <= 15:
        print("-> dentro do esperado: a temporizacao do PCA9685 esta coerente")
    else:
        print("-> fora do esperado: sugere erro de temporizacao (oscilador/prescale)")

    if args.salvar:
        with open(args.salvar, "w", encoding="utf-8") as f:
            json.dump({"eixo_px": [round(cx, 1), round(cy, 1)],
                       "raio_px": round(r, 1),
                       "us_por_grau": round(medido, 3),
                       "residuo_graus": round(float(residuo.std()), 3),
                       "instabilidade_centro": round(float(inst), 4),
                       "canal": args.canal,
                       "pulsos": pulsos,
                       "pontos_px": [[round(a, 1), round(b, 1)] for a, b in pontos]},
                      f, indent=2)
        print(f"salvo em {args.salvar}")

    if args.marcado and ultima is not None:
        vis = ultima.copy()
        cv2.circle(vis, (int(cx), int(cy)), int(r), (0, 200, 255), 2)
        cv2.circle(vis, (int(cx), int(cy)), 5, (0, 0, 255), -1)
        for (x, y) in pontos:
            cv2.circle(vis, (int(x), int(y)), 5, (0, 0, 255), -1)
        cv2.imwrite(args.marcado, vis)
        print(f"\nmarcado: {args.marcado}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
