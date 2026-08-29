"""
Alinha o TCP sobre a peca em malha fechada, com jacobiana MEDIDA na hora.

Por que medir em vez de usar o mapa: o mapa empirico (mapa_cabeca.json) foi
levantado com o braco numa posicao fisica que ja mudou - nesta bancada ele se
deslocou duas vezes numa sessao, 19px e 17.8px. A jacobiana e derivada, entao
sobrevive a translacao; mas o mapa tambem envelhece por folga e por remontagem,
e quando envelheceu o laco andou para o lado ERRADO: o erro subiu de 220px para
276px em duas iteracoes. Medir tres sondas custa ~30s e vale a sessao inteira.

TAMANHO DA SONDA IMPORTA. Com 80us a medida saiu degenerada - base e cotovelo
apareceram quase paralelos, e o minimo quadrado explodiu pedindo -4649us numa
junta. A folga e de ~50us: uma sonda de 80us gasta a maior parte so tirando
folga, e o que sobra e ruido. Com 250us a mesma medida deu condicionamento 2.5,
perfeitamente utilizavel.

POR QUE MALHA FECHADA, e nao so cinematica: a ponte pixel->robo ajustada aqui
deu 5mm de erro medio e 14mm no pior caso, e trocar afim por homografia quase
nao mudou (5.43 -> 4.95mm). Nao e perspectiva - e FOLGA, que nao e funcao da
posicao e sim do HISTORICO do movimento. Nenhum ajuste modela isso. Por isso a
cinematica leva perto e rapido, e o ajuste fino e sempre por realimentacao.

OCLUSAO: a camera e quase zenital, entao quando o TCP encosta na peca a garra
tapa o alvo. Medido: nas 8 direcoes em volta, a 45px de distancia os dois
continuam visiveis; abaixo disso a peca some. O laco para sozinho quando perde
a peca em vez de perseguir a ultima leitura boa.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/servo_visual.py --sondar          # so mede e mostra a jacobiana
    "$PY" tools/servo_visual.py --executar        # mede e alinha
    "$PY" tools/servo_visual.py --executar --tolerancia-mm 3
"""
import argparse
import json
import math
import sys
import time
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:5000"
CANAL = {"base": 15, "ombro": 13, "cotovelo": 14, "garra": 12}
JUNTAS = ("base", "ombro", "cotovelo")

# Sonda grande de proposito: a folga e de ~50us por junta.
PASSO_SONDA_US = 250
RECUO_US = 150          # chega sempre por baixo: folga sempre do mesmo lado
PASSO_MAX_US = 110
TOLERANCIA_MM = 4.0
# abaixo disso a garra comeca a tapar a peca na camera de cima
LIMITE_OCLUSAO_PX = 45


def envia(cmd, timeout=25):
    req = urllib.request.Request(
        BASE + "/api/enviar", data=json.dumps({"cmd": cmd}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def visao():
    return json.load(urllib.request.urlopen(BASE + "/api/visao", timeout=15))


def juntas():
    return json.load(urllib.request.urlopen(BASE + "/api/juntas", timeout=15))["juntas"]


def pose():
    s = json.load(urllib.request.urlopen(
        BASE + "/api/log?desde=999999", timeout=15))["servos"]
    return {j: int(s[str(CANAL[j])]) for j in JUNTAS if str(CANAL[j]) in s}


def fonte_estavel(n=6, espera=0.2):
    """A origem do TCP e a MESMA em todas as leituras?

    A reserva polar entrega um ponto DIFERENTE do TCP por dois pontos. Se o
    adesivo aparece e some, o sistema alterna entre as duas definicoes e o
    alvo pula ~60px - medido aqui: os dois pontos oscilavam 0.7px cada, e o
    TCP resultante 30.6px, so por causa da troca. Para um laco, referencia que
    troca de definicao e pior que referencia ausente.
    """
    fontes = set()
    for _ in range(n):
        fontes.add(visao().get("tcp_origem"))
        time.sleep(espera)
    return (len(fontes) == 1), fontes


def mediana(campo, n=7, espera=0.2):
    """Mediana de n leituras: o adesivo do TCP oscila ~1px mesmo parado."""
    vs = []
    for _ in range(n):
        d = visao()
        if d.get(campo):
            vs.append(d[campo])
        time.sleep(espera)
    return np.median(np.array(vs), axis=0) if len(vs) >= max(3, n // 2) else None


def vai(alvo, cfg):
    """Move as juntas chegando sempre por baixo, para folga consistente."""
    for j, u in alvo.items():
        lo = int(cfg[j]["min_us"])
        envia(f"m {CANAL[j]} {max(lo, u - RECUO_US)} 700")
    time.sleep(1.1)
    for j, u in alvo.items():
        envia(f"m {CANAL[j]} {u} 700")
    time.sleep(1.6)


def mede_jacobiana(cfg):
    """d(TCP em pixel)/d(pulso) para cada junta, medido agora."""
    p0 = mediana("tcp_px")
    if p0 is None:
        return None, None
    base = pose()
    J = {}
    for j in JUNTAS:
        alvo = dict(base)
        alvo[j] = min(int(cfg[j]["max_us"]), base[j] + PASSO_SONDA_US)
        if alvo[j] == base[j]:
            alvo[j] = max(int(cfg[j]["min_us"]), base[j] - PASSO_SONDA_US)
        d = alvo[j] - base[j]
        vai(alvo, cfg)
        p1 = mediana("tcp_px")
        vai(base, cfg)
        if p1 is None or d == 0:
            return None, None
        J[j] = (p1 - p0) / d
    A = np.column_stack([J[j] for j in JUNTAS])
    return A, J


def escala_mm_por_px():
    d = visao()
    if d.get("erro_mm") and d.get("tcp_px") and d.get("peca_px"):
        px = np.linalg.norm(np.array(d["peca_px"]) - np.array(d["tcp_px"]))
        if px > 1:
            return d["erro_mm"] / px
    return 0.48


def main():
    p = argparse.ArgumentParser(description="Alinha o TCP sobre a peca")
    p.add_argument("--executar", action="store_true")
    p.add_argument("--sondar", action="store_true", help="so mede a jacobiana")
    p.add_argument("--iteracoes", type=int, default=10)
    p.add_argument("--tolerancia-mm", type=float, default=TOLERANCIA_MM)
    args = p.parse_args()

    cfg = juntas()
    d = visao()
    if not d.get("tcp_px"):
        print("TCP nao visivel; nao da para medir nem alinhar.")
        return 1
    print(f"TCP por: {d.get('tcp_origem', '?')}")

    estavel, fontes = fonte_estavel()
    if not estavel:
        nomes = sorted(str(f) for f in fontes)
        print(f"\nTCP alternando entre {nomes}.")
        print("  Cada uma da um ponto diferente; o laco perseguiria um alvo que")
        print("  pula. Prenda o adesivo ou ajuste a iluminacao antes de alinhar.")
        return 3
    suspeito = visao().get("tcp_suspeito")
    if suspeito:
        print(f"\n{suspeito}")
        print("  Recalibre tcp_ao_longo/tcp_perp antes de confiar no alinhamento.")
        return 4

    A, J = mede_jacobiana(cfg)
    if A is None:
        print("nao consegui medir a jacobiana (TCP sumiu durante a sonda).")
        return 1
    print(f"\njacobiana medida com sonda de {PASSO_SONDA_US}us:")
    for j in JUNTAS:
        ang = math.degrees(math.atan2(J[j][1], J[j][0]))
        print(f"  {j:9} ({J[j][0]:+.4f},{J[j][1]:+.4f}) px/us   "
              f"direcao {ang:+7.1f}g   {np.linalg.norm(J[j])*PASSO_SONDA_US:5.1f}px na sonda")
    s = np.linalg.svd(A, compute_uv=False)
    cond = s[0] / max(s[1], 1e-9)
    print(f"  condicionamento {cond:.1f}", end="")
    if cond > 8:
        print("  <- ALTO: direcoes quase paralelas, alinhamento vai patinar")
        return 2
    print("  (ok)")

    if not args.executar or args.sondar:
        print("\n(use --executar para alinhar)")
        return 0

    esc = escala_mm_por_px()
    print(f"\nalinhando  (escala {esc:.3f} mm/px, tolerancia {args.tolerancia_mm}mm)")
    for it in range(args.iteracoes):
        t = mediana("tcp_px")
        pc = mediana("peca_px")
        if t is None or pc is None:
            # nao insistir contra leitura velha: e como o laco se perde
            print("  peca ou TCP fora de vista - parando "
                  f"(a garra tapa a peca abaixo de ~{LIMITE_OCLUSAO_PX}px)")
            break
        e = pc - t
        n = float(np.linalg.norm(e))
        pz = pose()
        print(f"  {it+1:2}: {n*esc:5.1f}mm ({n:5.1f}px)  "
              f"base={pz['base']} ombro={pz['ombro']} cot={pz['cotovelo']}")
        if n * esc <= args.tolerancia_mm:
            print("  dentro da tolerancia")
            break
        lam = 0.02 if n > 25 else 0.06        # mais amortecido perto do alvo
        ganho = 0.7 if n > 25 else 0.45
        passo = np.clip(np.linalg.solve(A.T @ A + lam * np.eye(3), A.T @ e) * ganho,
                        -PASSO_MAX_US, PASSO_MAX_US)
        alvo = {}
        for k, j in enumerate(JUNTAS):
            lo, hi = int(cfg[j]["min_us"]), int(cfg[j]["max_us"])
            alvo[j] = int(np.clip(pz[j] + passo[k], lo, hi))
        for j in JUNTAS:
            envia(f"m {CANAL[j]} {alvo[j]} 700")
        time.sleep(1.8)

    t = mediana("tcp_px")
    pc = mediana("peca_px")
    if t is not None and pc is not None:
        n = float(np.linalg.norm(pc - t))
        print(f"\nfinal: {n*esc:.1f}mm ({n:.1f}px)")
    print("pose:", pose())
    return 0


if __name__ == "__main__":
    sys.exit(main())
