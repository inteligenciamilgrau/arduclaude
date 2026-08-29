"""
Cinematica direta e inversa do MeArm. Sem laco, sem foto, sem iteracao.

ANGULOS ABSOLUTOS, medidos a partir do CHAO. Isso nao e escolha de notacao,
e a maquina: os dois servos ficam na BASE e o cotovelo e acionado por uma
barra de ligacao, nao por um motor montado no braco. Entao o servo do
cotovelo comanda a orientacao do antebraco em relacao ao mundo, nao em
relacao ao braco - nada de somar os angulos em cadeia.

Os dados da bancada ja diziam isso antes de alguem perceber: mover o ombro
TRANSLADAVA a garra sem gira-la. Num cotovelo relativo, mexer o ombro
arrastaria o antebraco junto.

O PARALELOGRAMO paga duas vezes. Alem de desacoplar os angulos, ele mantem a
placa da garra sempre horizontal - entao o offset da ferramenta e CONSTANTE
no mundo (50mm para fora, 10.4mm para baixo) e nao precisa de matriz de rotacao
nenhuma. Foi tambem por isso que o TCP polar funcionou na visao e a versao
com offset (dx,dy) fixo em pixels falhava: o offset e mesmo constante, so
estava escrito no sistema errado.

Geometria (medida com regua na bancada):

    h  = 65mm   chao -> eixo do ombro
    L1 = 80mm   eixo do ombro -> eixo do cotovelo
    L2 = 80mm   eixo do cotovelo -> punho
    ferramenta  50mm para FORA, 10.4mm para BAIXO, sempre paralela ao chao

    pose de repouso: ombro 90 graus (vertical), cotovelo 0 graus (horizontal)

Com L1 == L2 a inversa fica particularmente limpa: o triangulo e isosceles,
entao os dois angulos saem de uma unica bissecao.

    r = L1*cos(t1) + L2*cos(t2) + 50
    z = h + L1*sin(t1) + L2*sin(t2) - 10.4

O que este modulo NAO resolve: folga (~50us ao reverter o cotovelo) e o
deslocamento fisico do braco na mesa. A folga se trata aproximando sempre
pelo mesmo lado; o deslocamento, recalibrando a base. A cinematica leva perto
e rapido - os ultimos milimetros continuam sendo da visao.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/cinematica.py --teste
    "$PY" tools/cinematica.py --fk 1850 1700 1700
    "$PY" tools/cinematica.py --ik 130 0 126
"""
import argparse
import json
import math
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))

# --- geometria, em mm ---
ALTURA_OMBRO = 65.0
BRACO = 80.0            # ombro -> cotovelo
ANTEBRACO = 80.0        # cotovelo -> punho
FERRAMENTA_FORA = 50.0  # punho -> ponto de pega, na horizontal
FERRAMENTA_BAIXO = 10.4 # punho -> ponto de pega, na vertical

# --- escalas dos servos, medidas por varredura de arco na camera ---
# Sinal: quanto o angulo no mundo muda por us de pulso.
US_POR_GRAU_BASE = 10.53
US_POR_GRAU_OMBRO = None      # a medir: rastrear a BARRA do ombro
US_POR_GRAU_COTOVELO = 11.16

# --- ancoras: qual pulso corresponde a qual angulo ---
# A pose de repouso da foto: ombro vertical, antebraco horizontal.
REPOUSO = {"base": None, "ombro": None, "cotovelo": None}
ANGULO_REPOUSO = {"base": 0.0, "ombro": 90.0, "cotovelo": 0.0}

# POSES DE REFERENCIA, definidas A OLHO na bancada.
#
# Tentei tirar escala e ancora por ajuste de arco na camera e falhou tres
# vezes: arco raso demais da centro indeterminado, e os ajustes que passavam
# na trava estatistica produziam ancora de 3441us (o servo satura em 2500).
# Um olho humano ve "a barra esta vertical" com precisao que esse ajuste nao
# estava alcancando. Entao a calibracao vira: poe o braco na pose, confirma,
# e o pulso daquele instante ancora aquele angulo.
#
# Duas referencias por junta dao escala E offset, sem camera nenhuma.
# UMA pose so. A primeira versao pedia tres - repouso, ombro horizontal e
# antebraco para baixo - e as duas ultimas sao INALCANCAVEIS nesta montagem:
# o ombro tem 53.8 graus de curso e o cotovelo ~45, contra os 90 que aquelas
# poses exigiriam. Pedi ao operador duas poses impossiveis e depois culpei a
# calibracao por nao fechar.
#
# Com us_por_grau medido em todas as juntas, uma pose basta: ela ancora o
# angulo, a escala ja conhecida faz o resto.
REFERENCIAS = {
    "repouso": {
        "descricao": "ombro VERTICAL e antebraco HORIZONTAL (a pose da foto)",
        "angulos": {"base": 0.0, "ombro": 90.0, "cotovelo": 0.0},
    },
}


# Faixa plausivel de escala. Base e cotovelo mediram 10.5 e 11.2 us/grau no
# mesmo PCA9685; qualquer coisa muito fora disso e erro de calibracao, nao
# uma descoberta. Serve para pegar duas referencias gravadas na MESMA pose,
# que produzem escala zero (e divisao por zero logo adiante).
ESCALA_MIN_US_POR_GRAU = 3.0
ESCALA_MAX_US_POR_GRAU = 40.0


def calibra_de_referencias(refs):
    """{pose: {junta: us}} -> (mapa, faltando, problemas).

    mapa: {junta: (us_por_grau, us_no_angulo_zero)}

    Com duas referencias que fixam angulos diferentes na mesma junta, escala e
    offset saem de uma reta por dois pontos. Com uma so, mantem a escala ja
    medida e usa a referencia apenas como ancora.

    As duas referencias precisam ter sido gravadas com o braco EM POSES
    DIFERENTES. Clicar os botoes em sequencia sem mexer o braco grava o mesmo
    pulso para angulos diferentes, escala vira zero e o resto explode - foi o
    que aconteceu na primeira tentativa aqui.
    """
    saida, faltando, problemas = {}, [], []
    medido = {"base": US_POR_GRAU_BASE, "ombro": US_POR_GRAU_OMBRO,
              "cotovelo": US_POR_GRAU_COTOVELO}
    for junta in ("base", "ombro", "cotovelo"):
        pontos = []
        for nome, ref in REFERENCIAS.items():
            ang = ref["angulos"].get(junta)
            us = (refs.get(nome) or {}).get(junta)
            if ang is not None and us is not None:
                pontos.append((nome, float(ang), float(us)))

        por_angulo = {a: (nome, u) for nome, a, u in pontos}
        if len(por_angulo) >= 2:
            (a1, (n1, u1)), (a2, (n2, u2)) = sorted(por_angulo.items())[:2]
            if u1 == u2:
                problemas.append(
                    f"{junta}: '{n1}' e '{n2}' foram gravadas com o mesmo pulso "
                    f"({int(u1)}us) para angulos diferentes ({a1:.0f}° e {a2:.0f}°). "
                    f"Ponha o braco em cada pose ANTES de clicar em definir aqui.")
                faltando.append(junta)
                continue
            escala = (u2 - u1) / (a2 - a1)
            if not (ESCALA_MIN_US_POR_GRAU <= abs(escala) <= ESCALA_MAX_US_POR_GRAU):
                problemas.append(
                    f"{junta}: as duas referencias dao {abs(escala):.1f} us/grau, "
                    f"fora do plausivel ({ESCALA_MIN_US_POR_GRAU:.0f} a "
                    f"{ESCALA_MAX_US_POR_GRAU:.0f}). Alguma das poses nao era o "
                    f"que o rotulo diz.")
                faltando.append(junta)
                continue
            saida[junta] = (escala, u1 - a1 * escala)
        elif len(pontos) == 1 and medido[junta]:
            # O sinal ja vem de 'invertido' no juntas.json; antes eu chumbava
            # aqui por nome de junta, o que atropelava a montagem real.
            _, a1, u1 = pontos[0]
            escala = float(medido[junta])
            saida[junta] = (escala, u1 - a1 * escala)
        else:
            faltando.append(junta)
    return saida, faltando, problemas


def carrega_calibracao(caminho=None):
    """Le escalas e sentido de cada junta em juntas.json.

    As escalas ja estavam medidas la dentro (base 10.65, ombro 11.16) e este
    modulo nao as lia - por isso a calibracao pedia poses extras que nem eram
    alcancaveis. A fonte da verdade e o juntas.json, nao constante no codigo.

    'invertido' existe porque o servo da BASE esta montado de barriga para
    cima: mais us gira para o lado contrario do que a convencao de angulo
    espera. Um flag por junta e mais honesto que um sinal negativo escondido
    no meio de uma conta.
    """
    caminho = caminho or os.path.join(AQUI, "juntas.json")
    try:
        d = json.load(open(caminho, encoding="utf-8"))
    except OSError:
        return
    g = globals()
    for nome, chave in (("base", "US_POR_GRAU_BASE"),
                        ("ombro", "US_POR_GRAU_OMBRO"),
                        ("cotovelo", "US_POR_GRAU_COTOVELO")):
        j = (d.get("juntas") or {}).get(nome) or {}
        esc = j.get("us_por_grau")
        if esc:
            g[chave] = -abs(float(esc)) if j.get("invertido") else abs(float(esc))
    cin = d.get("cinematica") or {}
    for k in ("US_POR_GRAU_BASE", "US_POR_GRAU_OMBRO", "US_POR_GRAU_COTOVELO"):
        if k.lower() in cin:
            g[k] = cin[k.lower()]
    if "repouso_us" in cin:
        REPOUSO.update(cin["repouso_us"])


def us_para_angulo(junta, us):
    esc = {"base": US_POR_GRAU_BASE, "ombro": US_POR_GRAU_OMBRO,
           "cotovelo": US_POR_GRAU_COTOVELO}[junta]
    if esc is None or REPOUSO[junta] is None:
        raise ValueError(f"{junta}: escala ou ancora nao calibrada ainda")
    return ANGULO_REPOUSO[junta] + (us - REPOUSO[junta]) / esc


def angulo_para_us(junta, ang):
    esc = {"base": US_POR_GRAU_BASE, "ombro": US_POR_GRAU_OMBRO,
           "cotovelo": US_POR_GRAU_COTOVELO}[junta]
    if esc is None or REPOUSO[junta] is None:
        raise ValueError(f"{junta}: escala ou ancora nao calibrada ainda")
    return REPOUSO[junta] + (ang - ANGULO_REPOUSO[junta]) * esc


def direta(base_g, ombro_g, cotovelo_g):
    """Angulos (graus, absolutos, do chao) -> ponto de pega (x, y, z) em mm."""
    t1, t2 = math.radians(ombro_g), math.radians(cotovelo_g)
    r = BRACO * math.cos(t1) + ANTEBRACO * math.cos(t2) + FERRAMENTA_FORA
    z = (ALTURA_OMBRO + BRACO * math.sin(t1) + ANTEBRACO * math.sin(t2)
         - FERRAMENTA_BAIXO)
    b = math.radians(base_g)
    return r * math.cos(b), r * math.sin(b), z


def inversa(x, y, z, cotovelo_para_cima=True):
    """Ponto de pega (mm) -> angulos (graus, absolutos). None se inalcancavel.

    Tira a base primeiro (ela so gira o plano), depois resolve o par
    ombro/cotovelo num problema plano de dois elos.
    """
    base_g = math.degrees(math.atan2(y, x))
    r = math.hypot(x, y)

    # do ponto de pega recua para o PUNHO: o offset e constante no mundo
    R = r - FERRAMENTA_FORA
    Z = z + FERRAMENTA_BAIXO - ALTURA_OMBRO

    D = math.hypot(R, Z)
    if D > BRACO + ANTEBRACO or D < abs(BRACO - ANTEBRACO):
        return None                      # fora do alcance

    phi = math.atan2(Z, R)
    # lei dos cossenos no triangulo (BRACO, ANTEBRACO, D)
    cos_a = (D * D + BRACO * BRACO - ANTEBRACO * ANTEBRACO) / (2 * D * BRACO)
    cos_a = max(-1.0, min(1.0, cos_a))
    a = math.acos(cos_a)
    t1 = phi + a if cotovelo_para_cima else phi - a
    # o antebraco fecha o vetor que falta - angulo ABSOLUTO, nao somado
    ex = R - BRACO * math.cos(t1)
    ez = Z - BRACO * math.sin(t1)
    t2 = math.atan2(ez, ex)
    return base_g, math.degrees(t1), math.degrees(t2)


# Zona proibida, medida na bancada: com ombro e cotovelo altos ao mesmo tempo
# os dois servos encostam no batente e travam. Travados puxam ~1A cada, o
# trilho V+ afunda e os servos ficam moles - parece o driver resetando, mas
# nao e: o PCA9685 manteve MODE1 e PRESCALE, e o Arduino nao reiniciou. VCC
# e V+ sao trilhos separados, entao a logica nao percebe a queda.
PROIBIDO_OMBRO_US = 1850
PROIBIDO_COTOVELO_US = 1850


def pose_segura(ombro_us, cotovelo_us, limiar=1800):
    """False quando as duas juntas passam do limiar juntas.

    Nao e uma caixa: cada junta sozinha vai ate 2000. O que nao pode e ALTO E
    ESTICADO ao mesmo tempo, e isso e uma restricao ACOPLADA - min/max por
    junta nao consegue expressar 'A ou B, nunca os dois'.
    """
    return not (ombro_us > limiar and cotovelo_us > limiar)


def limita_intertravado(ombro_us, cotovelo_us, movendo, limiar=1800):
    """Corta a junta que esta se movendo para nao violar o intertravamento.

    'movendo' diz qual das duas o usuario esta comandando; a outra fica onde
    esta. Cortar e melhor que recusar quando vem de um slider: o movimento
    acontece ate onde da e para no limite, em vez de nao responder.
    """
    if movendo == "ombro" and cotovelo_us > limiar:
        return min(ombro_us, limiar)
    if movendo == "cotovelo" and ombro_us > limiar:
        return min(cotovelo_us, limiar)
    return ombro_us if movendo == "ombro" else cotovelo_us


def alcance():
    """Faixa de raio que o ponto de pega consegue atingir, em mm."""
    return (abs(BRACO - ANTEBRACO) + FERRAMENTA_FORA,
            BRACO + ANTEBRACO + FERRAMENTA_FORA)


def _teste():
    ok = True

    def conf(nome, obtido, esperado, tol=1e-6):
        nonlocal ok
        bom = abs(obtido - esperado) <= tol
        ok = ok and bom
        print(f"  {'ok ' if bom else 'FALHA'} {nome}: {obtido:.4f} (esperado {esperado:.4f})")

    print("pose de repouso da foto: ombro 90 graus, cotovelo 0 graus")
    x, y, z = direta(0.0, 90.0, 0.0)
    conf("r do ponto de pega", math.hypot(x, y), BRACO * 0 + ANTEBRACO + FERRAMENTA_FORA, 1e-9)
    conf("z do ponto de pega", z, ALTURA_OMBRO + BRACO - FERRAMENTA_BAIXO, 1e-9)
    print(f"     -> repouso fica em r={math.hypot(x,y):.1f}mm  z={z:.1f}mm\n")

    # A inversa tem DOIS ramos, e com L1 == L2 eles sao o espelho um do outro
    # trocando ombro por cotovelo. Entao exigir inversa(direta(t)) == t so vale
    # dentro de um ramo. O invariante que vale sempre e direta(inversa(p)) == p.
    print("ida e volta em POSICAO: direta(inversa(p)) volta em p?")
    piores = 0.0
    pior_ang = 0.0
    for b in (-40.0, 0.0, 25.0, 60.0):
        for o in (35.0, 60.0, 90.0, 115.0):
            for c in (-35.0, -10.0, 0.0, 20.0, 45.0):
                p = direta(b, o, c)
                r = inversa(*p)
                if r is None:
                    print(f"  FALHA inalcancavel em ({b},{o},{c})")
                    ok = False
                    continue
                q = direta(*r)
                piores = max(piores, max(abs(q[i] - p[i]) for i in range(3)))
                if o >= c:          # mesmo ramo: cotovelo para cima
                    pior_ang = max(pior_ang, max(abs(r[0] - b), abs(r[1] - o),
                                                 abs(r[2] - c)))
    print(f"  {'ok ' if piores < 1e-9 else 'FALHA'} pior erro de posicao: {piores:.2e} mm")
    print(f"  {'ok ' if pior_ang < 1e-9 else 'FALHA'} pior erro angular no ramo: {pior_ang:.2e} graus")
    ok = ok and piores < 1e-9 and pior_ang < 1e-9

    print("  o ramo escolhido tem sempre ombro >= cotovelo?")
    ramo = [inversa(*direta(0.0, o, c)) for o in (35.0, 60.0, 90.0, 115.0)
            for c in (-35.0, 0.0, 45.0)]
    ramo_ok = all(a[1] >= a[2] - 1e-9 for a in ramo)
    print(f"  {'ok ' if ramo_ok else 'FALHA'} {'sim' if ramo_ok else 'nao'}\n")
    ok = ok and ramo_ok

    print("subir 20mm mexe so no z?")
    p0 = direta(15.0, 75.0, -20.0)
    a1 = inversa(p0[0], p0[1], p0[2] + 20.0)
    p1 = direta(*a1)
    conf("dx", p1[0] - p0[0], 0.0, 1e-9)
    conf("dy", p1[1] - p0[1], 0.0, 1e-9)
    conf("dz", p1[2] - p0[2], 20.0, 1e-9)
    print()

    print("recusa o que esta fora do alcance?")
    rmin, rmax = alcance()
    print(f"  raio alcancavel: {rmin:.0f} a {rmax:.0f} mm")
    fora = inversa(rmax + 40.0, 0.0, 60.0)
    print(f"  {'ok ' if fora is None else 'FALHA'} ponto muito longe -> {fora}")
    ok = ok and fora is None
    print()
    print("TODOS OS TESTES PASSARAM" if ok else "TEM TESTE FALHANDO")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description="Cinematica do MeArm")
    p.add_argument("--teste", action="store_true")
    p.add_argument("--fk", nargs=3, type=float, metavar=("BASE", "OMBRO", "COTOVELO"),
                   help="angulos em graus -> ponto de pega")
    p.add_argument("--ik", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="ponto de pega em mm -> angulos")
    args = p.parse_args()
    carrega_calibracao()

    if args.teste:
        return _teste()
    if args.fk:
        x, y, z = direta(*args.fk)
        print(f"ponto de pega: x={x:.1f}  y={y:.1f}  z={z:.1f} mm  (r={math.hypot(x,y):.1f})")
        return 0
    if args.ik:
        r = inversa(*args.ik)
        if r is None:
            rmin, rmax = alcance()
            print(f"fora do alcance (raio util: {rmin:.0f} a {rmax:.0f} mm)")
            return 1
        print(f"base={r[0]:.2f}  ombro={r[1]:.2f}  cotovelo={r[2]:.2f} graus")
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
