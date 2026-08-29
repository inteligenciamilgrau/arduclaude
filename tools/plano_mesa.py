"""
Calcula a homografia do plano da mesa a partir da placa MINDERA (87mm de lado).

Por que isso resolve a profundidade: uma camera so nao mede distancia, mas
tudo que esta APOIADO NA MESA vive num plano conhecido. Um quadrado de lado
conhecido nesse plano da quatro correspondencias, e quatro correspondencias
determinam a homografia. Com ela, qualquer pixel de algo apoiado na mesa vira
coordenada real em milimetros.

E o pulo do gato para a garra: a SOMBRA dela esta no plano da mesa. Entao a
homografia converte a sombra em coordenada de chao - exatamente o que precisa
ser comparado com a base da peca. Alinhar sombra com base elimina o erro que
vem de a garra estar no alto.

Cantos arredondados: pegar o extremo do contorno subestima o canto. Aqui as
quatro BORDAS viram retas por ajuste, e o canto e a intersecao delas - assim
o arredondamento nao entra na conta.

Validacao: a base do robo mede 92x142mm de verdade. Medir ela ATRAVES da
homografia e comparar e o teste honesto - calibrar num objeto e conferir noutro.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/plano_mesa.py --foto plano.jpg --marcado saida.jpg
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

LADO_MM = 87.0
# A placa foi reposicionada e passou a ocupar x 687..909; o recorte antigo ia
# so ate x=820, entao um pedaco dela ficava de fora e o detector - que exige o
# quadrado INTEIRO - desistia. Sintoma enganoso: a peca tambem sumia, porque
# ela depende da homografia, que depende da placa.
ROI_PADRAO = (640, 150, 960, 430)   # onde a placa costuma estar


def acha_placa(img, roi=ROI_PADRAO, verboso=False):
    """Devolve os 4 cantos da placa escura, em coordenadas do quadro."""
    x1, y1, x2, y2 = roi
    sub = img[y1:y2, x1:x2]
    cinza = cv2.GaussianBlur(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    # A placa e bem mais escura que a mesa (mediana 44 contra 160 medidos aqui).
    # ABERTURA, nunca fechamento: o fechamento cola a placa em objetos escuros
    # vizinhos e o contorno resultante engole os dois. Melhor deixar separado e
    # escolher pela FORMA, que e o que distingue a placa de sombra e tralha.
    _, m = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidatos = []
    for x in c:
        a = cv2.contourArea(x)
        if a < 8000:
            continue
        bx, by, bw, bh = cv2.boundingRect(x)
        # quadrado visto em perspectiva moderada continua quase quadrado
        if not (0.55 <= bw / max(1, bh) <= 1.8):
            continue
        peri = cv2.arcLength(x, True)
        ap = cv2.approxPolyDP(x, 0.03 * peri, True)
        if len(ap) != 4:
            continue
        # o contorno deve preencher bem o proprio poligono: descarta formas ocas
        if a / max(1.0, cv2.contourArea(ap)) < 0.85:
            continue
        candidatos.append((a, x))

    if not candidatos:
        return None, ("nenhuma regiao escura com 4 lados e proporcao de quadrado "
                      "na ROI - confira o recorte e a iluminacao")
    candidatos.sort(key=lambda t: -t[0])
    maior = candidatos[0][1]

    # GUARDA: contorno encostando na borda do recorte esta CORTADO - o lado
    # que falta vira a propria borda da ROI, e os "cantos" saem na moldura.
    # Sem isso o erro passa como se fosse uma placa legitima.
    h, w = m.shape
    pts = maior.reshape(-1, 2)
    if (pts[:, 0].min() <= 1 or pts[:, 1].min() <= 1 or
            pts[:, 0].max() >= w - 2 or pts[:, 1].max() >= h - 2):
        return None, ("a regiao escura toca a borda do recorte - ela vaza para "
                      "fora da ROI ou esta grudada em outro objeto escuro. "
                      "Ajuste --roi para conter a placa inteira e so ela.")

    # aproxima em poligono; afrouxa epsilon ate cair em 4 lados
    cantos = None
    peri = cv2.arcLength(maior, True)
    for k in np.arange(0.01, 0.10, 0.005):
        ap = cv2.approxPolyDP(maior, k * peri, True)
        if len(ap) == 4:
            cantos = ap.reshape(4, 2).astype(float)
            break
    if cantos is None:
        return None, "nao consegui reduzir o contorno a 4 lados"

    cantos = refina_por_bordas(maior.reshape(-1, 2).astype(float), cantos)
    cantos[:, 0] += x1
    cantos[:, 1] += y1
    if verboso:
        print(f"  area da placa: {int(cv2.contourArea(maior))}px")
    return ordena(cantos), None


def refina_por_bordas(pontos, cantos):
    """Ajusta uma reta a cada borda e cruza as vizinhas.

    O canto real de um quadrado de cantos arredondados nao existe no contorno -
    ele e onde as duas bordas SE CRUZARIAM. Ajustar as retas e intersectar
    recupera esse ponto.
    """
    cantos = ordena(cantos)
    retas = []
    for i in range(4):
        a, b = cantos[i], cantos[(i + 1) % 4]
        # pontos do contorno proximos do segmento a-b, com margem nas pontas
        d = b - a
        L = np.hypot(*d)
        if L < 1:
            return cantos
        u = d / L
        rel = pontos - a
        t = rel @ u
        perp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        sel = (t > 0.18 * L) & (t < 0.82 * L) & (perp < 0.08 * L)
        if sel.sum() < 12:
            return cantos
        vx, vy, x0, y0 = cv2.fitLine(pontos[sel].astype(np.float32),
                                     cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        retas.append((float(x0), float(y0), float(vx), float(vy)))

    novos = []
    for i in range(4):
        r1 = retas[(i - 1) % 4]
        r2 = retas[i]
        p = intersecao(r1, r2)
        if p is None:
            return cantos
        novos.append(p)
    return ordena(np.array(novos))


def intersecao(r1, r2):
    x1, y1, vx1, vy1 = r1
    x2, y2, vx2, vy2 = r2
    den = vx1 * vy2 - vy1 * vx2
    if abs(den) < 1e-9:
        return None
    t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / den
    return [x1 + t * vx1, y1 + t * vy1]


def ordena(p):
    """Ordena os 4 cantos em volta do centro, no sentido do relogio.

    Ordenar por min/max de (x+y) e (x-y) e o truque comum, mas ele QUEBRA com
    o quadrado girado perto de 45 graus: varios cantos ficam com somas
    parecidas e o mesmo ponto sai escolhido duas vezes, produzindo lados de
    comprimento zero. Angulo em torno do centroide funciona em qualquer
    orientacao. Como o quadrado tem os quatro lados iguais, basta a ordem
    ciclica ser consistente - qual canto vira a origem so gira o referencial.
    """
    p = np.asarray(p, dtype=float)
    c = p.mean(axis=0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]

    # ANCORA: a ordem ciclica sozinha nao basta. Se o canto inicial variar
    # entre uma deteccao e outra, o referencial em milimetros GIRA junto, e a
    # mesma peca parada aparece em coordenadas diferentes - foi o que
    # aconteceu aqui (68,168) numa leitura e (51,127) na seguinte.
    # Fixar a origem no canto mais proximo do topo-esquerdo da imagem torna o
    # referencial reprodutivel, preservando a ordem ciclica.
    inicio = int(np.argmin(p.sum(axis=1)))
    return np.roll(p, -inicio, axis=0)


def homografia(cantos, lado=LADO_MM):
    """Pixel -> milimetro no plano da mesa. Origem no canto topo-esquerdo."""
    destino = np.array([[0, 0], [lado, 0], [lado, lado], [0, lado]], dtype=np.float32)
    H, _ = cv2.findHomography(cantos.astype(np.float32), destino)
    return H


def para_mm(H, ponto):
    p = np.array([[[float(ponto[0]), float(ponto[1])]]], dtype=np.float32)
    q = cv2.perspectiveTransform(p, H)[0][0]
    return float(q[0]), float(q[1])


def main():
    p = argparse.ArgumentParser(description="Homografia do plano da mesa")
    p.add_argument("--foto", required=True)
    p.add_argument("--roi", nargs=4, type=int, default=list(ROI_PADRAO))
    p.add_argument("--marcado")
    p.add_argument("--salvar", help="grava a homografia em json")
    p.add_argument("--ponto", nargs=2, type=float, action="append",
                   metavar=("X", "Y"), help="converte um pixel para mm")
    args = p.parse_args()

    img = cv2.imread(args.foto)
    if img is None:
        raise SystemExit(f"nao consegui ler {args.foto}")

    cantos, erro = acha_placa(img, tuple(args.roi), verboso=True)
    if cantos is None:
        raise SystemExit(f"placa nao encontrada: {erro}")

    print("cantos da placa (pixels):")
    for i, c in enumerate(cantos):
        print(f"  {i}: ({c[0]:7.1f}, {c[1]:7.1f})")

    # sanidade: os 4 lados devem dar perto de 87mm entre si
    lados = [float(np.hypot(*(cantos[(i + 1) % 4] - cantos[i]))) for i in range(4)]
    print(f"\nlados em pixels: " + "  ".join(f"{l:.0f}" for l in lados))
    if min(lados) < 10:
        raise SystemExit(
            "ABORTADO: lado de comprimento ~zero - os cantos colapsaram.\n"
            "  Dois cantos coincidem, entao o quadrilatero e degenerado e a\n"
            "  homografia sairia sem sentido.")
    razao = max(lados) / min(lados)
    print(f"  razao maior/menor: {razao:.3f}  (1.0 seria sem perspectiva)")
    if razao > 1.6:
        raise SystemExit(
            f"ABORTADO: lados desiguais demais ({razao:.2f}).\n"
            "  Um quadrado real sob perspectiva moderada nao deforma tanto -\n"
            "  provavelmente o contorno detectado nao e a placa.")

    H = homografia(cantos)
    print(f"\nescala media: {LADO_MM / (sum(lados)/4):.4f} mm por pixel "
          f"(varia com a perspectiva; a homografia trata isso)")

    if args.salvar:
        with open(args.salvar, "w", encoding="utf-8") as f:
            json.dump({"H": H.tolist(), "lado_mm": LADO_MM,
                       "cantos_px": cantos.tolist()}, f, indent=2)
        print(f"homografia salva em {args.salvar}")

    for pt in (args.ponto or []):
        x, y = para_mm(H, pt)
        print(f"  pixel ({pt[0]:.0f},{pt[1]:.0f}) -> ({x:7.1f}, {y:7.1f}) mm")

    if args.marcado:
        vis = img.copy()
        cv2.polylines(vis, [cantos.astype(int)], True, (0, 0, 255), 2)
        for i, c in enumerate(cantos):
            cv2.circle(vis, (int(c[0]), int(c[1])), 6, (0, 255, 255), -1)
            cv2.putText(vis, str(i), (int(c[0]) + 8, int(c[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imwrite(args.marcado, vis)
        print(f"marcado: {args.marcado}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
