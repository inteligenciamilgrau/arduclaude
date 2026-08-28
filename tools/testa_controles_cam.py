"""
Descobre quais controles de imagem a camera realmente aceita.

Nem todo driver implementa tudo que o OpenCV expoe: varios `set()` retornam
sucesso e nao mudam nada. O unico teste honesto e escrever um valor diferente
e ler de volta.

Ordem importa: foco manual so responde com o autofoco desligado, e exposicao
manual so responde com a exposicao automatica desligada. Por isso os
automaticos sao desligados primeiro.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/testa_controles_cam.py
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:5000"


def get(caminho, tentativas=30):
    for _ in range(tentativas):
        try:
            with urllib.request.urlopen(BASE + caminho, timeout=5) as r:
                return json.load(r)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(0.5)
    raise SystemExit("bancada nao respondeu")


def post(caminho, payload):
    req = urllib.request.Request(
        BASE + caminho, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def valores():
    return {c["nome"]: c for c in get("/api/camera/controles")["controles"]}


def tenta(nome, alvo, rotulo=None):
    antes = valores()[nome]["valor"]
    post("/api/camera/controles", {"nome": nome, "valor": alvo})
    time.sleep(0.9)
    depois = valores()[nome]["valor"]

    mudou = depois is not None and antes is not None and abs(depois - antes) > 1e-6
    perto = depois is not None and abs(depois - alvo) < max(1.0, abs(alvo) * 0.2)
    if perto:
        veredito = "OK      "
    elif mudou:
        veredito = "PARCIAL "
    else:
        veredito = "IGNORADO"
    print(f"  {veredito} {rotulo or nome:28} pedi {alvo:>8}  "
          f"antes={_f(antes)}  depois={_f(depois)}")
    return perto or mudou


def _f(v):
    return "None" if v is None else f"{v:.2f}"


def main():
    print("== estado inicial ==")
    for nome, c in valores().items():
        print(f"  {c['rotulo']:30} = {_f(c['valor'])}")

    print("\n== desligando os automaticos (precisa vir primeiro) ==")
    ok = {}
    ok["autofoco"] = tenta("autofoco", 0, "autofoco OFF")
    ok["auto_exposicao"] = tenta("auto_exposicao", 0.25, "exposicao automatica OFF")

    print("\n== controles manuais ==")
    ok["foco"] = tenta("foco", 60)
    ok["exposicao"] = tenta("exposicao", -6)
    ok["compensacao_luz"] = tenta("compensacao_luz", 0, "compensacao de luz OFF")
    ok["brilho"] = tenta("brilho", 140)
    ok["contraste"] = tenta("contraste", 140)
    ok["saturacao"] = tenta("saturacao", 140)
    ok["ganho"] = tenta("ganho", 80)

    print("\n===== RESUMO =====")
    funcionam = [n for n, v in ok.items() if v]
    falham = [n for n, v in ok.items() if not v]
    print(f"  respondem      : {', '.join(funcionam) or '(nenhum)'}")
    print(f"  nao respondem  : {', '.join(falham) or '(nenhum)'}")
    if falham:
        print("  -> para os que nao respondem, use o botao de configuracoes do driver")
    return 0


if __name__ == "__main__":
    sys.exit(main())
