"""
Manda um comando pra placa atraves da bancada web e mostra a resposta.

Util pra rodar do terminal sem tomar a porta serial da bancada - quem fala
com a COM7 continua sendo o servidor, aqui e so HTTP.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/cmd.py scan
    "$PY" tools/cmd.py led on
    "$PY" tools/cmd.py status
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:5000"
ESPERA = 2.5   # segundos coletando resposta depois de enviar


def get(caminho):
    with urllib.request.urlopen(BASE + caminho, timeout=5) as r:
        return json.load(r)


def post(caminho, payload):
    req = urllib.request.Request(
        BASE + caminho,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = " ".join(sys.argv[1:])

    try:
        estado = get("/api/log?desde=0")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
        print(f"bancada nao respondeu em {BASE}: {exc}")
        print("suba com: tools/bancada_web.py --porta COM7 --cam 1")
        return 1

    if not estado["conectado"]:
        print(f"aviso: serial desconectada ({estado.get('erro')})")

    ultimo = estado["linhas"][-1]["seq"] if estado["linhas"] else 0
    post("/api/enviar", {"cmd": cmd})
    print(f">> {cmd}")

    fim = time.time() + ESPERA
    quieto_desde = None
    while time.time() < fim:
        d = get(f"/api/log?desde={ultimo}")
        novas = [l for l in d["linhas"] if l["dir"] == "placa"]
        for l in d["linhas"]:
            ultimo = max(ultimo, l["seq"])
        for l in novas:
            print(f"   {l['txt']}")
        # encerra cedo se a placa ficou 0.6s calada depois de ja ter falado
        if novas:
            quieto_desde = time.time()
        elif quieto_desde and time.time() - quieto_desde > 0.6:
            break
        time.sleep(0.12)
    return 0


if __name__ == "__main__":
    sys.exit(main())
