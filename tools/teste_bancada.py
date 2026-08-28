"""
Teste ponta a ponta da bancada web: HTTP -> serial -> Arduino -> HTTP,
mais uma verificacao de que o stream MJPEG entrega frames JPEG de verdade.

    PY="<VENV>/Scripts/python.exe"
    "$PY" tools/teste_bancada.py
"""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000"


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


def espera_servidor(tentativas=40):
    for _ in range(tentativas):
        try:
            return get("/api/log?desde=0")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(0.5)
    raise SystemExit("servidor nao respondeu")


def comando(cmd, espera_txt, timeout=3.0):
    """Manda um comando e espera a resposta correspondente aparecer no log."""
    marca = get("/api/log?desde=0")["linhas"]
    ultimo = marca[-1]["seq"] if marca else 0
    post("/api/enviar", {"cmd": cmd})

    fim = time.time() + timeout
    vistas = []
    while time.time() < fim:
        d = get(f"/api/log?desde={ultimo}")
        for l in d["linhas"]:
            vistas.append(l["txt"])
            ultimo = max(ultimo, l["seq"])
        if any(espera_txt in v for v in vistas):
            return True, vistas, d
        time.sleep(0.15)
    return False, vistas, get("/api/log?desde=0")


def testa_video(minimo=3):
    """Le o multipart e conta quantos JPEG reais chegaram."""
    frames, dados = 0, b""
    try:
        with urllib.request.urlopen(BASE + "/video", timeout=10) as r:
            fim = time.time() + 6
            while time.time() < fim and frames < minimo:
                pedaco = r.read(8192)
                if not pedaco:
                    break
                dados += pedaco
                # SOI/EOI de JPEG: todo frame comeca com FFD8 e termina com FFD9
                frames = dados.count(b"\xff\xd8\xff")
    except Exception as exc:
        return 0, f"{exc}"
    return frames, None


def main():
    print(f"-- aguardando {BASE}")
    estado = espera_servidor()
    print(f"   serial conectada : {estado['conectado']}  ({estado['porta']})")
    print(f"   camera ativa     : {estado['camera']}")
    if estado.get("erro"):
        print(f"   erro serial      : {estado['erro']}")

    checks = []

    print("\n-- chat: ping")
    ok, vistas, _ = comando("ping", "pong")
    checks.append(("chat ping -> pong", ok))
    for v in vistas:
        print(f"   {v}")

    print("\n-- chat: texto livre")
    ok, vistas, _ = comando("ola arduino", "eco: ola arduino")
    checks.append(("chat texto livre -> eco", ok))
    for v in vistas:
        print(f"   {v}")

    print("\n-- botao LED")
    ok_on, vistas, d = comando("led on", "led ON")
    for v in vistas:
        print(f"   {v}")
    checks.append(("led on -> placa responde ON", ok_on))
    checks.append(("estado do LED sincronizou (True)", d["led"] is True))

    ok_off, vistas, d = comando("led off", "led OFF")
    for v in vistas:
        print(f"   {v}")
    checks.append(("led off -> placa responde OFF", ok_off))
    checks.append(("estado do LED sincronizou (False)", d["led"] is False))

    print("\n-- stream de video")
    frames, erro = testa_video()
    print(f"   frames JPEG recebidos: {frames}" + (f"  ({erro})" if erro else ""))
    checks.append(("MJPEG entrega frames", frames >= 3))

    print("\n===== RESULTADO =====")
    for nome, ok in checks:
        print(f"  {'OK    ' if ok else 'FALHOU'}  {nome}")
    todos = all(ok for _, ok in checks)
    print("=====================")
    print("BANCADA OK" if todos else "algo falhou - ver acima")
    return 0 if todos else 1


if __name__ == "__main__":
    sys.exit(main())
