"""
Etapa 1 - teste do link serial.

Abre a porta (o que reseta o Uno via DTR), confere o banner de boot,
o heartbeat, e testa os comandos vindos do PC. Sai com 0 se tudo passou.

    <VENV>/Scripts/python.exe tools/teste_serial.py [PORTA]
"""
import sys
import time

import serial

PORTA = sys.argv[1] if len(sys.argv) > 1 else "COM7"
BAUD = 115200


def ler(s, segundos, rotulo):
    """Le a serial por N segundos, imprime e devolve tudo que chegou."""
    fim = time.time() + segundos
    buf = ""
    while time.time() < fim:
        dado = s.read(256)
        if dado:
            texto = dado.decode("utf-8", errors="replace")
            buf += texto
            for linha in texto.splitlines():
                if linha.strip():
                    print(f"   [{rotulo}] {linha}")
    return buf


def main():
    print(f"-- abrindo {PORTA} @ {BAUD} (isso reseta o Uno) --")
    with serial.Serial(PORTA, BAUD, timeout=0.2) as s:
        boot = ler(s, 3.5, "boot")

        testes = []
        for cmd, esperado in [("ping", "pong"), ("led", "led ON"), ("robotica", "eco: robotica")]:
            print(f"-- PC -> placa: {cmd!r}")
            s.write((cmd + "\n").encode())
            s.flush()
            resposta = ler(s, 1.2, "resp")
            testes.append((cmd, esperado, esperado in resposta))

    print("\n===== RESULTADO =====")
    checks = [
        ("placa -> PC (banner de boot)", "arduclaude_v1" in boot),
        ("placa -> PC (heartbeat)", "heartbeat #" in boot),
    ]
    checks += [(f"PC -> placa ({c!r} -> {e!r})", ok) for c, e, ok in testes]

    for nome, ok in checks:
        print(f"  {'OK  ' if ok else 'FALHOU'}  {nome}")

    todos = all(ok for _, ok in checks)
    print("=====================")
    print("LINK BIDIRECIONAL CONFIRMADO" if todos else "algo falhou - ver acima")
    return 0 if todos else 1


if __name__ == "__main__":
    sys.exit(main())
