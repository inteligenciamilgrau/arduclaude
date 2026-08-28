"""Lista as cameras de video vistas pelo Windows e testa se abrem no OpenCV."""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2

try:
    from pygrabber.dshow_graph import FilterGraph
    NOMES = FilterGraph().get_input_devices()
except Exception as exc:  # pygrabber e' opcional
    print(f"(nomes indisponiveis: {exc})")
    NOMES = []

print(f"DirectShow enxerga {len(NOMES)} dispositivo(s):")
for i, nome in enumerate(NOMES):
    print(f"  [{i}] {nome}")

print("\nTestando abertura no OpenCV (CAP_DSHOW):")
for i in range(max(len(NOMES), 4)):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        continue
    ok, frame = cap.read()
    if ok and frame is not None:
        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS)
        nome = NOMES[i] if i < len(NOMES) else "?"
        print(f"  [{i}] OK  {w}x{h} @ {fps:.0f}fps  - {nome}")
    else:
        print(f"  [{i}] abriu mas nao entregou frame")
    cap.release()
