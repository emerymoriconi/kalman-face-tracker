"""Entrada de video: webcam ou arquivo gravado."""

import cv2


def abrir_fonte(fonte: str) -> cv2.VideoCapture:
    """Abre a webcam (se `fonte` for um numero, ex.: "0") ou um arquivo de video.

    Para a webcam, pedimos 640x480 (resolucao exigida no enunciado).
    """
    if fonte.isdigit():
        captura = cv2.VideoCapture(int(fonte))
        captura.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        captura = cv2.VideoCapture(fonte)

    if not captura.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir a fonte de video: {fonte}")
    return captura
