"""Entrada de video: webcam ou arquivo gravado."""

import sys

import cv2


def abrir_fonte(fonte: str) -> cv2.VideoCapture:
    """Abre a webcam (se `fonte` for um numero, ex.: "0") ou um arquivo de video.

    Para a webcam, pedimos 640x480 (resolucao exigida no enunciado).
    """
    if fonte.isdigit():
        print(f"Abrindo a camera {fonte}...")
        captura = cv2.VideoCapture(int(fonte), backend_camera())
        captura.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        captura = cv2.VideoCapture(fonte)

    if not captura.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir a fonte de video: {fonte}")
    return captura


def fps_da_fonte(captura: cv2.VideoCapture) -> float:
    """FPS informado pelo video/camera; 30 se nao for informado (ex.: DirectShow da 0)."""
    fps = captura.get(cv2.CAP_PROP_FPS)
    return fps if fps and fps > 0 else 30.0


def abrir_gravador(caminho: str, fps: float, largura: int, altura: int) -> cv2.VideoWriter:
    """Cria o arquivo de video de saida (.mp4)."""
    gravador = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"mp4v"), fps, (largura, altura))
    if not gravador.isOpened():
        raise RuntimeError(f"Nao foi possivel criar o video de saida: {caminho}")
    return gravador


def backend_camera() -> int:
    """Escolhe como o OpenCV conversa com a camera.

    No Windows usamos o DirectShow: o padrao (Media Foundation) chegou a levar
    ~90 s so para abrir a camera USB, contra ~1 s do DirectShow. Nos outros
    sistemas deixamos o OpenCV escolher.
    """
    if sys.platform == "win32":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY
