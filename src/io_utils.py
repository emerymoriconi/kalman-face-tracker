"""Entrada e saida: webcam ou video gravado, video de saida, log CSV e referencia manual."""

import csv
import sys

import cv2

# Colunas do log CSV por quadro (uma linha por quadro processado).
COLUNAS_LOG = [
    "frame", "t", "det_found", "det_cx", "det_cy", "det_w", "det_h", "accepted", "d2",
    "pred_x", "pred_y", "est_x", "est_y", "est_vx", "est_vy", "misses", "state", "fps",
]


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


def linha_do_log(quadro: int, t: float, n_caixas: int, resultado: dict, fps: float) -> dict:
    """Monta uma linha do log CSV a partir do resultado de FaceTracker.passo().

    Campos sem valor (ex.: sem deteccao, sem trilha) ficam vazios ("").
    det_* e a caixa candidata do quadro: a aceita, ou a mais proxima se rejeitada.
    """
    vazio = ""
    caixa, mu_pred, mu = resultado["caixa"], resultado["mu_pred"], resultado["mu"]
    linha = {
        "frame": quadro,
        "t": round(t, 4),
        "det_found": int(n_caixas > 0),
        "det_cx": vazio, "det_cy": vazio, "det_w": vazio, "det_h": vazio,
        "accepted": int(resultado["aceita"]),
        "d2": vazio if resultado["d2"] is None else round(resultado["d2"], 4),
        "pred_x": vazio, "pred_y": vazio,
        "est_x": vazio, "est_y": vazio, "est_vx": vazio, "est_vy": vazio,
        "misses": resultado["misses"],
        "state": resultado["estado"],
        "fps": round(fps, 1),
    }
    if caixa is not None:
        x, y, w, h = caixa
        linha.update(det_cx=x + w / 2, det_cy=y + h / 2, det_w=w, det_h=h)
    if mu_pred is not None:
        linha.update(pred_x=round(mu_pred[0], 3), pred_y=round(mu_pred[1], 3))
    if mu is not None:
        linha.update(est_x=round(mu[0], 3), est_y=round(mu[1], 3),
                     est_vx=round(mu[2], 3), est_vy=round(mu[3], 3))
    return linha


def salvar_log(caminho: str, linhas: list[dict]) -> None:
    """Grava as linhas do log num arquivo CSV (com cabecalho)."""
    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=COLUNAS_LOG)
        escritor.writeheader()
        escritor.writerows(linhas)


def salvar_referencia(caminho: str, marcas: dict[int, tuple[float, float]]) -> None:
    """Grava a referencia manual: uma linha (frame, x, y) por quadro marcado."""
    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["frame", "x", "y"])
        for quadro in sorted(marcas):
            x, y = marcas[quadro]
            escritor.writerow([quadro, x, y])


def ler_referencia(caminho: str) -> dict[int, tuple[float, float]]:
    """Le a referencia manual gravada por salvar_referencia: {frame: (x, y)}."""
    marcas = {}
    with open(caminho, newline="", encoding="utf-8") as arquivo:
        for linha in csv.DictReader(arquivo):
            marcas[int(linha["frame"])] = (float(linha["x"]), float(linha["y"]))
    return marcas
