"""Detector de rosto baseado no Haar cascade do OpenCV."""

from pathlib import Path

import cv2

# O arquivo do cascade fica dentro do repo (copiado de cv2.data.haarcascades)
# em vez de ser lido do caminho de instalacao do OpenCV: em alguns sistemas
# Windows, se o caminho de instalacao passar por uma pasta de usuario com
# acento, o cv2.CascadeClassifier falha ao abrir o arquivo.
CAMINHO_CASCADE_PADRAO = Path(__file__).resolve().parent / "data" / "haarcascade_frontalface_default.xml"


class FaceDetector:
    """Encontra rostos num quadro usando cv2.CascadeClassifier.

    scale_factor, min_neighbors, min_size -- parametros do
    detectMultiScale; ajustaveis se o detector estiver perdendo ou
    "alucinando" rostos.
    """

    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=(30, 30), caminho_cascade=None):
        caminho_cascade = str(caminho_cascade or CAMINHO_CASCADE_PADRAO)
        self.cascade = cv2.CascadeClassifier(caminho_cascade)
        if self.cascade.empty():
            raise RuntimeError(f"Nao foi possivel carregar o cascade em {caminho_cascade}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, frame):
        """Retorna uma lista de caixas (x, y, w, h) detectadas no quadro.

        O cascade trabalha em escala de cinza; convertemos se necessario.
        """
        if frame.ndim == 3:
            cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            cinza = frame

        caixas = self.cascade.detectMultiScale(
            cinza,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        return [tuple(int(v) for v in caixa) for caixa in caixas]

    @staticmethod
    def centro(caixa):
        """Converte uma caixa (x, y, w, h) no centro (cx, cy)."""
        x, y, w, h = caixa
        return (x + w / 2.0, y + h / 2.0)
