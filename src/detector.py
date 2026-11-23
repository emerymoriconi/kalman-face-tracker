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
    escala -- o quadro e reduzido por este fator antes da deteccao, e as
    caixas sao ampliadas de volta. Com 0.5 o detector ficou ~4x mais rapido
    (16 -> 59 deteccoes/s em 640x480) perdendo ~2% das deteccoes. Como o
    min_size vale na imagem reduzida, com 0.5 o menor rosto e 60x60 px.
    """

    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=(30, 30), caminho_cascade=None,
                 escala=0.5):
        caminho_cascade = str(caminho_cascade or CAMINHO_CASCADE_PADRAO)
        self.cascade = cv2.CascadeClassifier(caminho_cascade)
        if self.cascade.empty():
            raise RuntimeError(f"Nao foi possivel carregar o cascade em {caminho_cascade}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.escala = escala

    def detect(self, frame):
        """Retorna uma lista de caixas (x, y, w, h) detectadas no quadro.

        O cascade trabalha em escala de cinza; convertemos se necessario.
        As caixas voltam nas coordenadas do quadro original.
        """
        if frame.ndim == 3:
            cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            cinza = frame
        if self.escala != 1.0:
            cinza = cv2.resize(cinza, None, fx=self.escala, fy=self.escala)

        caixas = self.cascade.detectMultiScale(
            cinza,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
        )
        return [tuple(int(round(v / self.escala)) for v in caixa) for caixa in caixas]

    @staticmethod
    def centro(caixa):
        """Converte uma caixa (x, y, w, h) no centro (cx, cy)."""
        x, y, w, h = caixa
        return (x + w / 2.0, y + h / 2.0)
