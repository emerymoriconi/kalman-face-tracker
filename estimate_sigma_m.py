"""Calcula Sigma_m a partir de um video com a cabeca parada.

Roda o detector em cada quadro do video e usa a variancia das posicoes
cruas (cx, cy) detectadas como estimativa de Sigma_m = diag(sigma2_x, sigma2_y).
Isso e valido porque, com a cabeca parada, toda a variacao do centro
detectado vem do ruido do proprio detector -- exatamente o que Sigma_m
deve representar.

Uso:
    python estimate_sigma_m.py videos/parado.mp4
"""

import argparse

import cv2
import numpy as np

from src.detector import FaceDetector


def estimar_sigma_m(caminho_video: str) -> np.ndarray:
    detector = FaceDetector()
    captura = cv2.VideoCapture(caminho_video)
    if not captura.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir o video {caminho_video}")

    centros = []
    while True:
        ok, quadro = captura.read()
        if not ok:
            break
        caixas = detector.detect(quadro)
        if len(caixas) > 0:
            # com a cabeca parada e um so rosto, pega a maior caixa detectada.
            maior = max(caixas, key=lambda c: c[2] * c[3])
            centros.append(detector.centro(maior))
    captura.release()

    if len(centros) < 2:
        raise RuntimeError("Poucas deteccoes no video para estimar Sigma_m.")

    centros = np.array(centros)
    variancias = centros.var(axis=0, ddof=1)
    return np.diag(variancias)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="caminho do video com a cabeca parada")
    args = parser.parse_args()

    Sigma_m = estimar_sigma_m(args.video)
    print("Sigma_m estimado:")
    print(Sigma_m)
    print(f"\nsigma_x = {np.sqrt(Sigma_m[0, 0]):.3f} px, sigma_y = {np.sqrt(Sigma_m[1, 1]):.3f} px")


if __name__ == "__main__":
    main()
