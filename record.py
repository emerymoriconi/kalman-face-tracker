"""Grava videos 640x480 da webcam para videos/.

Uso:
    python record.py nome_do_video.mp4 [--duracao SEGUNDOS] [--camera INDICE]

Pressione 'q' para parar a gravacao antes do tempo definido. Sem --duracao,
grava indefinidamente ate 'q' ser pressionado.
"""

import argparse
import time
from pathlib import Path

import cv2

LARGURA, ALTURA = 640, 480
PASTA_VIDEOS = Path(__file__).resolve().parent / "videos"


def gravar(nome_arquivo: str, duracao_s: float | None, indice_camera: int) -> None:
    PASTA_VIDEOS.mkdir(exist_ok=True)
    caminho_saida = PASTA_VIDEOS / nome_arquivo

    captura = cv2.VideoCapture(indice_camera)
    captura.set(cv2.CAP_PROP_FRAME_WIDTH, LARGURA)
    captura.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTURA)
    if not captura.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir a camera {indice_camera}")

    fps = captura.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    gravador = cv2.VideoWriter(str(caminho_saida), fourcc, fps, (LARGURA, ALTURA))

    print(f"Gravando em {caminho_saida} (pressione 'q' para parar)...")
    inicio = time.time()
    try:
        while True:
            ok, quadro = captura.read()
            if not ok:
                break
            quadro = cv2.resize(quadro, (LARGURA, ALTURA))
            gravador.write(quadro)
            cv2.imshow("Gravando - pressione q para parar", quadro)

            tempo_esgotado = duracao_s is not None and (time.time() - inicio) >= duracao_s
            if tempo_esgotado or (cv2.waitKey(1) & 0xFF == ord("q")):
                break
    finally:
        captura.release()
        gravador.release()
        cv2.destroyAllWindows()

    print(f"Video salvo: {caminho_saida}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nome_arquivo", help="nome do arquivo de saida, ex.: parado.mp4")
    parser.add_argument(
        "--duracao", type=float, default=None, help="duracao em segundos (padrao: ate apertar q)"
    )
    parser.add_argument("--camera", type=int, default=0, help="indice da camera (padrao: 0)")
    args = parser.parse_args()

    gravar(args.nome_arquivo, args.duracao, args.camera)


if __name__ == "__main__":
    main()
