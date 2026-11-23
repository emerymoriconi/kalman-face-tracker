"""Programa principal: rastreia o rosto na webcam ou num video gravado.

Exemplos:
    python main.py --source 0                      (webcam)
    python main.py --source videos/movimento.mp4   (video gravado)
    python main.py --source videos/oclusao.mp4 --q 0.01 --max-miss 30 --no-display

Fase 3: desenho ainda minimo (so para conferir o rastreador). A visualizacao
completa (trajetoria, elipse do gate, recorte automatico) vem na Fase 4.
"""

import argparse
import time

import cv2
import numpy as np

from src.detector import FaceDetector
from src.io_utils import abrir_fonte
from src.tracker import NO_ESCURO, FaceTracker

# Cores BGR da aula
AZUL = (255, 0, 0)        # medicao
VERMELHO = (0, 0, 255)    # predicao mu⁻
LARANJA = (0, 165, 255)   # estimativa corrigida mu

# Sigma_m provisorio (desvio de ~5 px em cada eixo). Deve ser substituido pelo
# valor medido com estimate_sigma_m.py no video parado.mp4.
SIGMA_M_PADRAO = (25.0, 25.0)


def ler_argumentos() -> argparse.Namespace:
    """Define e le os argumentos da linha de comando."""
    p = argparse.ArgumentParser(description="Rastreamento de rosto com filtro de Kalman.")
    p.add_argument("--source", default="0", help="indice da webcam (ex.: 0) ou caminho de um video")
    p.add_argument("--q", type=float, default=100.0, help="intensidade do ruido de processo (Sigma_d)")
    p.add_argument("--max-miss", type=int, default=30, help="quadros tolerados sem medicao")
    p.add_argument("--sigma-m", type=float, nargs=2, default=SIGMA_M_PADRAO,
                   metavar=("VAR_X", "VAR_Y"), help="variancias do ruido de medicao (px^2)")
    p.add_argument("--no-display", action="store_true", help="nao abre janela (so processa)")
    return p.parse_args()


def desenhar(quadro: np.ndarray, r: dict, max_miss: int, fps: float) -> None:
    """Desenho minimo: medicao, predicao, estimativa, estado e FPS."""
    if r["caixa"] is not None:
        x, y, w, h = r["caixa"]
        cv2.rectangle(quadro, (x, y), (x + w, y + h), AZUL, 2)
    if r["mu_pred"] is not None:
        cv2.circle(quadro, (int(r["mu_pred"][0]), int(r["mu_pred"][1])), 5, VERMELHO, -1)
    if r["mu"] is not None:
        cv2.circle(quadro, (int(r["mu"][0]), int(r["mu"][1])), 5, LARANJA, -1)

    texto = r["estado"]
    if r["estado"] == NO_ESCURO:
        texto = f"SEM MEDICAO ({r['misses']}/{max_miss})"
    cv2.putText(quadro, texto, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(quadro, f"FPS: {fps:.1f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def main() -> None:
    args = ler_argumentos()
    captura = abrir_fonte(args.source)
    detector = FaceDetector()
    rastreador = FaceTracker(np.diag(args.sigma_m), q=args.q, max_miss=args.max_miss)

    n_quadros = 0
    fps = 0.0
    contagem = {"sem_trilha": 0, "rastreando": 0, "no_escuro": 0}
    inicio_total = time.perf_counter()

    while True:
        inicio = time.perf_counter()
        ok, quadro = captura.read()
        if not ok:
            break  # fim do video (ou camera desconectada)

        caixas = detector.detect(quadro)
        resultado = rastreador.passo(caixas)
        contagem[resultado["estado"]] += 1
        n_quadros += 1

        # FPS suavizado (media movel exponencial) para o numero nao "pular"
        fps_inst = 1.0 / max(time.perf_counter() - inicio, 1e-6)
        fps = fps_inst if n_quadros == 1 else 0.9 * fps + 0.1 * fps_inst

        if not args.no_display:
            desenhar(quadro, resultado, args.max_miss, fps)
            cv2.imshow("Rastreamento (q para sair)", quadro)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    captura.release()
    cv2.destroyAllWindows()

    duracao = time.perf_counter() - inicio_total
    print(f"Quadros processados: {n_quadros}  ({n_quadros / max(duracao, 1e-6):.1f} FPS medio)")
    print("Quadros por estado:", contagem)


if __name__ == "__main__":
    main()
