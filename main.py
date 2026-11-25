"""Programa principal: rastreia o rosto na webcam ou num video gravado.

Exemplos:
    python main.py --source 1                      (webcam USB)
    python main.py --source videos/movimento.mp4   (video gravado)
    python main.py --source videos/oclusao.mp4 --q 1 --save results/oclusao_q1.mp4
    python main.py --source videos/movimento.mp4 --no-display --log results/movimento.csv

A janela mostra, lado a lado, o quadro com as sobreposicoes (esquerda) e o
recorte de enquadramento automatico (direita). Tecla q fecha.
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np

from src.detector import FaceDetector
from src.io_utils import abrir_fonte, abrir_gravador, fps_da_fonte, linha_do_log, salvar_log
from src.tracker import SEM_TRILHA, FaceTracker
from src.viz import montar_tela

# Sigma_m medido com estimate_sigma_m.py em videos/parado.mp4 (373 quadros,
# cabeca parada): var(cx) = 5.68 px^2 (sigma 2.4 px), var(cy) = 1.25 px^2 (sigma 1.1 px).
SIGMA_M_PADRAO = (5.68, 1.25)


def ler_argumentos() -> argparse.Namespace:
    """Define e le os argumentos da linha de comando."""
    p = argparse.ArgumentParser(description="Rastreamento de rosto com filtro de Kalman.")
    p.add_argument("--source", default="0", help="indice da webcam (ex.: 1) ou caminho de um video")
    # q = 30: menor q que acompanhou o movimento.mp4 sem rejeitar nenhuma deteccao
    # verdadeira (ver varredura em results/varredura_q.png).
    p.add_argument("--q", type=float, default=30.0, help="intensidade do ruido de processo (Sigma_d)")
    p.add_argument("--max-miss", type=int, default=30, help="quadros tolerados sem medicao")
    p.add_argument("--sigma-m", type=float, nargs=2, default=SIGMA_M_PADRAO,
                   metavar=("VAR_X", "VAR_Y"), help="variancias do ruido de medicao (px^2)")
    p.add_argument("--escala-deteccao", type=float, default=0.5,
                   help="reduz o quadro por este fator antes do detector (1 = resolucao cheia)")
    p.add_argument("--trajetoria", type=int, default=40, help="quantos pontos da trajetoria desenhar")
    p.add_argument("--save", default=None, help="grava o video de saida (lado a lado) neste arquivo")
    p.add_argument("--log", default=None, help="grava o log CSV (uma linha por quadro) neste arquivo")
    p.add_argument("--no-display", action="store_true", help="nao abre janela (so processa)")
    return p.parse_args()


def main() -> None:
    args = ler_argumentos()
    captura = abrir_fonte(args.source)
    detector = FaceDetector(escala=args.escala_deteccao)
    rastreador = FaceTracker(np.diag(args.sigma_m), q=args.q, max_miss=args.max_miss)
    trajetoria = deque(maxlen=args.trajetoria)  # ultimos N pontos da estimativa
    gravador = None
    linhas_log = []  # uma linha por quadro, gravada no CSV ao final

    n_quadros = 0
    fps = 0.0
    contagem = {"sem_trilha": 0, "rastreando": 0, "no_escuro": 0}
    inicio_total = anterior = time.perf_counter()

    while True:
        ok, quadro = captura.read()
        if not ok:
            break  # fim do video (ou camera desconectada)

        caixas = detector.detect(quadro)
        resultado = rastreador.passo(caixas)
        contagem[resultado["estado"]] += 1
        if args.log:
            t = time.perf_counter() - inicio_total
            linhas_log.append(linha_do_log(n_quadros, t, len(caixas), resultado, fps))
        n_quadros += 1

        # Trajetoria: zera quando a trilha e descartada, para nao ligar duas trilhas diferentes.
        if resultado["estado"] == SEM_TRILHA:
            trajetoria.clear()
        if resultado["mu"] is not None:
            trajetoria.append(resultado["mu"][:2])

        if not args.no_display or args.save:
            tela = montar_tela(quadro, caixas, resultado, list(trajetoria), args.max_miss, fps, args.q)
            if args.save:
                if gravador is None:
                    altura, largura = tela.shape[:2]
                    gravador = abrir_gravador(args.save, fps_da_fonte(captura), largura, altura)
                gravador.write(tela)
            if not args.no_display:
                cv2.imshow("Rastreamento com Kalman (q para sair)", tela)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        # FPS do laco inteiro (deteccao + filtro + desenho), suavizado por media
        # movel exponencial para o numero nao "pular" na tela.
        agora = time.perf_counter()
        fps_inst = 1.0 / max(agora - anterior, 1e-6)
        fps = fps_inst if n_quadros == 1 else 0.9 * fps + 0.1 * fps_inst
        anterior = agora

    captura.release()
    if gravador is not None:
        gravador.release()
        print(f"Video de saida salvo em {args.save}")
    cv2.destroyAllWindows()
    if args.log:
        salvar_log(args.log, linhas_log)
        print(f"Log CSV salvo em {args.log}")

    duracao = time.perf_counter() - inicio_total
    print(f"Quadros processados: {n_quadros}  ({n_quadros / max(duracao, 1e-6):.1f} FPS medio)")
    print("Quadros por estado:", contagem)


if __name__ == "__main__":
    main()
