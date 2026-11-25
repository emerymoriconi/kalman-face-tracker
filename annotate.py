"""Marcacao manual do centro do rosto: gera a "referencia marcada a mao".

Mostra um quadro a cada `--passo` quadros do video. Em cada um, clique no centro
do rosto. Se o rosto estiver atras da mao, clique onde voce acha que o centro
esta (e justamente ai que medimos o erro da predicao durante a oclusao).

Teclas:
    clique esquerdo -> marca o centro e vai para o proximo quadro
    n ou espaco     -> pula o quadro sem marcar (rosto fora da imagem / duvida)
    b               -> volta um quadro (para corrigir uma marcacao)
    q ou Esc        -> salva e sai (pode continuar depois: as marcas sao recarregadas)

Uso:
    python annotate.py videos/movimento.mp4            (gera videos/movimento_ref.csv)
    python annotate.py videos/oclusao.mp4 --passo 10
"""

import argparse
from pathlib import Path

import cv2

from src.io_utils import abrir_fonte, ler_referencia, salvar_referencia

NOME_JANELA = "Marque o centro do rosto (n = pular, b = voltar, q = salvar e sair)"


def quadros_a_anotar(total: int, passo: int) -> list[int]:
    """Indices dos quadros a marcar: 0, passo, 2*passo, ... (menores que total)."""
    return list(range(0, total, passo))


def ler_quadros(caminho_video: str, indices: list[int]) -> dict:
    """Le o video do inicio ao fim e guarda so os quadros pedidos.

    Lemos em sequencia (em vez de "pular" para o quadro) para que o numero do
    quadro seja exatamente o mesmo contado pelo main.py e pelo experiments.py.
    """
    captura = abrir_fonte(caminho_video)
    desejados = set(indices)
    quadros = {}
    i = 0
    while True:
        ok, quadro = captura.read()
        if not ok:
            break
        if i in desejados:
            quadros[i] = quadro
        i += 1
    captura.release()
    return quadros


def desenhar(quadro, indice: int, posicao: int, total: int, marca) -> "cv2.Mat":
    """Copia do quadro com o numero, o progresso e a marca atual (se houver)."""
    tela = quadro.copy()
    texto = f"quadro {indice}   ({posicao + 1}/{total})"
    cv2.putText(tela, texto, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(tela, texto, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if marca is not None:
        centro = (int(round(marca[0])), int(round(marca[1])))
        cv2.drawMarker(tela, centro, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    return tela


def anotar(caminho_video: str, caminho_saida: str, passo: int) -> None:
    """Laco principal da marcacao (mostra quadros e registra os cliques)."""
    captura = abrir_fonte(caminho_video)
    total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
    captura.release()

    indices = quadros_a_anotar(total, passo)
    quadros = ler_quadros(caminho_video, indices)
    indices = [i for i in indices if i in quadros]  # o video pode ter menos quadros que o informado

    marcas = ler_referencia(caminho_saida) if Path(caminho_saida).exists() else {}
    # Comeca no primeiro quadro ainda nao marcado (permite continuar depois).
    posicao = next((k for k, i in enumerate(indices) if i not in marcas), 0)

    clique = []  # o callback do mouse guarda aqui o (x, y) clicado

    def ao_clicar(evento, x, y, flags, parametro):
        """Chamada pelo OpenCV a cada evento do mouse na janela."""
        if evento == cv2.EVENT_LBUTTONDOWN:
            clique.append((x, y))

    cv2.namedWindow(NOME_JANELA)
    cv2.setMouseCallback(NOME_JANELA, ao_clicar)

    while 0 <= posicao < len(indices):
        indice = indices[posicao]
        cv2.imshow(NOME_JANELA, desenhar(quadros[indice], indice, posicao, len(indices),
                                         marcas.get(indice)))
        tecla = cv2.waitKey(30) & 0xFF

        if clique:
            marcas[indice] = (float(clique[-1][0]), float(clique[-1][1]))
            clique.clear()
            posicao += 1
        elif tecla in (ord("n"), ord(" ")):
            posicao += 1
        elif tecla == ord("b"):
            posicao = max(posicao - 1, 0)
        elif tecla in (ord("q"), 27):  # 27 = Esc
            break

    cv2.destroyAllWindows()
    salvar_referencia(caminho_saida, marcas)
    print(f"{len(marcas)} quadros marcados, salvos em {caminho_saida}")


def main() -> None:
    p = argparse.ArgumentParser(description="Marcacao manual do centro do rosto.")
    p.add_argument("video", help="video a marcar, ex.: videos/movimento.mp4")
    p.add_argument("--passo", type=int, default=10, help="marcar um quadro a cada N (padrao 10)")
    p.add_argument("--saida", default=None, help="CSV de saida (padrao: <video>_ref.csv)")
    args = p.parse_args()

    saida = args.saida or str(Path(args.video).with_name(Path(args.video).stem + "_ref.csv"))
    anotar(args.video, saida, args.passo)


if __name__ == "__main__":
    main()
