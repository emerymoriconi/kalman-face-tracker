"""Desenho das sobreposicoes e recorte de enquadramento automatico.

Codigo de cores da aula (BGR do OpenCV):
  medicao              -> azul
  predicao mu⁻ e gate  -> vermelho
  estimativa mu        -> laranja
"""

import cv2
import numpy as np

from src.tracker import LIMIAR_GATE, NO_ESCURO, SEM_TRILHA

AZUL = (255, 0, 0)
VERMELHO = (0, 0, 255)
LARANJA = (0, 165, 255)
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)

# Zoom do recorte automatico: o recorte tem 1/ZOOM da largura e da altura do quadro.
ZOOM = 1.5


def ponto(p) -> tuple:
    """Converte (x, y) em inteiros para o OpenCV, limitando valores absurdos
    (a predicao pode "sair" da imagem quando o rastreador esta no escuro)."""
    return (int(np.clip(p[0], -10000, 10000)), int(np.clip(p[1], -10000, 10000)))


def elipse_do_gate(mu_pred: np.ndarray, S: np.ndarray, limiar: float = LIMIAR_GATE):
    """Calcula a elipse { z : (z - M mu⁻)ᵀ S⁻¹ (z - M mu⁻) < limiar }.

    Os autovetores de S dao a direcao dos eixos da elipse e os autovalores
    dao a variancia em cada direcao; o semi-eixo e sqrt(limiar * autovalor).
    Retorna (centro, (semi_eixo_maior, semi_eixo_menor), angulo_em_graus).
    """
    autovalores, autovetores = np.linalg.eigh(S)  # autovalores em ordem crescente
    v_maior = autovetores[:, 1]                    # direcao de maior incerteza
    angulo = np.degrees(np.arctan2(v_maior[1], v_maior[0]))
    eixos = (np.sqrt(limiar * autovalores[1]), np.sqrt(limiar * autovalores[0]))
    return mu_pred[:2], eixos, angulo


def retangulo_tracejado(img, canto1, canto2, cor, espessura=2, traco=10) -> None:
    """Desenha um retangulo tracejado (o OpenCV so desenha retangulo continuo)."""
    (x1, y1), (x2, y2) = canto1, canto2
    lados = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for (ax, ay), (bx, by) in lados:
        comprimento = max(abs(bx - ax), abs(by - ay))
        for inicio in range(0, comprimento, 2 * traco):
            fim = min(inicio + traco, comprimento)
            p = (ax + (bx - ax) * inicio // comprimento, ay + (by - ay) * inicio // comprimento)
            q = (ax + (bx - ax) * fim // comprimento, ay + (by - ay) * fim // comprimento)
            cv2.line(img, p, q, cor, espessura)


def texto(img, mensagem: str, posicao: tuple, cor=BRANCO, escala: float = 0.6) -> None:
    """Escreve texto com contorno preto, para ser legivel em qualquer fundo."""
    cv2.putText(img, mensagem, posicao, cv2.FONT_HERSHEY_SIMPLEX, escala, PRETO, 4)
    cv2.putText(img, mensagem, posicao, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, 2)


def desenhar_deteccoes(img, caixas, resultado: dict) -> None:
    """Medicoes em azul: a aceita pelo gate com traco grosso, as demais finas."""
    for caixa in caixas:
        x, y, w, h = caixa
        aceita = resultado["aceita"] and caixa == resultado["caixa"]
        cv2.rectangle(img, (x, y), (x + w, y + h), AZUL, 3 if aceita else 1)


def desenhar_gate(img, resultado: dict) -> None:
    """Predicao mu⁻ (ponto vermelho) e a elipse do gate (contorno vermelho)."""
    if resultado["mu_pred"] is None:
        return
    centro, eixos, angulo = elipse_do_gate(resultado["mu_pred"], resultado["S"])
    eixos = (int(min(eixos[0], 10000)), int(min(eixos[1], 10000)))
    cv2.ellipse(img, ponto(centro), eixos, angulo, 0, 360, VERMELHO, 1)
    cv2.circle(img, ponto(centro), 5, VERMELHO, -1)


def desenhar_estimativa(img, resultado: dict, trajetoria: list) -> None:
    """Trajetoria e estimativa mu em laranja; caixa tracejada quando no escuro."""
    if len(trajetoria) >= 2:
        pontos = np.array([ponto(p) for p in trajetoria], dtype=np.int32)
        cv2.polylines(img, [pontos], False, LARANJA, 2)

    if resultado["mu"] is None:
        return
    cx, cy = ponto(resultado["mu"])
    w, h = resultado["tamanho"]
    canto1, canto2 = (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2)
    if resultado["estado"] == NO_ESCURO:
        retangulo_tracejado(img, canto1, canto2, LARANJA)
    else:
        cv2.rectangle(img, canto1, canto2, LARANJA, 1)
    cv2.circle(img, (cx, cy), 5, LARANJA, -1)


def desenhar_textos(img, resultado: dict, max_miss: int, fps: float, q: float) -> None:
    """Estado do rastreador, FPS, q e uma legenda das cores."""
    if resultado["estado"] == NO_ESCURO:
        texto(img, f"SEM MEDICAO ({resultado['misses']}/{max_miss})", (10, 25), VERMELHO, 0.7)
    elif resultado["estado"] == SEM_TRILHA:
        texto(img, "SEM TRILHA", (10, 25), BRANCO, 0.7)
    else:
        texto(img, "RASTREANDO", (10, 25), LARANJA, 0.7)

    texto(img, f"FPS: {fps:.1f}   q = {q:g}", (10, 50))
    if resultado["d2"] is not None:
        texto(img, f"d2 = {resultado['d2']:.2f} (gate < {LIMIAR_GATE})", (10, 75))

    # Legenda: um traco grosso na cor + o nome em branco (azul puro em texto fica ilegivel).
    altura = img.shape[0]
    legenda = (("medicao", AZUL), ("predicao + gate", VERMELHO), ("estimativa", LARANJA))
    for i, (nome, cor) in enumerate(legenda):
        y = altura - 60 + 20 * i
        cv2.line(img, (10, y - 5), (35, y - 5), PRETO, 7)
        cv2.line(img, (10, y - 5), (35, y - 5), cor, 4)
        texto(img, nome, (42, y), BRANCO, 0.5)


def janela_de_recorte(centro, largura_img: int, altura_img: int, zoom: float = ZOOM):
    """Retangulo (x, y, w, h) do recorte, centrado na estimativa e sem sair da imagem."""
    w, h = int(largura_img / zoom), int(altura_img / zoom)
    x = int(round(centro[0] - w / 2))
    y = int(round(centro[1] - h / 2))
    # Empurra a janela para dentro da imagem se ela passar da borda.
    x = min(max(x, 0), largura_img - w)
    y = min(max(y, 0), altura_img - h)
    return x, y, w, h


def recorte_automatico(quadro: np.ndarray, resultado: dict) -> np.ndarray:
    """Enquadramento automatico: recorte que segue a estimativa filtrada mu.

    Como o centro e a estimativa do Kalman (e nao a deteccao crua), o recorte
    se move suavemente e continua seguindo o rosto durante uma oclusao curta.
    Sem trilha, mostramos o quadro inteiro.
    """
    altura, largura = quadro.shape[:2]
    if resultado["mu"] is None:
        return quadro.copy()
    x, y, w, h = janela_de_recorte(resultado["mu"], largura, altura)
    return cv2.resize(quadro[y:y + h, x:x + w], (largura, altura))


def montar_tela(quadro, caixas, resultado: dict, trajetoria: list,
                max_miss: int, fps: float, q: float) -> np.ndarray:
    """Monta a imagem final: quadro anotado (esquerda) + recorte automatico (direita)."""
    recorte = recorte_automatico(quadro, resultado)  # recorte do quadro limpo, sem desenhos
    anotado = quadro.copy()
    desenhar_deteccoes(anotado, caixas, resultado)
    desenhar_gate(anotado, resultado)
    desenhar_estimativa(anotado, resultado, trajetoria)
    desenhar_textos(anotado, resultado, max_miss, fps, q)
    texto(recorte, "ENQUADRAMENTO AUTOMATICO", (10, 25))
    return np.hstack([anotado, recorte])
