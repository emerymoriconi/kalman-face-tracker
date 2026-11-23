"""Testes das contas geometricas da visualizacao (elipse do gate e recorte)."""

import numpy as np

from src.tracker import FaceTracker
from src.viz import elipse_do_gate, janela_de_recorte, montar_tela


def test_elipse_diagonal_tem_semi_eixos_sqrt_9_21_vezes_variancia():
    S = np.diag([16.0, 4.0])
    centro, (a, b), angulo = elipse_do_gate(np.array([100.0, 50.0, 0, 0]), S)
    assert np.allclose(centro, [100, 50])
    assert np.isclose(a, np.sqrt(9.21 * 16)) and np.isclose(b, np.sqrt(9.21 * 4))
    assert np.isclose(abs(angulo) % 180, 0)  # eixo maior na horizontal


def test_borda_da_elipse_tem_d2_igual_ao_limiar():
    # S inclinada: pontos da borda devem ter d² = yᵀ S⁻¹ y = 9.21
    S = np.array([[20.0, 8.0], [8.0, 10.0]])
    centro, (a, b), angulo = elipse_do_gate(np.zeros(4), S)
    t = np.radians(angulo)
    eixo_maior = np.array([np.cos(t), np.sin(t)])
    eixo_menor = np.array([-np.sin(t), np.cos(t)])
    for y in (a * eixo_maior, b * eixo_menor):
        assert np.isclose(y @ np.linalg.inv(S) @ y, 9.21)


def test_recorte_centrado_e_empurrado_para_dentro():
    # zoom 1.5 em 640x480 -> janela 426x320
    assert janela_de_recorte((320, 240), 640, 480) == (107, 80, 426, 320)
    assert janela_de_recorte((0, 0), 640, 480) == (0, 0, 426, 320)        # canto superior esquerdo
    assert janela_de_recorte((5000, 5000), 640, 480) == (214, 160, 426, 320)  # predicao fora da imagem


def test_montar_tela_lado_a_lado_em_todos_os_estados():
    quadro = np.zeros((480, 640, 3), np.uint8)
    rast = FaceTracker(np.diag([25.0, 25.0]), max_miss=1)
    caixa = (270, 190, 100, 100)
    for caixas in ([], [caixa], [caixa], [], [], []):  # sem_trilha, rastreando, no_escuro, descarte
        r = rast.passo(caixas)
        tela = montar_tela(quadro, caixas, r, [(320, 240), (321, 241)], 1, 20.0, 100.0)
        assert tela.shape == (480, 1280, 3)


def test_tamanho_e_o_da_ultima_caixa_aceita():
    rast = FaceTracker(np.diag([25.0, 25.0]))
    assert rast.passo([(100, 100, 80, 90)])["tamanho"] == (80, 90)
    assert rast.passo([])["tamanho"] == (80, 90)  # no escuro: mantem o ultimo tamanho
