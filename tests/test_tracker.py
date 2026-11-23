"""Testes do rastreador: gating (Mahalanobis), escolha da medicao, misses e reinicializacao."""

import numpy as np

from src.tracker import (
    NO_ESCURO,
    RASTREANDO,
    SEM_TRILHA,
    FaceTracker,
    distancia_mahalanobis2,
    escolher_medicao,
)

SIGMA_M = np.diag([25.0, 25.0])


def caixa_centrada(cx, cy, lado=100):
    """Caixa (x, y, w, h) quadrada com centro em (cx, cy)."""
    return (int(cx - lado / 2), int(cy - lado / 2), lado, lado)


def test_mahalanobis_confere_com_conta_manual():
    M = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    mu_pred = np.array([100.0, 100.0, 0, 0])
    S = np.diag([4.0, 9.0])
    # y = (2, 3) -> d² = 2²/4 + 3²/9 = 1 + 1 = 2
    assert np.isclose(distancia_mahalanobis2((102.0, 103.0), M, mu_pred, S), 2.0)


def test_escolhe_menor_d2_e_aplica_gate():
    M = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    mu_pred = np.array([100.0, 100.0, 0, 0])
    S = np.diag([25.0, 25.0])

    # longe (d²=64), perto (d²=0.08), medio (d²=4)
    indice, d2, aceita = escolher_medicao([(140, 100), (101, 101), (110, 100)], M, mu_pred, S)
    assert indice == 1 and aceita and np.isclose(d2, 0.08)

    # so o longe: e o "melhor", mas fica fora do gate
    indice, d2, aceita = escolher_medicao([(140, 100)], M, mu_pred, S)
    assert indice == 0 and not aceita and d2 > 9.21

    assert escolher_medicao([], M, mu_pred, S) == (None, None, False)


def test_inicia_na_maior_caixa():
    rast = FaceTracker(SIGMA_M)
    r = rast.passo([caixa_centrada(50, 50, lado=40), caixa_centrada(300, 200, lado=120)])
    assert r["estado"] == RASTREANDO
    assert np.allclose(r["mu"], [300, 200, 0, 0])


def test_sem_deteccao_e_sem_trilha():
    rast = FaceTracker(SIGMA_M)
    r = rast.passo([])
    assert r["estado"] == SEM_TRILHA and r["mu"] is None


def test_rejeita_medicao_fora_do_gate():
    rast = FaceTracker(SIGMA_M, q=1.0)
    rast.passo([caixa_centrada(300, 200)])
    r = rast.passo([caixa_centrada(500, 200)])  # salto de 200 px: impossivel pelo modelo
    assert r["estado"] == NO_ESCURO and not r["aceita"] and r["d2"] > 9.21
    assert np.allclose(r["mu"], r["mu_pred"])  # sem correcao: mu = mu⁻


def test_segue_rosto_em_movimento():
    rast = FaceTracker(SIGMA_M, q=1.0)
    for t in range(40):
        r = rast.passo([caixa_centrada(100 + 3 * t, 200)])
        assert r["estado"] == RASTREANDO
    assert abs(r["mu"][2] - 3.0) < 0.5  # velocidade estimada ~3 px/quadro


def test_oclusao_prediz_e_descarta_apos_max_miss():
    max_miss = 5
    rast = FaceTracker(SIGMA_M, q=1.0, max_miss=max_miss)
    for t in range(20):
        rast.passo([caixa_centrada(100 + 3 * t, 200)])

    # Durante max_miss quadros sem deteccao, so predicao; o rosto "continua andando"
    x_antes = rast.kf.mu[0]
    for k in range(1, max_miss + 1):
        r = rast.passo([])
        assert r["estado"] == NO_ESCURO and r["misses"] == k
    assert r["mu"][0] > x_antes + 10

    # Uma falha a mais: trilha descartada
    r = rast.passo([])
    assert r["estado"] == SEM_TRILHA and r["mu"] is None

    # Proxima deteccao (em qualquer lugar) reinicializa a trilha
    r = rast.passo([caixa_centrada(500, 400)])
    assert r["estado"] == RASTREANDO
    assert np.allclose(r["mu"], [500, 400, 0, 0])


def test_recupera_apos_oclusao_curta():
    rast = FaceTracker(SIGMA_M, q=1.0, max_miss=30)
    for t in range(20):
        rast.passo([caixa_centrada(100 + 3 * t, 200)])
    for t in range(20, 30):  # 10 quadros ocluidos
        rast.passo([])
    r = rast.passo([caixa_centrada(100 + 3 * 30, 200)])  # rosto reaparece onde deveria
    assert r["aceita"] and r["misses"] == 0
