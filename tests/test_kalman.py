"""Testes do filtro de Kalman (predict/correct) e das matrizes do modelo."""

import numpy as np

from src.kalman import KalmanFilter, montar_D, montar_M, montar_Sigma_d


def test_init_define_mu_e_sigma():
    M = montar_M()
    Sigma_m = np.diag([4.0, 9.0])
    kf = KalmanFilter(montar_D(), M, montar_Sigma_d(1.0), Sigma_m)

    kf.init(z=(100.0, 50.0))

    assert np.allclose(kf.mu, [100.0, 50.0, 0.0, 0.0])
    assert np.allclose(kf.Sigma, np.diag([4.0, 9.0, 1000.0, 1000.0]))


def test_predict_move_com_velocidade_constante():
    # Sigma_d = 0 isola o efeito da matriz D (sem incerteza extra somada).
    kf = KalmanFilter(montar_D(), montar_M(), np.zeros((4, 4)), np.eye(2))
    kf.mu = np.array([0.0, 0.0, 1.0, 2.0])
    kf.Sigma = np.eye(4)

    mu_pred, Sigma_pred = kf.predict()

    assert np.allclose(mu_pred, [1.0, 2.0, 1.0, 2.0])
    assert np.allclose(Sigma_pred, kf.D @ np.eye(4) @ kf.D.T)


def test_predict_soma_ruido_de_processo():
    Sigma_d = montar_Sigma_d(2.0)
    kf = KalmanFilter(montar_D(), montar_M(), Sigma_d, np.eye(2))
    kf.mu = np.zeros(4)
    kf.Sigma = np.zeros((4, 4))

    _, Sigma_pred = kf.predict()

    assert np.allclose(Sigma_pred, Sigma_d)


def test_correct_sem_erro_mantem_mu():
    # Se a medicao coincide exatamente com a predicao, a correcao nao
    # desloca a estimativa (inovacao y = 0).
    kf = KalmanFilter(montar_D(), montar_M(), montar_Sigma_d(1.0), np.diag([1.0, 1.0]))
    kf.init(z=(10.0, 20.0))
    kf.predict()
    z = kf.M @ kf.mu  # medicao igual a predicao

    mu, _ = kf.correct(z)

    assert np.allclose(mu, kf.mu)


def test_correct_puxa_em_direcao_a_medicao():
    kf = KalmanFilter(montar_D(), montar_M(), montar_Sigma_d(1.0), np.diag([1.0, 1.0]))
    kf.init(z=(0.0, 0.0))
    kf.predict()
    mu_pred = kf.mu.copy()

    mu, _ = kf.correct((10.0, 10.0))

    # a estimativa corrigida fica entre a predicao e a medicao.
    assert mu_pred[0] < mu[0] < 10.0
    assert mu_pred[1] < mu[1] < 10.0


def test_sigma_diminui_apos_correcao():
    # Incorporar uma medicao nunca aumenta a incerteza sobre a posicao.
    kf = KalmanFilter(montar_D(), montar_M(), montar_Sigma_d(1.0), np.diag([1.0, 1.0]))
    kf.init(z=(0.0, 0.0))
    kf.predict()
    var_pred = np.diag(kf.Sigma)[:2].copy()

    kf.correct((1.0, -1.0))
    var_corrigida = np.diag(kf.Sigma)[:2]

    assert np.all(var_corrigida < var_pred)


def test_convergencia_em_trajetoria_linear_com_ruido():
    # Rastreia um ponto com velocidade real conhecida e medicoes ruidosas;
    # o erro final deve ser bem menor que o ruido bruto da medicao.
    rng = np.random.default_rng(0)
    vx_real, vy_real = 2.0, -1.0
    sigma_m = 5.0

    kf = KalmanFilter(
        montar_D(), montar_M(), montar_Sigma_d(0.1), np.diag([sigma_m ** 2, sigma_m ** 2])
    )

    pos_real = np.array([0.0, 0.0])
    z0 = pos_real + rng.normal(scale=sigma_m, size=2)
    kf.init(z0)

    erros = []
    for _ in range(100):
        pos_real = pos_real + [vx_real, vy_real]
        kf.predict()
        z = pos_real + rng.normal(scale=sigma_m, size=2)
        kf.correct(z)
        erros.append(np.linalg.norm(kf.mu[:2] - pos_real))

    erro_medio_final = np.mean(erros[-20:])
    assert erro_medio_final < sigma_m  # filtrado e mais preciso que o ruido bruto


def test_formatos_das_matrizes_do_modelo():
    assert montar_D().shape == (4, 4)
    assert montar_M().shape == (2, 4)
    assert montar_Sigma_d(1.0).shape == (4, 4)


def test_sigma_d_e_simetrica_e_cresce_com_q():
    Sigma_d_pequeno = montar_Sigma_d(0.01)
    Sigma_d_grande = montar_Sigma_d(100.0)

    assert np.allclose(Sigma_d_pequeno, Sigma_d_pequeno.T)
    assert np.all(np.diag(Sigma_d_grande) >= np.diag(Sigma_d_pequeno))
