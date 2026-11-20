"""Valida nosso filtro de Kalman comparando com cv2.KalmanFilter.

Roda os dois filtros (o nosso, em src/kalman.py, e o do OpenCV) sobre a
mesma sequencia sintetica de medicoes ruidosas e verifica, quadro a
quadro, que mu e Sigma coincidem (np.allclose). Isso prova que a nossa
implementacao esta matematicamente correta -- a lib externa so aparece
aqui, para validacao; o nucleo do trabalho continua sendo o nosso codigo.
"""

import numpy as np
import cv2

from src.kalman import KalmanFilter, montar_D, montar_M, montar_Sigma_d


def cria_filtro_cv2(D, M, Sigma_d, Sigma_m, mu0, Sigma0):
    kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
    kf.transitionMatrix = D.copy()
    kf.measurementMatrix = M.copy()
    kf.processNoiseCov = Sigma_d.copy()
    kf.measurementNoiseCov = Sigma_m.copy()
    kf.statePost = mu0.reshape(4, 1).copy()
    kf.errorCovPost = Sigma0.copy()
    return kf


def gera_medicoes(n_quadros, vx, vy, sigma_m, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.array([0.0, 0.0])
    medicoes = []
    for _ in range(n_quadros):
        pos = pos + [vx, vy]
        medicoes.append(pos + rng.normal(scale=sigma_m, size=2))
    return medicoes


def main():
    D = montar_D()
    M = montar_M()
    Sigma_d = montar_Sigma_d(q=1.0)
    Sigma_m = np.diag([4.0, 4.0])

    medicoes = gera_medicoes(n_quadros=60, vx=3.0, vy=-2.0, sigma_m=2.0)

    nosso = KalmanFilter(D, M, Sigma_d, Sigma_m)
    nosso.init(medicoes[0])

    cv2_kf = cria_filtro_cv2(D, M, Sigma_d, Sigma_m, nosso.mu.copy(), nosso.Sigma.copy())

    maior_diff_mu = 0.0
    maior_diff_sigma = 0.0

    for z in medicoes[1:]:
        nosso.predict()
        cv2_kf.predict()

        nosso.correct(z)
        cv2_kf.correct(np.array(z, dtype=np.float64).reshape(2, 1))

        mu_cv2 = cv2_kf.statePost.flatten()
        Sigma_cv2 = cv2_kf.errorCovPost

        assert np.allclose(nosso.mu, mu_cv2, atol=1e-8), (nosso.mu, mu_cv2)
        assert np.allclose(nosso.Sigma, Sigma_cv2, atol=1e-8), (nosso.Sigma, Sigma_cv2)

        maior_diff_mu = max(maior_diff_mu, np.max(np.abs(nosso.mu - mu_cv2)))
        maior_diff_sigma = max(maior_diff_sigma, np.max(np.abs(nosso.Sigma - Sigma_cv2)))

    print(f"OK: nosso filtro coincide com cv2.KalmanFilter em {len(medicoes) - 1} quadros.")
    print(f"Maior diferenca em mu:    {maior_diff_mu:.2e}")
    print(f"Maior diferenca em Sigma: {maior_diff_sigma:.2e}")


if __name__ == "__main__":
    main()
