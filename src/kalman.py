"""Filtro de Kalman implementado a mao (modelo de velocidade constante).

Estado: mu = [px, py, vx, vy]^T. Medicao: z = [cx, cy]^T (so a posicao).
"""

import numpy as np


class KalmanFilter:
    """Filtro de Kalman linear para o estado mu = [px, py, vx, vy]^T.

    D       -- matriz de transicao (4x4)
    M       -- matriz de medicao (2x4)
    Sigma_d -- covariancia do ruido de processo (4x4)
    Sigma_m -- covariancia do ruido de medicao (2x2)
    """

    def __init__(self, D, M, Sigma_d, Sigma_m):
        self.D = np.asarray(D, dtype=float)
        self.M = np.asarray(M, dtype=float)
        self.Sigma_d = np.asarray(Sigma_d, dtype=float)
        self.Sigma_m = np.asarray(Sigma_m, dtype=float)

        self.mu = None      # type: np.ndarray
        self.Sigma = None   # type: np.ndarray

    def init(self, z):
        """Inicializa a trilha a partir da primeira medicao z = [cx, cy].

        mu = [cx, cy, 0, 0]
        Sigma = diag(Sigma_m_x, Sigma_m_y, 1000, 1000)
        (velocidade inicial desconhecida -> variancia grande)
        """
        cx, cy = z
        self.mu = np.array([cx, cy, 0.0, 0.0])
        self.Sigma = np.diag([
            self.Sigma_m[0, 0],
            self.Sigma_m[1, 1],
            1000.0,
            1000.0,
        ])

    def predict(self):
        """Passo de predicao.

        mu_pred    = D @ mu
        Sigma_pred = D @ Sigma @ D^T + Sigma_d
        """
        self.mu = self.D @ self.mu
        self.Sigma = self.D @ self.Sigma @ self.D.T + self.Sigma_d
        return self.mu, self.Sigma

    def correct(self, z):
        """Passo de correcao com a medicao z = [cx, cy].

        y = z - M @ mu_pred                 (inovacao / residuo)
        S = M @ Sigma_pred @ M^T + Sigma_m   (covariancia da inovacao)
        K = Sigma_pred @ M^T @ inv(S)        (ganho de Kalman)
        mu    = mu_pred + K @ y
        Sigma = (I - K @ M) @ Sigma_pred

        Deve ser chamado depois de predict(). Se nao houver medicao no
        quadro, simplesmente nao chame correct(): mu/Sigma ficam iguais a
        mu_pred/Sigma_pred, que e exatamente o comportamento desejado
        quando o detector falha.
        """
        z = np.asarray(z, dtype=float)
        y = z - self.M @ self.mu
        S = self.M @ self.Sigma @ self.M.T + self.Sigma_m
        K = self.Sigma @ self.M.T @ np.linalg.inv(S)

        self.mu = self.mu + K @ y
        self.Sigma = (np.eye(len(self.mu)) - K @ self.M) @ self.Sigma
        return self.mu, self.Sigma


def montar_D(dt: float = 1.0) -> np.ndarray:
    """Matriz de transicao do modelo de velocidade constante."""
    return np.array([
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def montar_M() -> np.ndarray:
    """Matriz de medicao: so observamos a posicao (px, py)."""
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ])


def montar_Sigma_d(q: float, dt: float = 1.0) -> np.ndarray:
    """Ruido de processo por aceleracao aleatoria (white noise acceleration).

    Para cada eixo (x, y), o bloco (posicao, velocidade) e
        q * [[dt^4/4, dt^3/2],
             [dt^3/2, dt^2  ]]
    Como o estado e [px, py, vx, vy] (nao [px, vx, py, vy]), os blocos de
    x e y ficam espalhados: indices (0,2) para x e (1,3) para y.
    """
    Sigma_d = np.zeros((4, 4))
    bloco = q * np.array([
        [dt ** 4 / 4.0, dt ** 3 / 2.0],
        [dt ** 3 / 2.0, dt ** 2],
    ])
    for p, v in ((0, 2), (1, 3)):
        Sigma_d[p, p] = bloco[0, 0]
        Sigma_d[p, v] = bloco[0, 1]
        Sigma_d[v, p] = bloco[1, 0]
        Sigma_d[v, v] = bloco[1, 1]
    return Sigma_d
