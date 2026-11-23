"""Rastreador de um rosto: junta o detector (medicoes) com o filtro de Kalman.

A cada quadro o FaceTracker:
  1. faz a predicao do filtro (mu_pred, Sigma_pred);
  2. calcula a regiao de busca (gate) a partir de S = M Sigma_pred M^T + Sigma_m;
  3. entre as caixas detectadas, escolhe a de menor distancia de Mahalanobis d^2
     que esteja dentro do gate (d^2 < 9.21);
  4. se achou, corrige o filtro com essa medicao; se nao achou, fica so com a
     predicao ("no escuro") e conta mais uma falha;
  5. passadas mais de max_miss falhas seguidas, descarta a trilha; ela e
     reinicializada na proxima deteccao.
"""

import numpy as np

from src.detector import FaceDetector
from src.kalman import KalmanFilter, montar_D, montar_M, montar_Sigma_d

# Limiar do gate: quantil 99% da qui-quadrado com 2 graus de liberdade.
# Se a medicao realmente veio do nosso rosto, d^2 < 9.21 em 99% das vezes.
LIMIAR_GATE = 9.21

# Valores possiveis do estado do rastreador (vao para o log CSV).
SEM_TRILHA = "sem_trilha"
RASTREANDO = "rastreando"
NO_ESCURO = "no_escuro"


def covariancia_inovacao(M: np.ndarray, Sigma_pred: np.ndarray, Sigma_m: np.ndarray) -> np.ndarray:
    """S = M Sigma_pred M^T + Sigma_m (incerteza sobre onde a medicao deve cair)."""
    return M @ Sigma_pred @ M.T + Sigma_m


def distancia_mahalanobis2(z, M: np.ndarray, mu_pred: np.ndarray, S: np.ndarray) -> float:
    """d^2 = y^T S^-1 y, com y = z - M mu_pred (inovacao)."""
    y = np.asarray(z, dtype=float) - M @ mu_pred  # y = z - M mu⁻
    return float(y @ np.linalg.inv(S) @ y)          # d² = yᵀ S⁻¹ y


def escolher_medicao(centros, M, mu_pred, S, limiar=LIMIAR_GATE):
    """Escolhe, entre varios centros detectados, o de menor d^2.

    Retorna (indice, d2, aceita):
      indice -- posicao em `centros` do candidato de menor d^2 (None se a lista
                estiver vazia);
      d2     -- a distancia desse candidato (None se a lista estiver vazia);
      aceita -- True se esse candidato caiu dentro do gate (d2 < limiar).
    """
    if not centros:
        return None, None, False

    distancias = [distancia_mahalanobis2(z, M, mu_pred, S) for z in centros]
    indice = int(np.argmin(distancias))
    d2 = distancias[indice]
    return indice, d2, d2 < limiar


def maior_caixa(caixas):
    """Indice da caixa de maior area (usada para iniciar a trilha)."""
    areas = [w * h for (_, _, w, h) in caixas]
    return int(np.argmax(areas))


class FaceTracker:
    """Rastreia um rosto usando o KalmanFilter e o gating de Mahalanobis.

    Sigma_m  -- covariancia do ruido de medicao (2x2)
    q        -- intensidade do ruido de processo (monta Sigma_d)
    max_miss -- quantos quadros seguidos sem medicao sao tolerados
    """

    def __init__(self, Sigma_m, q: float = 100.0, max_miss: int = 30, limiar_gate: float = LIMIAR_GATE):
        self.kf = KalmanFilter(montar_D(), montar_M(), montar_Sigma_d(q), Sigma_m)
        self.max_miss = max_miss
        self.limiar_gate = limiar_gate
        self.tem_trilha = False
        self.misses = 0
        # Tamanho (w, h) da ultima caixa aceita. O filtro de 4 dimensoes so estima
        # a posicao; o tamanho serve apenas para desenhar a caixa e o recorte.
        self.tamanho = None

    def passo(self, caixas) -> dict:
        """Processa um quadro, dadas as caixas (x, y, w, h) do detector.

        Retorna um dicionario com tudo o que a visualizacao e o log precisam:
          estado    -- "sem_trilha", "rastreando" ou "no_escuro"
          caixa     -- caixa candidata (aceita, ou a mais proxima se rejeitada)
          aceita    -- True se uma medicao foi usada para corrigir o filtro
          d2        -- distancia de Mahalanobis da caixa candidata (ou None)
          mu_pred   -- estado previsto mu⁻ (None se nao houve predicao)
          S         -- covariancia da inovacao, para desenhar o gate (ou None)
          mu        -- estimativa final do quadro (None se sem trilha)
          misses    -- quadros seguidos sem medicao
          tamanho   -- (w, h) da ultima caixa aceita (None se sem trilha)
        """
        if not self.tem_trilha:
            return self._iniciar(caixas)
        return self._rastrear(caixas)

    def _iniciar(self, caixas) -> dict:
        """Sem trilha: inicializa o filtro na maior caixa, se houver alguma."""
        resultado = self._resultado_vazio()
        if not caixas:
            return resultado

        caixa = caixas[maior_caixa(caixas)]
        self.kf.init(FaceDetector.centro(caixa))  # mu = [cx, cy, 0, 0]
        self.tem_trilha = True
        self.misses = 0
        self.tamanho = caixa[2:]

        resultado.update(estado=RASTREANDO, caixa=caixa, aceita=True, mu=self.kf.mu.copy(),
                         tamanho=self.tamanho)
        return resultado

    def _rastrear(self, caixas) -> dict:
        """Com trilha: predicao, gating e (se possivel) correcao."""
        kf = self.kf

        # Passo de predicao: mu⁻ = D mu ; Σ⁻ = D Σ Dᵀ + Σd
        mu_pred, Sigma_pred = kf.predict()
        mu_pred = mu_pred.copy()  # guardamos mu⁻ antes que correct() o sobrescreva
        S = covariancia_inovacao(kf.M, Sigma_pred, kf.Sigma_m)

        # Gating: candidato de menor d² e teste d² < 9.21
        centros = [FaceDetector.centro(c) for c in caixas]
        indice, d2, aceita = escolher_medicao(centros, kf.M, mu_pred, S, self.limiar_gate)
        caixa = caixas[indice] if indice is not None else None

        if aceita:
            kf.correct(centros[indice])  # mu = mu⁻ + K (z - M mu⁻)
            self.misses = 0
            self.tamanho = caixa[2:]
            estado = RASTREANDO
        else:
            # Sem medicao valida: mu = mu⁻ e Σ = Σ⁻ (basta nao chamar correct)
            self.misses += 1
            estado = NO_ESCURO

        resultado = {
            "estado": estado,
            "caixa": caixa,
            "aceita": aceita,
            "d2": d2,
            "mu_pred": mu_pred,
            "S": S,
            "mu": kf.mu.copy(),
            "misses": self.misses,
            "tamanho": self.tamanho,
        }

        if self.misses > self.max_miss:
            # Ficamos tempo demais no escuro: a estimativa nao e mais confiavel.
            self.tem_trilha = False
            self.misses = 0
            self.tamanho = None
            resultado.update(estado=SEM_TRILHA, mu=None, tamanho=None)

        return resultado

    def _resultado_vazio(self) -> dict:
        """Resultado de um quadro sem trilha e sem nada a fazer."""
        return {
            "estado": SEM_TRILHA,
            "caixa": None,
            "aceita": False,
            "d2": None,
            "mu_pred": None,
            "S": None,
            "mu": None,
            "misses": 0,
            "tamanho": None,
        }
