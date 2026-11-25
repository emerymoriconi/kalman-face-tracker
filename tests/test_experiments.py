"""Testes das metricas do experiments.py, do log CSV e da referencia manual."""

import numpy as np
import pandas as pd

from annotate import quadros_a_anotar
from experiments import (erros_contra_referencia, jitter, lag_em_quadros, metricas_gerais,
                         metricas_oclusao, rastrear, rmse, tabela_do_log, trechos_sem_deteccao,
                         variancia)
from src.io_utils import COLUNAS_LOG, ler_referencia, salvar_log, salvar_referencia


def test_jitter_media_dos_passos_ignorando_buracos():
    xy = np.array([[0, 0], [3, 4], [np.nan, np.nan], [3, 4], [3, 5]], dtype=float)
    # Passos validos: 5 (0->1) e 1 (3->4); os que tocam o NaN sao ignorados.
    assert jitter(xy) == 3.0


def test_variancia_ignora_nan():
    xy = np.array([[1, 10], [3, 10], [np.nan, np.nan]], dtype=float)
    vx, vy = variancia(xy)
    assert vx == 2.0 and vy == 0.0  # ddof=1: ((1-2)^2 + (3-2)^2) / 1


def test_rmse_contra_referencia():
    xy = np.array([[0, 0], [10, 10], [np.nan, np.nan]], dtype=float)
    ref = {0: (3.0, 4.0), 1: (10.0, 10.0), 2: (0.0, 0.0)}
    erros = erros_contra_referencia(xy, ref, [0, 1, 2])  # quadro 2 sem posicao: ignorado
    assert np.allclose(erros, [5.0, 0.0])
    assert np.isclose(rmse(erros), np.sqrt(12.5))
    assert np.isnan(rmse(np.array([])))


def test_lag_recupera_atraso_conhecido():
    t = np.arange(300)
    cru = 100 * np.sin(t / 15.0)
    filtrado = np.roll(cru, 4)  # filtrado(t) = cru(t - 4): atraso de 4 quadros
    filtrado[:4] = np.nan
    assert lag_em_quadros(cru, filtrado, max_lag=10) == 4


def test_trechos_sem_deteccao():
    det = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    # Trecho de 2 quadros e curto demais; o ultimo vai ate o fim do video.
    assert trechos_sem_deteccao(det, minimo=5) == [(4, 8), (10, 14)]


def caixas_de_um_rosto(n, oclusao=range(0)):
    """Rosto 60x60 andando 2 px por quadro para a direita; sem caixa nos quadros de `oclusao`."""
    return [[] if i in oclusao else [(100 + 2 * i, 200, 60, 60)] for i in range(n)]


def test_rastrear_gera_log_com_as_colunas_certas():
    linhas = rastrear(caixas_de_um_rosto(20), q=30.0, fps_video=30.0)
    assert len(linhas) == 20
    assert list(linhas[0]) == COLUNAS_LOG
    log = tabela_do_log(linhas)
    assert log["est_x"].notna().all()
    assert np.isnan(log.loc[0, "d2"])  # 1o quadro: inicializacao, sem gate


def test_metricas_de_oclusao_curta():
    deteccoes = caixas_de_um_rosto(80, oclusao=range(40, 55))
    log = tabela_do_log(rastrear(deteccoes, q=30.0, fps_video=30.0))
    oclusoes = metricas_oclusao(log, {})
    assert len(oclusoes) == 1
    o = oclusoes.iloc[0]
    assert (o["inicio"], o["fim"], o["duracao"], o["so_predicao"]) == (40, 54, 15, 15)
    assert o["recuperacao"] == "aceita no gate"
    # Movimento de velocidade constante: a predicao acerta quase exatamente.
    assert o["erro_pred_reaparece"] < 1.0

    m = metricas_gerais(log, {})
    assert np.isclose(m["pct_sem_deteccao"], 100 * 15 / 80)
    assert m["pct_preenchidos"] == 100.0


def test_log_e_referencia_ida_e_volta(tmp_path):
    linhas = rastrear(caixas_de_um_rosto(5), q=30.0, fps_video=30.0)
    salvar_log(str(tmp_path / "log.csv"), linhas)
    lido = pd.read_csv(tmp_path / "log.csv")
    assert list(lido.columns) == COLUNAS_LOG and len(lido) == 5

    marcas = {10: (320.0, 240.0), 0: (1.5, 2.5)}
    salvar_referencia(str(tmp_path / "ref.csv"), marcas)
    assert ler_referencia(str(tmp_path / "ref.csv")) == marcas


def test_quadros_a_anotar():
    assert quadros_a_anotar(25, 10) == [0, 10, 20]
