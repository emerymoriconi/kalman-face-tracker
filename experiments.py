"""Experimentos do trabalho: metricas, graficos e tabelas em results/.

Para cada video em videos/ (parado, movimento, oclusao):
  1. roda o detector UMA vez e guarda as caixas de cada quadro;
  2. roda o rastreador (Kalman + gating) sobre essas mesmas caixas para cada
     valor de q -- assim a unica coisa que muda entre os q e o filtro;
  3. grava o log CSV de cada execucao em results/logs/;
  4. calcula as metricas e gera graficos (.png) e tabelas (.md e .csv).

Experimentos (enunciado):
  (i)   trajetoria crua do detector x trajetoria filtrada;
  (ii)  tres valores de q (Sigma_d): "teimoso", intermediario e "nervoso";
  (iii) oclusao proposital: quadros so com predicao, erro e recuperacao.

A referencia marcada a mao (annotate.py) e lida de videos/<nome>_ref.csv,
se existir. Sem ela, as colunas de erro (RMSE) ficam vazias.

Uso:
    python experiments.py
    python experiments.py --qs 0.01 1 100     (outros tres valores de q)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera os .png sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import SIGMA_M_PADRAO
from src.detector import FaceDetector
from src.io_utils import abrir_fonte, fps_da_fonte, ler_referencia, linha_do_log, salvar_log
from src.tracker import NO_ESCURO, SEM_TRILHA, FaceTracker

RAIZ = Path(__file__).resolve().parent
PASTA_VIDEOS = RAIZ / "videos"
PASTA_RESULTADOS = RAIZ / "results"

VIDEOS = ["parado", "movimento", "oclusao"]
Q_VALORES = [0.1, 30.0, 1000.0]  # teimoso, intermediario, nervoso
Q_PADRAO = 30.0                  # q usado nos experimentos (i) e (iii) (mesmo padrao do main.py)
# Varredura de q (grafico do compromisso elefante x peixinho-dourado).
Q_VARREDURA = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
MAX_MISS = 30
MIN_OCLUSAO = 5   # trecho sem deteccao com pelo menos 5 quadros = oclusao
MAX_LAG = 15      # maior atraso (em quadros) testado na correlacao cruzada

# Cores dos graficos: as mesmas da aula (medicao azul, estimativa laranja).
COR_CRU = "#2a78d6"
COR_FILTRADO = "#eb6834"
COR_REFERENCIA = "#0b0b0b"
COR_OCLUSAO = "#d9d8d4"
CORES_Q = ["#2a78d6", "#eb6834", "#1baf7a"]  # uma cor por q, na ordem de Q_VALORES
COR_TEXTO = "#52514e"


# ---------------------------------------------------------------------------
# 1. Rodar detector e rastreador
# ---------------------------------------------------------------------------

def detectar_video(caminho: Path) -> tuple[list, float]:
    """Roda o detector em todos os quadros. Retorna (caixas de cada quadro, fps do video)."""
    captura = abrir_fonte(str(caminho))
    fps = fps_da_fonte(captura)
    detector = FaceDetector(escala=0.5)  # mesma escala do main.py
    deteccoes = []
    while True:
        ok, quadro = captura.read()
        if not ok:
            break
        deteccoes.append(detector.detect(quadro))
    captura.release()
    return deteccoes, fps


def rastrear(deteccoes: list, q: float, fps_video: float) -> list[dict]:
    """Roda o FaceTracker sobre as caixas ja detectadas e devolve as linhas do log.

    t = numero do quadro / fps do video. A coluna fps fica 0 (aqui nao medimos
    velocidade de processamento; isso e feito no main.py).
    """
    rastreador = FaceTracker(np.diag(SIGMA_M_PADRAO), q=q, max_miss=MAX_MISS)
    linhas = []
    for quadro, caixas in enumerate(deteccoes):
        resultado = rastreador.passo(caixas)
        linhas.append(linha_do_log(quadro, quadro / fps_video, len(caixas), resultado, 0.0))
    return linhas


def tabela_do_log(linhas: list[dict]) -> pd.DataFrame:
    """Linhas do log -> tabela do pandas, com campos vazios ("") virando NaN."""
    tabela = pd.DataFrame(linhas)
    for coluna in tabela.columns:
        if coluna != "state":
            tabela[coluna] = pd.to_numeric(tabela[coluna].replace("", np.nan))
    return tabela


# ---------------------------------------------------------------------------
# 2. Metricas (funcoes pequenas, testadas em tests/test_experiments.py)
# ---------------------------------------------------------------------------

def posicoes_cruas(log: pd.DataFrame) -> np.ndarray:
    """Centro da caixa do detector em cada quadro (NaN onde nao houve deteccao)."""
    return log[["det_cx", "det_cy"]].to_numpy(dtype=float)


def posicoes_filtradas(log: pd.DataFrame) -> np.ndarray:
    """Posicao estimada pelo filtro em cada quadro (NaN onde nao havia trilha)."""
    return log[["est_x", "est_y"]].to_numpy(dtype=float)


def variancia(xy: np.ndarray) -> tuple[float, float]:
    """Variancia de x e de y (ignorando NaN), com ddof=1 como no estimate_sigma_m.py."""
    return tuple(np.nanvar(xy, axis=0, ddof=1))


def jitter(xy: np.ndarray) -> float:
    """Tremor: media de ||p_t - p_(t-1)|| entre quadros consecutivos que tem posicao."""
    passos = np.linalg.norm(np.diff(xy, axis=0), axis=1)  # NaN se faltar um dos dois
    return float(np.nanmean(passos))


def erros_contra_referencia(xy: np.ndarray, referencia: dict, quadros) -> np.ndarray:
    """Distancia (px) entre xy e a referencia manual nos quadros pedidos que tem os dois."""
    erros = [np.linalg.norm(xy[q] - np.array(referencia[q])) for q in quadros
             if q in referencia and q < len(xy) and np.all(np.isfinite(xy[q]))]
    return np.array(erros)


def rmse(erros: np.ndarray) -> float:
    """Raiz do erro quadratico medio (NaN se nao houver nenhum erro)."""
    return float(np.sqrt(np.mean(erros ** 2))) if len(erros) else float("nan")


def lag_em_quadros(cru: np.ndarray, filtrado: np.ndarray, max_lag: int = MAX_LAG) -> int:
    """Atraso do filtro: deslocamento k que maximiza a correlacao entre cru(t) e filtrado(t+k).

    k > 0 significa que a curva filtrada repete a crua k quadros depois.
    So usa os pares em que as duas curvas tem valor.
    """
    melhor_k, melhor_corr = 0, -np.inf
    n = len(cru)
    for k in range(-max_lag, max_lag + 1):
        a = cru[max(0, -k): n - max(0, k)]
        b = filtrado[max(0, k): n - max(0, -k)]
        validos = np.isfinite(a) & np.isfinite(b)
        if validos.sum() < 10:
            continue
        corr = np.corrcoef(a[validos], b[validos])[0, 1]
        if corr > melhor_corr:
            melhor_k, melhor_corr = k, corr
    return melhor_k


def trechos_sem_deteccao(det_found: np.ndarray, minimo: int = MIN_OCLUSAO) -> list[tuple[int, int]]:
    """Trechos (inicio, fim) de quadros seguidos sem deteccao, com pelo menos `minimo` quadros."""
    trechos, inicio = [], None
    for i, achou in enumerate(list(det_found) + [1]):  # o 1 final fecha um trecho aberto
        if not achou and inicio is None:
            inicio = i
        elif achou and inicio is not None:
            if i - inicio >= minimo:
                trechos.append((inicio, i - 1))
            inicio = None
    return trechos


def metricas_gerais(log: pd.DataFrame, referencia: dict) -> dict:
    """Metricas dos experimentos (i) e (ii) para uma execucao (um video, um q)."""
    cru, filtrado = posicoes_cruas(log), posicoes_filtradas(log)
    sem_det = log["det_found"] == 0
    quadros_ref = sorted(referencia)
    quadros_com_det = [q for q in quadros_ref if q < len(log) and not sem_det[q]]
    quadros_sem_det = [q for q in quadros_ref if q < len(log) and sem_det[q]]

    var_cru, var_filt = variancia(cru), variancia(filtrado)
    return {
        "quadros": len(log),
        "pct_sem_deteccao": 100 * sem_det.mean(),
        # Dos quadros sem deteccao, em quantos o filtro ainda deu uma estimativa (so predicao)?
        "pct_preenchidos": 100 * (sem_det & (log["state"] == NO_ESCURO)).sum() / max(sem_det.sum(), 1),
        "rejeitadas_gate": int(((log["det_found"] == 1) & (log["accepted"] == 0)).sum()),
        "pct_sem_trilha": 100 * (log["state"] == SEM_TRILHA).mean(),
        "var_x_cru": var_cru[0], "var_y_cru": var_cru[1],
        "var_x_filt": var_filt[0], "var_y_filt": var_filt[1],
        "jitter_cru": jitter(cru), "jitter_filt": jitter(filtrado),
        # Comparacao justa: cru e filtrado nos MESMOS quadros (os que tem deteccao).
        "rmse_cru": rmse(erros_contra_referencia(cru, referencia, quadros_com_det)),
        "rmse_filt": rmse(erros_contra_referencia(filtrado, referencia, quadros_com_det)),
        # Onde o detector nao deu nada, so o filtro pode ser comparado.
        "rmse_filt_sem_det": rmse(erros_contra_referencia(filtrado, referencia, quadros_sem_det)),
        "n_ref": len(quadros_com_det) + len(quadros_sem_det),
        "lag": lag_em_quadros(cru[:, 0], filtrado[:, 0]),
    }


def metricas_oclusao(log: pd.DataFrame, referencia: dict) -> pd.DataFrame:
    """Experimento (iii): uma linha por trecho de oclusao (sem deteccao)."""
    filtrado = posicoes_filtradas(log)
    linhas = []
    for inicio, fim in trechos_sem_deteccao(log["det_found"].to_numpy()):
        trecho = log.iloc[inicio: fim + 1]
        linha = {
            "inicio": inicio, "fim": fim, "duracao": fim - inicio + 1,
            "so_predicao": int((trecho["state"] == NO_ESCURO).sum()),
            "sem_trilha": int((trecho["state"] == SEM_TRILHA).sum()),
            "erro_ult_ref": np.nan, "quadro_ult_ref": np.nan,
            "reaparece": np.nan, "d2_reaparece": np.nan, "erro_pred_reaparece": np.nan,
            "recuperacao": "fim do video",
        }

        # Erro da estimativa no ultimo quadro marcado a mao dentro da oclusao.
        refs_no_trecho = [q for q in sorted(referencia) if inicio <= q <= fim]
        if refs_no_trecho:
            q = refs_no_trecho[-1]
            erros = erros_contra_referencia(filtrado, referencia, [q])
            linha.update(quadro_ult_ref=q, erro_ult_ref=erros[0] if len(erros) else np.nan)

        # Primeiro quadro com deteccao depois da oclusao: caiu no gate?
        if fim + 1 < len(log):
            r = log.iloc[fim + 1]
            linha["reaparece"] = fim + 1
            if pd.isna(r["d2"]):
                linha["recuperacao"] = "trilha reiniciada"  # a trilha ja tinha sido descartada
            else:
                aceita = r["accepted"] == 1
                linha["recuperacao"] = "aceita no gate" if aceita else "rejeitada pelo gate"
                linha["d2_reaparece"] = r["d2"]
                linha["erro_pred_reaparece"] = np.hypot(r["pred_x"] - r["det_cx"],
                                                        r["pred_y"] - r["det_cy"])
        linhas.append(linha)
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# 3. Graficos
# ---------------------------------------------------------------------------

def estilo_eixo(eixo) -> None:
    """Grade discreta e sem bordas de cima/direita."""
    eixo.grid(True, color="#e6e5e1", linewidth=0.8)
    eixo.set_axisbelow(True)
    for lado in ("top", "right"):
        eixo.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        eixo.spines[lado].set_color("#b5b4ae")
    eixo.tick_params(colors=COR_TEXTO, labelsize=9)


def sombrear_oclusoes(eixo, log: pd.DataFrame) -> None:
    """Faixas cinza nos trechos sem deteccao."""
    for i, (inicio, fim) in enumerate(trechos_sem_deteccao(log["det_found"].to_numpy())):
        eixo.axvspan(inicio - 0.5, fim + 0.5, color=COR_OCLUSAO, linewidth=0,
                     label="sem detecção" if i == 0 else None)


def grafico_cru_filtrado(log: pd.DataFrame, referencia: dict, nome: str, q: float, saida: Path) -> None:
    """px(t) e py(t): detector cru x filtro, com oclusoes sombreadas e a referencia manual."""
    cru, filtrado = posicoes_cruas(log), posicoes_filtradas(log)
    quadros = log["frame"].to_numpy()
    fig, eixos = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for j, (eixo, rotulo) in enumerate(zip(eixos, ["px (pixels)", "py (pixels)"])):
        estilo_eixo(eixo)
        sombrear_oclusoes(eixo, log)
        eixo.plot(quadros, filtrado[:, j], color=COR_FILTRADO, linewidth=2, label="Kalman (filtrado)")
        # Cru como pontos por cima da linha, para continuar visivel onde as curvas coincidem.
        eixo.plot(quadros, cru[:, j], linestyle="none", marker="o", markersize=2.5,
                  color=COR_CRU, label="detector (cru)")
        if referencia:
            rq = sorted(referencia)
            eixo.scatter(rq, [referencia[k][j] for k in rq], s=18, color=COR_REFERENCIA,
                         marker="x", linewidths=1.2, zorder=3, label="referência manual")
        eixo.set_ylabel(rotulo, color=COR_TEXTO)
    # Limites da imagem (predicoes que "voam" para fora durante a oclusao saem do grafico).
    eixos[0].set_ylim(0, 640)
    eixos[1].set_ylim(480, 0)  # y da imagem cresce para baixo
    eixos[1].set_xlabel("quadro", color=COR_TEXTO)
    eixos[0].legend(loc="upper left", frameon=False, fontsize=9, ncol=4)
    eixos[0].set_title(f"{nome}.mp4: posição crua x filtrada (q = {q:g})", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)
    plt.close(fig)


def grafico_trajetoria(log: pd.DataFrame, nome: str, q: float, saida: Path) -> None:
    """Trajetoria no plano da imagem: detector cru x filtro."""
    cru, filtrado = posicoes_cruas(log), posicoes_filtradas(log)
    fig, eixo = plt.subplots(figsize=(7, 5.25))
    estilo_eixo(eixo)
    eixo.plot(cru[:, 0], cru[:, 1], color=COR_CRU, linewidth=1, alpha=0.8, label="detector (cru)")
    eixo.plot(filtrado[:, 0], filtrado[:, 1], color=COR_FILTRADO, linewidth=2, label="Kalman (filtrado)")
    eixo.set_xlim(0, 640)
    eixo.set_ylim(480, 0)  # mesma orientacao da imagem
    eixo.set_aspect("equal")
    eixo.set_xlabel("x (pixels)", color=COR_TEXTO)
    eixo.set_ylabel("y (pixels)", color=COR_TEXTO)
    eixo.legend(loc="upper right", frameon=False, fontsize=9)
    eixo.set_title(f"{nome}.mp4: trajetória (q = {q:g})", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)
    plt.close(fig)


def grafico_varios_q(logs: dict, nome: str, saida: Path) -> None:
    """px(t) para cada q sobreposto ao cru: o video inteiro e um zoom no trecho mais rapido."""
    qs = list(logs)
    cru = posicoes_cruas(logs[qs[0]])[:, 0]
    quadros = np.arange(len(cru))
    velocidade = np.abs(np.diff(cru))
    centro = int(np.nanargmax(velocidade)) if np.isfinite(velocidade).any() else len(cru) // 2
    zoom = (max(centro - 40, 0), min(centro + 40, len(cru) - 1))

    fig, eixos = plt.subplots(2, 1, figsize=(10, 7))
    for eixo, (a, b) in zip(eixos, [(0, len(cru) - 1), zoom]):
        estilo_eixo(eixo)
        sombrear_oclusoes(eixo, logs[qs[0]])
        for cor, q in zip(CORES_Q, qs):
            eixo.plot(quadros, posicoes_filtradas(logs[q])[:, 0], color=cor, linewidth=2,
                      label=f"q = {q:g} ({nome_do_q(q, qs)})")
        eixo.plot(quadros, cru, linestyle="none", marker="o", markersize=2.5, color="#52514e",
                  label="detector (cru)")
        eixo.set_xlim(a, b)
        eixo.set_ylim(0, 640)  # largura da imagem
        eixo.set_ylabel("px (pixels)", color=COR_TEXTO)
    eixos[1].set_xlabel("quadro", color=COR_TEXTO)
    eixos[0].legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    eixos[0].set_title(f"{nome}.mp4: px(t) para cada q", loc="left", fontsize=11)
    eixos[1].set_title(f"zoom no movimento mais rápido (quadros {zoom[0]}–{zoom[1]})",
                       loc="left", fontsize=10, color=COR_TEXTO)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)
    plt.close(fig)


def varredura_q(deteccoes: dict, qs: list[float]) -> pd.DataFrame:
    """Para cada q: tremor no parado, rejeicoes no movimento e erro da predicao na oclusao.

    `deteccoes` = {nome do video: (caixas de cada quadro, fps)}. Sem referencia
    manual: o erro na oclusao e ||mu⁻ - z|| na 1a deteccao depois de cada oclusao
    (so as oclusoes em que a trilha sobreviveu).
    """
    linhas = []
    for q in qs:
        log = {n: tabela_do_log(rastrear(d, q, fps)) for n, (d, fps) in deteccoes.items()}
        oclusoes = metricas_oclusao(log["oclusao"], {})
        linhas.append({
            "q": q,
            "jitter no parado (px)": jitter(posicoes_filtradas(log["parado"])),
            "rejeitadas pelo gate no movimento": int(((log["movimento"]["det_found"] == 1)
                                                      & (log["movimento"]["accepted"] == 0)).sum()),
            "erro médio de μ⁻ ao reaparecer (px)": oclusoes["erro_pred_reaparece"].mean(),
        })
    return pd.DataFrame(linhas)


def grafico_varredura_q(tabela: pd.DataFrame, jitter_cru: float, saida: Path) -> None:
    """Tres paineis lado a lado (um por metrica), q em escala log."""
    colunas = ["jitter no parado (px)", "rejeitadas pelo gate no movimento",
               "erro médio de μ⁻ ao reaparecer (px)"]
    titulos = ["tremor com a cabeça parada", "detecções rejeitadas no movimento",
               "erro da predição após a oclusão"]
    fig, eixos = plt.subplots(1, 3, figsize=(12, 3.8))
    for eixo, coluna, titulo in zip(eixos, colunas, titulos):
        estilo_eixo(eixo)
        eixo.plot(tabela["q"], tabela[coluna], color=COR_FILTRADO, linewidth=2, marker="o", markersize=6)
        eixo.set_xscale("log")
        eixo.set_xlabel("q (escala log)", color=COR_TEXTO)
        eixo.set_ylabel(coluna, color=COR_TEXTO, fontsize=9)
        eixo.set_title(titulo, loc="left", fontsize=10)
        eixo.set_ylim(bottom=0)
    eixos[0].axhline(jitter_cru, color=COR_CRU, linewidth=1.5, linestyle="--")
    eixos[0].annotate("detector cru", (tabela["q"].iloc[-1], jitter_cru), textcoords="offset points",
                      xytext=(0, -14), ha="right", color=COR_TEXTO, fontsize=9)
    fig.suptitle("Compromisso elefante (q pequeno) × peixinho-dourado (q grande)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Tabelas
# ---------------------------------------------------------------------------

def nome_do_q(q: float, qs: list[float]) -> str:
    """Menor q = teimoso (elefante), maior = nervoso (peixinho-dourado), outros = intermediario."""
    if q == min(qs):
        return "teimoso"
    if q == max(qs):
        return "nervoso"
    return "intermediário"


def formatar(valor) -> str:
    """Numero com 2 casas; inteiros sem casas; vazio vira travessao."""
    if isinstance(valor, str):
        return valor
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return "—"
    if float(valor).is_integer():
        return str(int(valor))
    return f"{valor:.2f}"


def tabela_markdown(tabela: pd.DataFrame) -> str:
    """Converte a tabela em Markdown (sem depender de bibliotecas extras)."""
    linhas = ["| " + " | ".join(tabela.columns) + " |",
              "|" + "---|" * len(tabela.columns)]
    for _, linha in tabela.iterrows():
        linhas.append("| " + " | ".join(formatar(v) for v in linha) + " |")
    return "\n".join(linhas)


def tabela_cru_filtrado(metricas: dict, videos: list[str]) -> pd.DataFrame:
    """Experimento (i): uma linha por video (q padrao)."""
    linhas = []
    for nome in videos:
        m = metricas[(nome, Q_PADRAO)]
        linhas.append({
            "vídeo": nome, "quadros": m["quadros"],
            "% sem detecção": m["pct_sem_deteccao"], "% preenchidos pela predição": m["pct_preenchidos"],
            "var x cru": m["var_x_cru"], "var x filtr.": m["var_x_filt"],
            "var y cru": m["var_y_cru"], "var y filtr.": m["var_y_filt"],
            "jitter cru (px)": m["jitter_cru"], "jitter filtr. (px)": m["jitter_filt"],
            "RMSE cru (px)": m["rmse_cru"], "RMSE filtr. (px)": m["rmse_filt"],
            "RMSE filtr. sem detecção (px)": m["rmse_filt_sem_det"],
        })
    return pd.DataFrame(linhas)


def tabela_varios_q(metricas: dict, videos: list[str], qs: list[float]) -> pd.DataFrame:
    """Experimento (ii): uma linha por (video, q)."""
    linhas = []
    for nome in videos:
        for q in qs:
            m = metricas[(nome, q)]
            linhas.append({
                "vídeo": nome, "q": q, "filtro": nome_do_q(q, qs),
                "var x filtr.": m["var_x_filt"], "var y filtr.": m["var_y_filt"],
                "jitter filtr. (px)": m["jitter_filt"], "RMSE filtr. (px)": m["rmse_filt"],
                "RMSE filtr. sem detecção (px)": m["rmse_filt_sem_det"],
                "lag (quadros)": m["lag"] if nome != "parado" else np.nan,
                "rejeitadas pelo gate": m["rejeitadas_gate"], "% sem trilha": m["pct_sem_trilha"],
            })
    return pd.DataFrame(linhas)


def renomear_oclusao(tabela: pd.DataFrame) -> pd.DataFrame:
    """Nomes de coluna legiveis para a tabela do experimento (iii)."""
    return tabela.rename(columns={
        "inicio": "início", "fim": "fim", "duracao": "duração (quadros)",
        "so_predicao": "quadros só com predição", "sem_trilha": "quadros sem trilha",
        "quadro_ult_ref": "último quadro marcado", "erro_ult_ref": "erro nesse quadro (px)",
        "reaparece": "1ª detecção depois", "d2_reaparece": "d² da 1ª detecção",
        "erro_pred_reaparece": "‖μ⁻ − z‖ na 1ª detecção (px)", "recuperacao": "recuperação",
    })


# ---------------------------------------------------------------------------
# 5. Programa principal
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Roda os experimentos e gera results/.")
    p.add_argument("--qs", type=float, nargs="+", default=Q_VALORES,
                   help="tres valores de q a comparar (padrao: 0.1 30 1000)")
    args = p.parse_args()
    qs = sorted(set(args.qs) | {Q_PADRAO})  # o q padrao sempre roda (experimentos i e iii)

    pasta_logs = PASTA_RESULTADOS / "logs"
    pasta_logs.mkdir(parents=True, exist_ok=True)

    videos = [v for v in VIDEOS if (PASTA_VIDEOS / f"{v}.mp4").exists()]
    metricas, logs, referencias, todas_deteccoes = {}, {}, {}, {}
    for nome in videos:
        print(f"Detectando em {nome}.mp4 ...")
        deteccoes, fps = detectar_video(PASTA_VIDEOS / f"{nome}.mp4")
        todas_deteccoes[nome] = (deteccoes, fps)
        caminho_ref = PASTA_VIDEOS / f"{nome}_ref.csv"
        referencias[nome] = ler_referencia(str(caminho_ref)) if caminho_ref.exists() else {}
        if not referencias[nome]:
            print(f"  (sem referencia manual em {caminho_ref.name}: RMSE fica vazio)")

        for q in qs:
            linhas = rastrear(deteccoes, q, fps)
            salvar_log(str(pasta_logs / f"{nome}_q{q:g}.csv"), linhas)
            logs[(nome, q)] = tabela_do_log(linhas)
            metricas[(nome, q)] = metricas_gerais(logs[(nome, q)], referencias[nome])

    # Graficos
    for nome in videos:
        log = logs[(nome, Q_PADRAO)]
        grafico_cru_filtrado(log, referencias[nome], nome, Q_PADRAO, PASTA_RESULTADOS / f"px_{nome}.png")
        grafico_trajetoria(log, nome, Q_PADRAO, PASTA_RESULTADOS / f"trajetoria_{nome}.png")
        if nome != "parado":
            grafico_varios_q({q: logs[(nome, q)] for q in sorted(args.qs)}, nome,
                             PASTA_RESULTADOS / f"px_q_{nome}.png")

    # Tabelas
    t1 = tabela_cru_filtrado(metricas, videos)
    t2 = tabela_varios_q(metricas, videos, sorted(args.qs))
    partes = [
        "# Resultados dos experimentos\n",
        f"Gerado por `experiments.py`. Σm = diag{SIGMA_M_PADRAO} px², max_miss = {MAX_MISS}, "
        f"gate d² < 9.21. Oclusão = pelo menos {MIN_OCLUSAO} quadros seguidos sem detecção.\n",
        f"## (i) Detector cru × filtro de Kalman (q = {Q_PADRAO:g})\n",
        tabela_markdown(t1) + "\n",
        "## (ii) Efeito de q (Σd): teimoso × intermediário × nervoso\n",
        tabela_markdown(t2) + "\n",
    ]
    t1.to_csv(PASTA_RESULTADOS / "tabela_cru_filtrado.csv", index=False)
    t2.to_csv(PASTA_RESULTADOS / "tabela_varios_q.csv", index=False)

    if "oclusao" in videos:
        t3 = renomear_oclusao(metricas_oclusao(logs[("oclusao", Q_PADRAO)], referencias["oclusao"]))
        t3.to_csv(PASTA_RESULTADOS / "tabela_oclusao.csv", index=False)
        partes += [f"## (iii) Oclusões em oclusao.mp4 (q = {Q_PADRAO:g})\n", tabela_markdown(t3) + "\n"]

    if set(VIDEOS) <= set(videos):
        print("Varredura de q ...")
        t4 = varredura_q(todas_deteccoes, Q_VARREDURA)
        t4.to_csv(PASTA_RESULTADOS / "tabela_varredura_q.csv", index=False)
        jitter_cru = metricas[("parado", Q_PADRAO)]["jitter_cru"]
        grafico_varredura_q(t4, jitter_cru, PASTA_RESULTADOS / "varredura_q.png")
        partes += ["## Varredura de q (compromisso elefante × peixinho-dourado)\n",
                   f"Jitter do detector cru no parado: {jitter_cru:.2f} px.\n",
                   tabela_markdown(t4) + "\n"]

    (PASTA_RESULTADOS / "tabelas.md").write_text("\n".join(partes), encoding="utf-8")
    print(f"Pronto: graficos, tabelas e logs em {PASTA_RESULTADOS}")


if __name__ == "__main__":
    main()
