# Rastreamento de rosto com filtro de Kalman

Trabalho final de Visão Computacional (UFPI - 2026.2):
**rastreamento de rosto com webcam e enquadramento automático**.

Um detector de faces (Haar cascade do OpenCV) fornece, a cada quadro, uma medição ruidosa e
às vezes ausente do centro do rosto. Um **filtro de Kalman implementado à mão em NumPy**
combina essas medições com um modelo de velocidade constante. O resultado é uma estimativa
suave que continua existindo quando o detector falha (mão na frente, rosto de perfil). Sobre
essa estimativa funciona um **recorte automático** que segue o rosto, no estilo das câmeras
de videoconferência.

**Autores:** Émery Freitas Moriconi e Luis Enilton Luz Oliveira

![Gráfico de px(t) cru × filtrado em oclusao.mp4](results/px_oclusao.png)

---

## Instalação

Requer **Python 3.10+**. Testado com Python 3.13 no Windows 11.

```bash
git clone https://github.com/emerymoriconi/kalman-face-tracker.git
cd kalman-face-tracker
python -m venv .venv
```

Ative o ambiente virtual:

| Sistema | Comando |
|---|---|
| Windows (cmd) | `.venv\Scripts\activate.bat` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (Git Bash) | `source .venv/Scripts/activate` |
| Linux / macOS | `source .venv/bin/activate` |

Instale as dependências:

```bash
pip install -r requirements.txt
```

> O OpenCV está fixado em `>=4.8,<5`: o OpenCV 5 tirou o `cv2.CascadeClassifier` do pacote
> principal.

Para conferir a instalação:

```bash
python -m pytest -q        # 31 testes
python validate_cv2.py     # nosso filtro x cv2.KalmanFilter
```

---

## Como rodar

### A partir de um vídeo gravado (não precisa de câmera)

Os vídeos gravados pela dupla estão em `videos/`:

```bash
python main.py --source videos/oclusao.mp4
python main.py --source videos/movimento.mp4
python main.py --source videos/parado.mp4
```

### Com a webcam

```bash
python main.py --source 0      # 1a camera
python main.py --source 1      # 2a camera (ex.: webcam USB)
```

Tecla **`q`** fecha a janela.

### O que aparece na tela

Uma janela com duas imagens lado a lado:

- **Esquerda:** o quadro com as sobreposições, no código de cores da aula:

  | Elemento | Cor |
  |---|---|
  | medição do detector (caixa do rosto) | **azul** |
  | predição μ⁻ e região de busca (elipse do gate) | **vermelho** |
  | estimativa corrigida μ, caixa e trajetória | **laranja** |

  Quando o detector não acha o rosto, o filtro segue só com a predição. A caixa laranja
  fica **tracejada** e aparece o texto `SEM MEDICAO (k/30)`. Depois de 30 quadros sem
  medição a trilha é descartada (`SEM TRILHA`) e recomeça na próxima detecção. O canto
  da tela mostra o FPS, o q e o d² da medição.
- **Direita:** o **enquadramento automático**: recorte com zoom de 1.5x centrado na
  estimativa do filtro.

### Opções do `main.py`

| Opção | Padrão | O que faz |
|---|---|---|
| `--source` | `0` | índice da webcam ou caminho de um vídeo |
| `--q` | `30` | intensidade do ruído de processo Σd |
| `--max-miss` | `30` | máximo de quadros só com predição antes de descartar a trilha |
| `--sigma-m VAR_X VAR_Y` | `5.68 1.25` | variâncias do ruído de medição Σm (px²) |
| `--escala-deteccao` | `0.5` | reduz o quadro antes do detector (1 = resolução cheia) |
| `--trajetoria` | `40` | quantos pontos da trajetória desenhar |
| `--save arquivo.mp4` | — | grava o vídeo de saída (as duas imagens lado a lado) |
| `--log arquivo.csv` | — | grava o log CSV, uma linha por quadro |
| `--no-display` | — | não abre janela (útil com `--save`/`--log`) |

Exemplo, para gerar o vídeo de demonstração:

```bash
python main.py --source videos/oclusao.mp4 --save results/demo.mp4 --log results/demo.csv
```

---

## Como reproduzir os experimentos

Tudo sai de um comando, a partir dos vídeos e das marcações manuais já incluídas no
repositório. Leva cerca de 1 minuto:

```bash
python experiments.py
```

Ele gera em `results/`:

| Arquivo | Conteúdo |
|---|---|
| `tabelas.md` | todas as tabelas em Markdown (também em `tabela_*.csv`) |
| `px_<video>.png` | px(t) e py(t): detector cru × filtrado, oclusões sombreadas, referência manual |
| `trajetoria_<video>.png` | trajetória no plano da imagem |
| `px_q_<video>.png` | px(t) para os três valores de q, com zoom no movimento mais rápido |
| `varredura_q.png` | compromisso "elefante × peixinho-dourado" para q de 0,01 a 1000 |
| `logs/<video>_q<q>.csv` | log quadro a quadro de cada execução |

O detector roda uma vez por vídeo. O filtro roda para cada q **sobre as mesmas
detecções**, de modo que a única diferença entre os resultados é o Σd. Para comparar
outros valores de q: `python experiments.py --qs 0.01 1 100`.

### Experimentos

| Experimento | Vídeo | Métricas |
|---|---|---|
| (i) detector cru × filtrado | os três | variância, jitter (média de ‖p_t − p_{t−1}‖), RMSE contra a referência manual, % de quadros sem detecção, % preenchidos pela predição |
| (ii) três valores de q: 0,1 (teimoso), 30, 1000 (nervoso) | os três | as mesmas, mais o **lag** (deslocamento de maior correlação cruzada entre as curvas crua e filtrada) e as detecções rejeitadas pelo gate |
| (iii) oclusão proposital | `oclusao.mp4` | por oclusão: quadros só com predição, erro no último quadro marcado, d² e erro da predição na 1ª detecção depois, recuperação |

### Gravar e preparar os próprios vídeos

```bash
python record.py parado.mp4 --camera 1 --duracao 15    # grava em videos/, 640x480
python estimate_sigma_m.py videos/parado.mp4           # estima Sigma_m (cabeça parada)
python annotate.py videos/movimento.mp4                # referência manual -> videos/movimento_ref.csv
```

No `annotate.py`, clique no centro do rosto em um quadro a cada 10 (`--passo`). Clique
também quando o rosto estiver atrás da mão: é assim que se mede o erro da predição durante
a oclusão. Teclas: `n`/espaço pula, `b` volta, `q` salva e sai. Se parar no meio, ele
continua de onde parou.

---

## Modelo

Estado `x = [px, py, vx, vy]ᵀ` (centro do rosto e velocidade, em pixels e pixels/quadro),
medição `z = [cx, cy]ᵀ` (centro da caixa do detector), Δt = 1 quadro.

```
D = [[1,0,1,0],        M = [[1,0,0,0],
     [0,1,0,1],             [0,1,0,0]]
     [0,0,1,0],
     [0,0,0,1]]

Sigma_d = q * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]   por eixo (aceleracao aleatoria)
Sigma_m = diag(5.68, 1.25) px^2                     medido em videos/parado.mp4

Predição:  mu⁻ = D mu                Sigma⁻ = D Sigma Dᵀ + Sigma_d
Correção:  S = M Sigma⁻ Mᵀ + Sigma_m       K = Sigma⁻ Mᵀ S⁻¹
           mu = mu⁻ + K (z − M mu⁻)        Sigma = (I − K M) Sigma⁻
Gate:      d² = yᵀ S⁻¹ y,  y = z − M mu⁻,  aceita se d² < 9.21 (qui-quadrado, 2 g.l., 99%)
```

- **Σm:** estimado com a cabeça parada (`estimate_sigma_m.py`). Com a posição real
  constante, toda a variação do centro detectado é ruído do detector.
- **q = 30:** o menor valor que acompanhou o `movimento.mp4` sem rejeitar nenhuma
  detecção verdadeira no gate. A justificativa está em `results/varredura_q.png`.
- **Vários rostos:** escolhe a detecção de menor d² dentro do gate. Sem trilha, começa
  pela maior caixa.
- **Falhas:** até `max_miss` = 30 quadros só com predição. Na falha seguinte a trilha é
  descartada e reinicializada na próxima detecção.

`validate_cv2.py` compara o nosso filtro com o `cv2.KalmanFilter` numa sequência de 60
medições. μ e Σ coincidem até ~1e-14, ou seja, só erro de ponto flutuante.

---

## Estrutura do repositório

```
src/
  kalman.py          KalmanFilter (init, predict, correct) e montagem de D, M, Sigma_d
  detector.py        FaceDetector: Haar cascade -> caixas (x, y, w, h)
  tracker.py         FaceTracker: gating de Mahalanobis, falhas, max_miss, reinicialização
  viz.py             sobreposições, elipse do gate e recorte automático
  io_utils.py        webcam/vídeo, gravação, log CSV, referência manual
  data/              haarcascade_frontalface_default.xml
main.py              programa principal (webcam ou vídeo)
record.py            grava vídeos 640x480 da webcam
estimate_sigma_m.py  estima Sigma_m a partir de um vídeo com a cabeça parada
annotate.py          marcação manual do centro do rosto (referência)
validate_cv2.py      compara o nosso filtro com cv2.KalmanFilter
experiments.py       métricas, gráficos e tabelas em results/
videos/              vídeos gravados pela dupla + referências manuais (*_ref.csv)
results/             gráficos, tabelas e logs gerados
tests/               testes com pytest
```

### Vídeos

Todos gravados pela dupla com webcam USB, em 640×480:

| Vídeo | Quadros | Conteúdo |
|---|---|---|
| `parado.mp4` | 373 | cabeça parada (estimativa de Σm, tremor) |
| `movimento.mp4` | 581 | movimento lento e depois brusco, de um lado para o outro |
| `oclusao.mp4` | 619 | mão na frente do rosto 9 vezes, de 17 a 48 quadros |

### Log CSV (`--log`)

Uma linha por quadro:
`frame, t, det_found, det_cx, det_cy, det_w, det_h, accepted, d2, pred_x, pred_y, est_x, est_y, est_vx, est_vy, misses, state, fps`.
`state` ∈ {`sem_trilha`, `rastreando`, `no_escuro`}. Campos sem valor ficam vazios.

---

## Desempenho

Com `--escala-deteccao 0.5` (padrão), o laço completo (detecção, filtro e desenho) roda a
cerca de 45–50 FPS nos vídeos 640×480 do repositório, e a ~35 FPS gravando o vídeo de saída
com `--save`. O requisito é ≥ 15 FPS.
