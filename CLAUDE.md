# CLAUDE.md — Trabalho Final de Visão Computacional (UFPI 2026.2)

Este arquivo é lido em toda sessão. Ele define o projeto, as regras e o estado atual.
**Sempre leia a seção "Estado atual" antes de começar e atualize-a ao terminar qualquer tarefa.**

## 1. O projeto

Rastreamento de rosto em vídeo com **filtro de Kalman implementado à mão**, usando a webcam.
Disciplina: Visão Computacional, Prof. Kelson Aires. Trabalho em dupla. Opção 02 do enunciado:
"Rastreamento de rosto com webcam e enquadramento automático".

Ideia central: um detector de faces (Haar cascade do OpenCV) fornece medições ruidosas e
intermitentes da posição do rosto; o filtro de Kalman combina essas medições com um modelo de
velocidade constante para produzir uma estimativa suave, que continua existindo nos quadros em
que o detector falha. Sobre a estimativa filtrada, uma aplicação de enquadramento automático
(recorte que segue o rosto, estilo câmera de videoconferência).

**As autoras precisam conseguir explicar cada linha na apresentação.** Trabalho que a dupla não
consiga explicar tira zero. Portanto: código simples, legível e didático acima de tudo.

## 2. Regras obrigatórias (vêm do enunciado — não violar)

1. **Kalman feito à mão em NumPy.** `predict()` e `correct()` programados por nós.
   `cv2.KalmanFilter` só pode aparecer em `validate_cv2.py`, para provar que os resultados coincidem.
2. **Proibido** usar rastreadores prontos (CSRT, KCF, MOSSE, etc.) ou redes neurais de rastreamento
   como núcleo. Só podem aparecer como comparação opcional, em script separado.
3. Detector: `cv2.CascadeClassifier` com `haarcascade_frontalface_default.xml` (permitido).
4. Estado mínimo: `x = [px, py, vx, vy]ᵀ`, modelo de velocidade constante, medição só da posição
   `z = [cx, cy]ᵀ` (centro da caixa).
5. Matrizes explícitas e com nomes da aula: **D** (transição), **M** (medição),
   **Sigma_d** (ruído do processo, Σd), **Sigma_m** (ruído de medição, Σm). Use exatamente esses
   nomes no código (`D`, `M`, `Sigma_d`, `Sigma_m`), não F/H/Q/R.
6. Falhas de detecção: sem medição válida → só predição, por no máximo `max_miss` quadros
   (padrão 30); depois disso a trilha é descartada e reinicializada na próxima detecção.
7. Gating: região de busca derivada da covariância prevista. Distância de Mahalanobis
   `d² = yᵀ S⁻¹ y`, com `y = z − M μ⁻` e `S = M Σ⁻ Mᵀ + Σm`. Aceitar se `d² < 9.21`
   (χ², 2 g.l., 99%). Com vários rostos, escolher o de menor `d²` dentro do gate.
8. Visualização (cores BGR do OpenCV, código de cores da aula):
   - medição: **azul** `(255, 0, 0)`
   - predição μ⁻: **vermelho** `(0, 0, 255)`
   - estimativa corrigida μ: **laranja** `(0, 165, 255)`
   - trajetória estimada (polyline dos últimos N pontos)
   - elipse do gate (a partir de S)
   - indicação visual de "no escuro" (ex.: texto `SEM MEDICAO (12/30)` e caixa tracejada)
9. Desempenho: ≥ 15 FPS em 640×480 num notebook comum. Mostrar o FPS na tela.
10. Tudo deve rodar **a partir de um vídeo gravado** (não só da webcam), para reprodução sem câmera.

## 3. Modelo matemático (referência para o código)

Δt = 1 quadro.

```
D = [[1,0,1,0],
     [0,1,0,1],
     [0,0,1,0],
     [0,0,0,1]]

M = [[1,0,0,0],
     [0,1,0,0]]

Sigma_d: aceleração aleatória (white noise acceleration), por eixo:
  q * [[dt^4/4, dt^3/2],
       [dt^3/2, dt^2  ]]
  montada para o estado [px, py, vx, vy] (atenção à ordem das componentes).
  q é o parâmetro variado nos experimentos (ex.: 0.01 "teimoso", 1 "intermediário", 100 "nervoso").

Sigma_m = diag(sigma2_x, sigma2_y), estimado empiricamente: variância de cx, cy do detector cru
  num vídeo com a cabeça parada (script estimate_sigma_m.py).

Predição:  mu_pred = D @ mu ;  Sigma_pred = D @ Sigma @ D.T + Sigma_d
Correção:  S = M @ Sigma_pred @ M.T + Sigma_m
           K = Sigma_pred @ M.T @ inv(S)
           mu = mu_pred + K @ (z - M @ mu_pred)
           Sigma = (I - K @ M) @ Sigma_pred
Sem medição: mu = mu_pred ; Sigma = Sigma_pred

Inicialização: mu = [cx, cy, 0, 0]; Sigma = diag(Sigma_m_x, Sigma_m_y, 1000, 1000).
```

Extensão opcional (fazer só depois do núcleo pronto): estado de 8 dimensões
`[px, py, w, h, vx, vy, vw, vh]` com medição `[cx, cy, w, h]`, para zoom suave do recorte.
Deve ser configurável, sem quebrar o modo de 4 dimensões.

## 4. Estrutura do repositório

```
src/
  kalman.py          # classe KalmanFilter: __init__(D, M, Sigma_d, Sigma_m), predict(), correct(z), init(z)
  detector.py        # FaceDetector: detect(frame) -> lista de caixas (x, y, w, h)
  tracker.py         # FaceTracker: gating, escolha da medição, misses, max_miss, reinicialização
  viz.py             # desenho das sobreposições + recorte de enquadramento automático
  io_utils.py        # abrir webcam/vídeo, gravar vídeo de saída, salvar log CSV
main.py              # CLI: --source 0|video.mp4  --q 1.0  --max-miss 30  --save out.mp4  --log run.csv  --no-display
record.py            # grava vídeos 640x480 da webcam para videos/
annotate.py          # marcação manual do centro do rosto (clique) em quadros → CSV de referência
estimate_sigma_m.py  # calcula Sigma_m a partir de um vídeo com a cabeça parada
validate_cv2.py      # compara nosso filtro com cv2.KalmanFilter (np.allclose em todos os quadros)
experiments.py       # lê logs + referências, calcula métricas, gera gráficos e tabelas em results/
videos/              # vídeos gravados pela dupla (grandes: considerar Git LFS ou link no README)
results/             # gráficos (.png) e tabelas (.csv/.md) gerados
tests/               # testes simples com pytest (kalman, gating)
README.md
requirements.txt     # opencv-python, numpy, scipy, matplotlib, pandas, pytest
```

### Log CSV por quadro (gerado pelo main.py)
`frame, t, det_found, det_cx, det_cy, det_w, det_h, accepted, d2, pred_x, pred_y, est_x, est_y, est_vx, est_vy, misses, state, fps`
`state` ∈ {`sem_trilha`, `rastreando`, `no_escuro`}.

## 5. Experimentos exigidos (implementar em experiments.py)

Vídeos (gravados pela dupla em 640×480): `parado.mp4`, `movimento.mp4` (lento e brusco),
`oclusao.mp4` (mão na frente por ~10–30 quadros, mais giro de perfil), opcional `duas_pessoas.mp4`.

Métricas:
- (i) cru × filtrado: variância da posição (vídeo parado), jitter = média de ‖p_t − p_{t−1}‖,
  RMSE contra a referência manual, % de quadros sem detecção e % preenchidos pela predição.
- (ii) três valores de q: as mesmas métricas + **lag** em quadros (deslocamento que maximiza a
  correlação cruzada entre a curva crua e a filtrada em `movimento.mp4`). Relacionar com a
  discussão "elefante (teimoso) × peixinho-dourado (nervoso)".
- (iii) oclusão: nº de quadros só com predição, erro da predição no último quadro ocluído,
  recuperação (1ª medição após a oclusão caiu no gate?).

Gráficos: px(t) cru × filtrado com faixas de oclusão sombreadas; trajetória xy; px(t) sobreposto
para os três q. Tabelas em Markdown prontas para o relatório.

## 6. Plano de trabalho (fases — executar uma por vez)

- [x] **Fase 1** — Estrutura do repo, `requirements.txt`, `kalman.py`, testes em `tests/`, `validate_cv2.py`.
- [x] **Fase 2** — `detector.py`, `record.py`, `estimate_sigma_m.py`.
- [ ] **Fase 3** — `tracker.py` (gating, misses, reinicialização) + `main.py` com webcam e vídeo.
- [ ] **Fase 4** — `viz.py`: cores, trajetória, elipse do gate, "no escuro", FPS, recorte automático lado a lado.
- [ ] **Fase 5** — Log CSV, `annotate.py`, `experiments.py` com métricas, gráficos e tabelas.
- [ ] **Fase 6** — README completo (instalação, como rodar com vídeo, como reproduzir os experimentos).
- [ ] **Extras** — estado de 8 dimensões; predição k quadros à frente; comparação opcional com CSRT.

## 7. Como trabalhar comigo

- **Uma fase por vez.** Ao terminar uma fase: rode os testes, marque a caixa acima, atualize
  "Estado atual" e pare. Resuma o que foi feito e espere meu OK antes da próxima fase.
- **Didático:** depois de escrever um arquivo, explique em português simples o que cada parte faz
  e qual equação/conceito da teoria ela implementa. Eu preciso conseguir explicar na apresentação.
- Código: Python 3.10+, funções curtas, type hints, docstrings e comentários **em português**.
  Nas linhas do filtro, comente a equação correspondente (ex.: `# Σ⁻ = D Σ Dᵀ + Σd`).
- Nada de abstrações desnecessárias, frameworks ou classes extras. Simples > esperto.
- Não invente resultados de experimentos. Números só saem de execuções reais.
- Não tenho a câmera disponível neste ambiente: para testar sem webcam, gere vídeos sintéticos
  (ex.: um círculo ou imagem de rosto se movendo, com quadros "apagados" simulando oclusão).
- Commits pequenos e descritivos em português, um por fase concluída.

## 8. Estado atual

_(Atualize esta seção ao fim de cada sessão: fase atual, o que funciona, o que falta, decisões tomadas e valores de parâmetros escolhidos.)_

- Fase atual: 2 concluída. Pronta para iniciar a Fase 3.
- O que funciona (Fase 2):
  - `src/detector.py`: classe `FaceDetector` (`detect(frame) -> [(x,y,w,h), ...]`,
    `centro(caixa) -> (cx, cy)`), usando `cv2.CascadeClassifier`.
  - `src/haarcascade_frontalface_default.xml`: cascade copiado do próprio OpenCV para
    dentro do repo (ver decisão abaixo — necessário por um bug de ambiente).
  - `record.py`: CLI para gravar vídeo 640x480 da webcam em `videos/`
    (`python record.py nome.mp4 [--duracao S] [--camera I]`). Não pôde ser testado de
    ponta a ponta aqui (sem webcam no ambiente); só smoke-testado via `py_compile`.
  - `estimate_sigma_m.py`: CLI que lê um vídeo, roda o detector quadro a quadro, pega a
    maior caixa detectada em cada quadro e calcula `Sigma_m = diag(var(cx), var(cy))`.
    Testado de ponta a ponta com um vídeo sintético (preto, sem rosto): o pipeline abre o
    vídeo, roda o detector e falha de forma controlada (`RuntimeError`) por falta de
    detecções — confirma que a integração vídeo→detector→estatística funciona. **Não
    gera nenhum valor real de Sigma_m ainda**, porque isso exige um vídeo real da dupla
    com a cabeça parada (Fase 5 / quando vocês gravarem).
  - `.gitignore` criado (`__pycache__/`, `.pytest_cache/`, etc.).
- Decisões (Fase 2):
  - **Bug de ambiente descoberto:** neste Windows, o `cv2.CascadeClassifier` falha ao
    abrir arquivos cujo caminho passa por uma pasta de usuário com acento
    (`C:\Users\Émery\...`) — erro de codificação interno do OpenCV, não do nosso código.
    Solução: copiamos `haarcascade_frontalface_default.xml` para `src/` e carregamos pelo
    caminho relativo ao próprio módulo (`CAMINHO_CASCADE_PADRAO` em `detector.py`), em vez
    de depender de `cv2.data.haarcascades`. Deixa o projeto também mais autocontido.
    Se rodarem em outra máquina sem esse problema, continua funcionando igual.
  - `FaceDetector.__init__` aceita `caminho_cascade` opcional (além do padrão já
    embutido), útil para testes ou outro cascade no futuro — sem quebrar o uso padrão.
- O que funciona (Fase 1):
  - `src/kalman.py`: classe `KalmanFilter` (`init`, `predict`, `correct`) + funções
    auxiliares `montar_D`, `montar_M`, `montar_Sigma_d(q, dt)` para montar as matrizes
    do modelo com os nomes exigidos (`D`, `M`, `Sigma_d`, `Sigma_m`).
  - `tests/test_kalman.py`: 9 testes (init, predição isolada, soma de ruído de processo,
    correção sem erro, correção puxando para a medição, Sigma diminuindo após correção,
    convergência em trajetória linear ruidosa, formatos das matrizes, simetria/crescimento
    de `Sigma_d` com `q`). Todos passando.
  - `validate_cv2.py`: compara, quadro a quadro, nosso filtro com `cv2.KalmanFilter`
    (`CV_64F`) numa sequência sintética de 60 medições ruidosas. Resultado: `mu` e `Sigma`
    coincidem com diferença máxima ~1e-14 (apenas erro de ponto flutuante).
  - `conftest.py` na raiz garante que `src/` seja importável pelos testes.
  - Estrutura de diretórios criada: `src/`, `tests/`, `videos/`, `results/` (vazios com
    `.gitkeep`), `requirements.txt`.
- Decisões:
  - `predict()` e `correct()` atualizam `self.mu`/`self.Sigma` em sequência (sem guardar
    `mu_pred` separado); quem chama o filtro deve ler `kf.mu` logo após `predict()` se
    quiser a predição para visualização, antes de chamar `correct()`.
  - `Sigma_d` é montada por `montar_Sigma_d(q, dt)` seguindo a ordem de estado
    `[px, py, vx, vy]` (blocos não-adjacentes: índices (0,2) para x, (1,3) para y).
  - Ambiente não tem `scipy`/`matplotlib` instalados ainda (só serão necessários na
    Fase 5); `numpy`, `cv2`, `pytest`, `pandas` já confirmados disponíveis.
- Pendências: `tracker.py` (gating, misses, reinicialização) + `main.py` com webcam e
  vídeo (Fase 3). Quando a dupla tiver webcam disponível: gravar `parado.mp4` e rodar
  `estimate_sigma_m.py` de verdade para obter o `Sigma_m` real a usar no filtro.
