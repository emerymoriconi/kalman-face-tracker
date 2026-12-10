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
- [x] **Fase 3** — `tracker.py` (gating, misses, reinicialização) + `main.py` com webcam e vídeo.
- [x] **Fase 4** — `viz.py`: cores, trajetória, elipse do gate, "no escuro", FPS, recorte automático lado a lado.
- [x] **Fase 5** — Log CSV, `annotate.py`, `experiments.py` com métricas, gráficos e tabelas.
- [x] **Fase 6** — README completo (instalação, como rodar com vídeo, como reproduzir os experimentos).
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

- Fase atual: **6 concluída**. Código e repositório completos. Restam: Extras
  (opcionais) e vídeo de demonstração. Nomes da dupla já estão no README ("Autores").
- **Relatório (versão de 2026-12-09)** em `relatorio/`: texto em `relatorio.md`
  (fonte editável), `python relatorio/gerar_pdf.py` gera `relatorio.html` e
  `relatorio.pdf` (5 páginas, fonte 11pt, sem referências) via Edge headless + KaTeX do CDN (precisa de internet e do
  pacote `markdown`, instalado no venv e fora do requirements.txt).
  **Regras da usuária para o relatório:** sem fotos dela (nenhum quadro de vídeo), sem
  divisão de tarefas da dupla, manter 5 páginas, texto legível para guiar a apresentação.
  Fundamentação **simples** (pedido da usuária em 2026-12-09: só a matemática essencial,
  explicada em palavras; nada de dedução de Σd, χ², autovalores): D, M, Σd (intuição do
  1/4, 1/2, 1 e do q), Σm, predição, correção (K e μ), gate d² < 9,21.
  Só figuras/tabelas que o enunciado pede: Fig. 1 fluxograma (centralizado), Fig. 2
  `results/px_oclusao.png` (cru × filtrado), Fig. 3 oclusão/gate, Tabelas 1–3 (experimentos
  i, ii, iii). Legendas de figuras e tabelas centralizadas (`gerar_pdf.py`).
  Figuras: `fluxograma.py` → `figuras/fluxograma.png`; `figura_oclusao.py` →
  `figuras/oclusao_gate.png` (oclusão do quadro 71 no plano da imagem, refeita a partir de
  `results/logs/oclusao_q30.csv`, com as elipses do gate dos quadros 70/72/74/76; semi-eixo
  do gate: 20 px no q.70, 377 no q.80, 830 no q.88); gráficos vêm direto de `results/`.
  `montar_quadros.py` (quadros reais do vídeo, com foto) **não é mais usado** no relatório.
  Achado: no quadro 70 de oclusao.mp4 o gate rejeitou a caixa deslocada pela mão (d² = 33,2).
- Fase 6: `README.md` com instalação (venv em cada sistema), como rodar com vídeo e
  webcam, legenda de cores, tabela de opções do `main.py`, reprodução dos experimentos
  (`python experiments.py`), gravação/Σm/anotação, modelo matemático, estrutura,
  vídeos, formato do log, desempenho. Comandos conferidos: `main.py --save --log` em
  oclusao.mp4 = 34,8 FPS; sem gravar ~45–52 FPS.
- Referência manual feita pela usuária: `videos/movimento_ref.csv` (59 quadros marcados)
  e `videos/oclusao_ref.csv` (62), passo 10. Resultados finais em `results/tabelas.md`
  (o `experiments.py` sobrescreve sempre os mesmos arquivos).
  - RMSE (q=30), cru × filtrado nos quadros com detecção: movimento 11,36 × 11,27 px;
    oclusão 11,82 × 11,61 px. A maior parte é **viés fixo**: o centro da caixa do Haar
    fica ~9–10 px abaixo do centro clicado (viés y = 9,7 px no movimento e 8,4 px na
    oclusão; x ≈ 2,5 px). Sem o viés: ~5,4 px no movimento e ~7–8 px na oclusão.
    Não está nas tabelas, só aqui (calculado à parte).
  - RMSE do filtro **nos quadros sem detecção** (atrás da mão), em oclusao.mp4:
    q=0.1 → 15,5 px; q=30 → 77,1 px; q=1000 → 184,6 px. No movimento, q=0.1 tem
    RMSE 197 px (perde o rosto).
- O que funciona (Fase 5), com 31 testes passando:
  - `main.py --log arq.csv` grava o log por quadro com as colunas da seção 4
    (`linha_do_log`/`salvar_log` em `src/io_utils.py`).
  - `annotate.py video [--passo 10]`: clique no centro do rosto em 1 de cada 10 quadros,
    também atrás da mão. Teclas: n/espaço pula, b volta, q salva. Retoma de onde parou.
    Grava `videos/<nome>_ref.csv` (frame, x, y). A janela/clique **não foi testada aqui**
    (sem mouse); só as funções auxiliares.
  - `experiments.py`: detecta uma vez por vídeo e roda o rastreador para cada q sobre as
    mesmas caixas. Grava `results/logs/<video>_q<q>.csv`, `results/tabelas.md` (+ .csv)
    e os gráficos `px_<video>.png`, `trajetoria_<video>.png`, `px_q_<video>.png` e
    `varredura_q.png`. Leva cerca de 1 min.
  - Definições das métricas: jitter = média de ‖p_t − p_{t−1}‖; var com ddof=1;
    RMSE cru × filtrado nos mesmos quadros com detecção, mais o RMSE do filtrado nos
    quadros sem detecção; lag = k em [−15, 15] que maximiza corr(cru(t), filtrado(t+k))
    em px; oclusão = ≥ 5 quadros seguidos sem detecção; recuperação = 1ª detecção depois
    da oclusão "aceita no gate" / "rejeitada" / "trilha reiniciada";
    % preenchidos = quadros sem detecção em estado `no_escuro` / quadros sem detecção.
- Decisões (Fase 5):
  - **q padrão = 30** (antes 100) no `main.py`, no `FaceTracker` e no `experiments.py`.
    Com o Σm real, a varredura (0.01 a 1000) mostrou: q ≤ 10 rejeita detecções no
    movimento brusco (q=10 → 64, q=1 → 201); q=30 é o menor com 0 rejeições. Na oclusão,
    o erro de μ⁻ ao reaparecer cresce com q (q=30 → 60 px, q=100 → 75, q=1000 → 260).
  - **Três q do experimento (ii): 0.1 / 30 / 1000.** Os dois extremos falham de jeitos
    opostos.
  - Achados para o relatório: com a cabeça parada, a variância quase não muda com q
    (5,3–5,7 px²), porque a cabeça "deriva" devagar e o filtro segue isso. O jitter
    mostra a suavização (cru 1,34 → 0,34 px com q=0.01). No movimento, q=30 e q=1000
    ficam quase iguais ao cru (lag 0): o Haar com boa luz tem pouco ruído (σ ≈ 2 px)
    perto do movimento. O ganho do filtro aparece nas falhas (preenche 82% dos quadros
    sem detecção) e no gate. Na oclusão, a predição às vezes "voa" (125 px na oclusão
    71–87), porque a mão entrando desloca as últimas detecções e cria uma velocidade
    falsa.
- **Vídeos reais gravados (2026-11-24)**, câmera USB, 640x480, marcados 30 FPS:
  `parado.mp4` (373 q.), `movimento.mp4` (581 q.), `oclusao.mp4` (619 q.). Ainda não
  commitados (37 MB no total, cabem direto no GitHub). Repositório público:
  github.com/emerymoriconi/kalman-face-tracker.
- **Σm medido** (`estimate_sigma_m.py videos/parado.mp4`): `diag(5.68, 1.25)` px²,
  agora é o `SIGMA_M_PADRAO` do `main.py`.
- Checagem rápida (não são os resultados finais): `movimento.mp4` tem detecção em
  todos os quadros, deslocamento de até 36 px/quadro no trecho brusco (~240–480). Com o
  Σm real, as rejeições pelo gate são: q=0.01 → 407, q=1 → 201, q=100 → 0. `oclusao.mp4`
  tem 9 oclusões pela mão. 4 duram 18–29 quadros (início nos quadros 71, 172, 229 e
  483). Uma de 37 quadros (355–391) foi "salva" por uma única detecção no quadro 372.
  4 passam de 30 quadros (43, 36, 48 e 46, nos quadros 97, 292, 412 e 552) e descartam
  a trilha. Isso é bom para "oclusões de durações diferentes".
  Em q=100 houve uma única rejeição (quadro 70).
- Ambiente: usar o venv (`source .venv/Scripts/activate` no Bash). Testes: `python -m pytest -q`
  (31 passando).
- O que funciona (Fase 4):
  - `src/viz.py`: `montar_tela(...)` devolve a imagem 1280x480 lado a lado (quadro anotado
    | recorte automático). Funções: `elipse_do_gate` (autovalores/autovetores de S,
    semi-eixos `sqrt(9.21·λ)`), `retangulo_tracejado`, `desenhar_deteccoes` (todas as
    caixas em azul; a aceita com traço grosso), `desenhar_gate` (μ⁻ e elipse em vermelho),
    `desenhar_estimativa` (trajetória + μ + caixa em laranja; tracejada no escuro),
    `desenhar_textos` (RASTREANDO / `SEM MEDICAO (k/max)` / SEM TRILHA, FPS, q, d², legenda),
    `janela_de_recorte` + `recorte_automatico` (zoom fixo `ZOOM = 1.5`, centrado em μ,
    empurrado para dentro da imagem; sem trilha → quadro inteiro).
  - `main.py`: novos `--save arquivo.mp4` (grava a tela lado a lado), `--trajetoria N`
    (padrão 40), `--escala-deteccao` (padrão 0.5). FPS agora mede o laço inteiro
    (detecção + filtro + desenho). Trajetória é zerada quando a trilha é descartada.
  - `src/io_utils.py`: `abrir_gravador`, `fps_da_fonte` (30 se a fonte não informar).
  - `FaceTracker` agora devolve também `tamanho` = (w, h) da última caixa aceita (o filtro
    4D não estima tamanho; usado só para desenhar a caixa laranja).
  - `tests/test_viz.py`: 5 testes (semi-eixos da elipse com S diagonal, borda da elipse
    com d² = 9.21 para S inclinada, recorte centrado/empurrado para dentro, tela 1280x480
    em todos os estados, `tamanho` mantido no escuro).
- Decisões (Fase 4):
  - **Detector roda no quadro reduzido à metade** (`FaceDetector(escala=0.5)`): em
    `teste.mp4` a detecção foi de 63,6 → 16,8 ms/quadro; com desenho + gravação o
    `main.py` foi de ~12–16 FPS para ~38–42 FPS. Custo: 552 em vez de 567 quadros com
    detecção; centro difere ~2 px da resolução cheia; menor rosto detectável 60x60 px.
    Efeito visto: na oclusão longa com a mão (quadros ~491–550) a escala cheia ainda
    achava o rosto entre os dedos às vezes; com 0.5 não, a oclusão passa de 30 quadros e
    a trilha é descartada (26 quadros `sem_trilha`), como manda a regra do max_miss.
    `estimate_sigma_m.py` usa o mesmo padrão, então o Σm medido será coerente.
  - Recorte com **zoom fixo** (1.5x); zoom que acompanha o tamanho do rosto fica para a
    extensão de 8 dimensões (tamanho da caixa do Haar é ruidoso demais para usar cru).
  - Gate desenhado em vermelho junto com μ⁻ (ambos vêm da predição).
  - Testado só com `--no-display`/`--save`; a janela `imshow` com webcam ao vivo ainda
    não foi conferida aqui.
- O que funciona (Fase 3):
  - `src/tracker.py`: classe `FaceTracker(Sigma_m, q, max_miss, limiar_gate)` com
    `passo(caixas) -> dict` (chaves: `estado`, `caixa`, `aceita`, `d2`, `mu_pred`, `S`,
    `mu`, `misses`). Funções soltas e testáveis: `covariancia_inovacao`,
    `distancia_mahalanobis2`, `escolher_medicao`, `maior_caixa`. Constantes
    `LIMIAR_GATE = 9.21`, `SEM_TRILHA`/`RASTREANDO`/`NO_ESCURO`.
  - `src/io_utils.py`: `abrir_fonte(fonte)` (webcam "0" em 640x480, ou arquivo).
    Gravação de vídeo e log CSV entram aqui nas Fases 4/5.
  - `main.py`: `--source`, `--q`, `--max-miss`, `--sigma-m VAR_X VAR_Y`, `--no-display`.
    Desenho mínimo (caixa azul, ponto vermelho μ⁻, ponto laranja μ, texto do estado /
    `SEM MEDICAO (k/max)`, FPS). Ao final imprime quadros por estado e FPS médio.
    Ainda não tem `--save`/`--log` (Fases 4/5).
  - `tests/test_tracker.py`: 8 testes (d² contra conta manual, escolha do menor d² + gate,
    início na maior caixa, sem detecção, rejeição fora do gate com μ = μ⁻, seguir rosto em
    movimento, oclusão > max_miss descarta e reinicia, recuperação após oclusão curta).
    Total do projeto: 17 testes passando.
  - Teste de ponta a ponta com vídeo sintético (rosto desenhado andando, 150 quadros,
    oclusão nos quadros 60–79; script só no scratchpad, não versionado): o Haar detectou o
    desenho em todos os 130 quadros visíveis; o rastreador ficou 20 quadros `no_escuro` e
    reaceitou a 1ª medição pós-oclusão no gate; com `--max-miss 10` descartou a trilha e
    reiniciou. 39–50 FPS com `--no-display`. A janela com `imshow` não foi testada aqui.
    (São números de checagem, não resultados de experimento.)
- Decisões (Fase 3):
  - **OpenCV fixado em `>=4.8,<5`** no `requirements.txt`: o venv tinha instalado o
    OpenCV 5.1, que removeu `cv2.CascadeClassifier` do pacote principal. Venv agora com
    `opencv-python==4.11.0.86` (mesma versão do Python do sistema).
  - Início de trilha: usa a **maior** caixa detectada (provavelmente o rosto principal);
    nesse quadro não há predição nem gate (`d2 = None`, `aceita = True`).
  - Semântica de `max_miss`: até `max_miss` quadros seguidos só com predição são aceitos;
    na falha número `max_miss + 1` a trilha é descartada (estado `sem_trilha`), e a
    próxima detecção reinicializa. Uma detecção fora do gate conta como falha.
  - `caixa` no resultado é a candidata de menor d² mesmo quando rejeitada (para o log
    mostrar detecções fora do gate).
  - `Sigma_m` padrão provisório = `diag(25, 25)` (≈5 px de desvio) até termos o valor
    medido com `estimate_sigma_m.py`.
  - O cascade fica em `src/data/haarcascade_frontalface_default.xml` (não em `src/`).
  - Câmeras na máquina da dupla: índice 0 = do notebook (escura, não detecta o rosto);
    **índice 1 = USB (usar esta)**: `python main.py --source 1`,
    `python record.py nome.mp4 --camera 1`.
  - Webcam aberta com **DirectShow** no Windows (`backend_camera()` em `io_utils.py`):
    o padrão MSMF levou 88 s para abrir a câmera USB, o DirectShow ~1 s. `record.py`
    agora também usa `abrir_fonte`. Com DirectShow a câmera informa FPS = 0, então o
    `record.py` grava o arquivo marcado como 30 FPS; a câmera entregou ~25 quadros/s
    no teste (pouca luz). Não afeta o filtro (Δt = 1 quadro).
  - **q padrão = 100** (`main.py --q` e `FaceTracker`). Motivo: no primeiro vídeo real
    (`videos/teste.mp4`, câmera USB, 620 quadros), com q = 1 o gate rejeitou 78 detecções
    verdadeiras no movimento brusco: a predição seguiu com a velocidade antiga, saiu da
    imagem, e a trilha só voltou ao rosto ao ser descartada após max_miss. Rejeitadas no
    mesmo vídeo: q=0.01 → 119, q=1 → 78, q=10 → 31, q=100 → 2. Tremor no trecho parado
    (cru 1,42 px): 0,45 / 0,65 / 0,86 / 1,11 px. O código continua seguindo o enunciado;
    a falha com q pequeno vira material do experimento (ii). Números de checagem, sem
    referência manual e com Σm provisório — não são os resultados finais.
  - Nesse vídeo, nos ~2 s iniciais parados: var(cx) ≈ 2,9 e var(cy) ≈ 0,6 px², bem
    abaixo do Σm provisório (25). Valor definitivo sai do `parado.mp4`.
  - **Commits:** a usuária faz os commits ela mesma; não commitar.
- O que funciona (Fase 2):
  - `src/detector.py`: classe `FaceDetector` (`detect(frame) -> [(x,y,w,h), ...]`,
    `centro(caixa) -> (cx, cy)`), usando `cv2.CascadeClassifier`.
  - `src/data/haarcascade_frontalface_default.xml`: cascade copiado do próprio OpenCV para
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
- Pendências: Fase 5 (`--log` CSV por quadro, `annotate.py`, `experiments.py`). Quando a dupla tiver webcam disponível: gravar `parado.mp4` e rodar
  `estimate_sigma_m.py` de verdade para obter o `Sigma_m` real a usar no filtro.
