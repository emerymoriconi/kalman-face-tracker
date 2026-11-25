# Resultados dos experimentos

Gerado por `experiments.py`. Σm = diag(5.68, 1.25) px², max_miss = 30, gate d² < 9.21. Oclusão = pelo menos 5 quadros seguidos sem detecção.

## (i) Detector cru × filtro de Kalman (q = 30)

| vídeo | quadros | % sem detecção | % preenchidos pela predição | var x cru | var x filtr. | var y cru | var y filtr. | jitter cru (px) | jitter filtr. (px) | RMSE cru (px) | RMSE filtr. (px) | RMSE filtr. sem detecção (px) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| parado | 373 | 0 | 0 | 5.68 | 5.57 | 1.25 | 1.18 | 1.34 | 1.18 | — | — | — |
| movimento | 581 | 0 | 0 | 7562.78 | 7610.01 | 158.16 | 158.29 | 9.73 | 9.70 | 11.36 | 11.27 | — |
| oclusao | 619 | 48.47 | 82.33 | 183.99 | 452.31 | 164.76 | 1884.62 | 1.72 | 2.90 | 11.82 | 11.61 | 77.13 |

## (ii) Efeito de q (Σd): teimoso × intermediário × nervoso

| vídeo | q | filtro | var x filtr. | var y filtr. | jitter filtr. (px) | RMSE filtr. (px) | RMSE filtr. sem detecção (px) | lag (quadros) | rejeitadas pelo gate | % sem trilha |
|---|---|---|---|---|---|---|---|---|---|---|
| parado | 0.10 | teimoso | 5.34 | 0.88 | 0.53 | — | — | — | 0 | 0 |
| parado | 30 | intermediário | 5.57 | 1.18 | 1.18 | — | — | — | 0 | 0 |
| parado | 1000 | nervoso | 5.67 | 1.25 | 1.33 | — | — | — | 0 | 0 |
| movimento | 0.10 | teimoso | 20379.69 | 407.56 | 5.72 | 197.48 | — | 15 | 365 | 0.86 |
| movimento | 30 | intermediário | 7610.01 | 158.29 | 9.70 | 11.27 | — | 0 | 0 | 0 |
| movimento | 1000 | nervoso | 7565.51 | 158.17 | 9.73 | 11.35 | — | 0 | 0 | 0 |
| oclusao | 0.10 | teimoso | 187.23 | 178.97 | 1.16 | 12.08 | 15.46 | 1 | 15 | 8.72 |
| oclusao | 30 | intermediário | 452.31 | 1884.62 | 2.90 | 11.61 | 77.13 | 0 | 1 | 8.56 |
| oclusao | 1000 | nervoso | 3739.15 | 10870.56 | 7.77 | 11.81 | 184.64 | 0 | 0 | 8.56 |

## (iii) Oclusões em oclusao.mp4 (q = 30)

| início | fim | duração (quadros) | quadros só com predição | quadros sem trilha | erro nesse quadro (px) | último quadro marcado | 1ª detecção depois | d² da 1ª detecção | ‖μ⁻ − z‖ na 1ª detecção (px) | recuperação |
|---|---|---|---|---|---|---|---|---|---|---|
| 71 | 87 | 17 | 17 | 0 | 76.75 | 80 | 88 | 0.21 | 125.08 | aceita no gate |
| 97 | 139 | 43 | 30 | 13 | — | 130 | 140 | — | — | trilha reiniciada |
| 172 | 191 | 20 | 20 | 0 | 106.12 | 190 | 192 | 0.14 | 115.22 | aceita no gate |
| 229 | 252 | 24 | 24 | 0 | 30.28 | 250 | 253 | 0.00 | 28.45 | aceita no gate |
| 292 | 327 | 36 | 30 | 6 | 39.13 | 320 | 328 | — | — | trilha reiniciada |
| 355 | 371 | 17 | 17 | 0 | 18.77 | 370 | 372 | 0.00 | 16.85 | aceita no gate |
| 373 | 391 | 19 | 19 | 0 | 23.04 | 390 | 392 | 0.00 | 18.98 | aceita no gate |
| 412 | 459 | 48 | 30 | 18 | — | 450 | 460 | — | — | trilha reiniciada |
| 483 | 511 | 29 | 29 | 0 | 38.33 | 510 | 512 | 0.01 | 52.67 | aceita no gate |
| 552 | 597 | 46 | 30 | 16 | — | 590 | 598 | — | — | trilha reiniciada |

## Varredura de q (compromisso elefante × peixinho-dourado)

Jitter do detector cru no parado: 1.34 px.

| q | jitter no parado (px) | rejeitadas pelo gate no movimento | erro médio de μ⁻ ao reaparecer (px) |
|---|---|---|---|
| 0.01 | 0.34 | 407 | 12.93 |
| 0.10 | 0.53 | 365 | 17.54 |
| 1 | 0.80 | 201 | 30.90 |
| 3 | 0.93 | 112 | 40.48 |
| 10 | 1.07 | 64 | 51.74 |
| 30 | 1.18 | 0 | 59.54 |
| 100 | 1.26 | 0 | 75.07 |
| 300 | 1.31 | 0 | 208.16 |
| 1000 | 1.33 | 0 | 260.25 |
