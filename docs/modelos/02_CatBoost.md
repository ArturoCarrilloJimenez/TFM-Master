# 02 — CatBoost Quantile Regression (`CB00–CB03`)

Este documento recoge la auditoría previa, el diseño experimental inicial, los resultados verificados y el análisis de complementariedad de **CatBoost Quantile y MultiQuantile Regression** frente a LightGBM (`01_LightGBM.md`) y al baseline empírico (`00_Baselines.md`).

Los protocolos comunes se encuentran en [`docs/metodologia/`](../metodologia/Validacion_Temporal.md).

---

## 1. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Algoritmo y librería** | `catboost.CatBoostRegressor` (`Quantile:alpha=...` y `MultiQuantile:alpha=0.1,0.9`) |
| **Notebook principal** | [`src/notebooks/modelos/02_exp_catboost.ipynb`](../../src/notebooks/modelos/02_exp_catboost.ipynb) |
| **Módulos reutilizados** | [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py), [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`) |
| **Variables predictoras** | **51** (`FEATURES_HIBRIDO_PROD`; idénticas a LightGBM; `ticker` excluido) |
| **Protocolo temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos), semilla `42` |
| **Artefactos OOF / Métricas** | `data/experiments/oof_catboost_*_gold52.parquet`, `data/experiments/metrics_catboost_*_gold52.json`, `data/experiments/bootstrap_catboost_cb00_cb03_gold52.json` |
| **Artefactos Ensemble** | `data/experiments/ensemble/ensemble_oof_catboost_*_gold52.parquet` (y `ensemble_meta_*.json`) |
| **Estado** | **Fase inicial completada (sin Optuna ni calibración) — Candidato `CB01` seleccionado para optimización** |

> **Nota metodológica obligatoria:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo** y no un test final independiente.

---

## 2. Fundamento Teórico de CatBoost en Regresión Cuantílica

CatBoost (Prokhorenkova et al., 2018) se diferencia de LightGBM en tres aspectos estructurales clave:

1. **Árboles simétricos (*oblivious trees*):** Todos los nodos de un mismo nivel del árbol utilizan exactamente la misma variable y el mismo umbral de división. Un árbol de profundidad `depth = 4` produce $2^4 = 16$ hojas balanceadas. Esta estructura actúa como un **regularizador estructural intrínseco**, reduciendo la varianza frente al crecimiento *leaf-wise* de LightGBM y haciendo la inferencia extremadamente rápida.
2. **Dos modos nativos de regresión cuantílica:**
   - **`Quantile:alpha=tau` (independiente):** Entrena un modelo separado para `q10` y otro para `q90`, permitiendo que cada cola seleccione las particiones simétricas más informativas para su propia asimetría (p. ej., riesgo de caída frente a rebotes).
   - **`MultiQuantile:alpha=0.1,0.9` (conjunto):** Entrena un único conjunto de árboles con vectores de salida bidimensionales `[q10, q90]`, compartiendo las particiones entre ambas colas y reduciendo el tiempo de entrenamiento.
3. **Muestreo y regularización:** Con pérdida `Quantile` / `MultiQuantile`, CatBoost soporta muestreo estocástico tipo `Bernoulli` (`subsample`), muestreo de columnas por nivel (`rsm`), regularización $L_2$ en hojas (`l2_leaf_reg`) y perturbación aleatoria de puntuaciones de división (`random_strength`).

---

## 3. Auditoría Previa (PIT, Dependencias y Configuración Conservadora)

- **Disponibilidad:** `catboost` ya estaba disponible en el entorno gestionado por `uv`, sin necesidad de modificar `pyproject.toml` ni `uv.lock`.
- **Variables categóricas y Zero Leakage:** Se verificó que `FEATURES_HIBRIDO_PROD` contiene exactamente 51 variables numéricas y **no incluye `ticker`**. Por tanto, no se activa *target statistics / ordered encoding* categórico y no existe riesgo de fuga por encoding en el mismo día o futuro.
- **Configuración inicial conservadora justificada:** No se trasladaron mecánicamente los parámetros de LightGBM (`max_depth=2, num_leaves=3`), dado que los árboles simétricos tienen dinámica de capacidad distinta. Se fijó una configuración regularizada común a `CB00–CB03`:
  - `depth = 4` (16 hojas simétricas; equilibrio entre expresividad y regularización).
  - `iterations = 400`, `learning_rate = 0.03` (convergencia suave sin *early stopping* sobre test).
  - `l2_leaf_reg = 10.0` (penalización $L_2$ fuerte en hojas).
  - `random_strength = 1.0` (exploración moderada en divisiones).
  - `bootstrap_type = "Bernoulli"`, `subsample = 0.8`, `rsm = 0.8` (submuestreo de filas y columnas por nivel).
  - `random_seed = 42`, sin calibración ni ponderación de observaciones.

---

## 4. Diseño Experimental Inicial (`CB00–CB03`)

El objetivo de esta primera fase fue **aislar dos efectos de forma limpia**: (1) el cambio de familia algorítmica (LightGBM → CatBoost) y (2) la interacción entre entrenamiento separado vs. conjunto (`Quantile` vs. `MultiQuantile`) y escalado adaptativo (`S10` vs. target original).

| ID | Arquitectura | Escalador | Descripción |
|---|---|---|---|
| `CB00` | `Quantile` (2 modelos) | Ninguno ($s=1$) | CatBoost Quantile sobre target original |
| **`CB01`** | **`Quantile` (2 modelos)** | **`S10`** | **CatBoost Quantile sobre target normalizado `S10`** |
| `CB02` | `MultiQuantile` (1 modelo) | `S10` | CatBoost MultiQuantile conjunto sobre `S10` |
| `CB03` | `MultiQuantile` (1 modelo) | Ninguno ($s=1$) | CatBoost MultiQuantile sobre target original |

---

## 5. Resultados Cuantitativos Verificados (OOF 2019–2023, N = 7.548)

### 5.1. Comparativa global (distinguiendo modelos sin calibrar y calibrados)

Todos los experimentos presentan **0 cruces de cuantiles**.

| Modelo | Familia / Calibración | Winkler (bps) | Pinball q10 / q90 (bps) | Skill vs `E00` | Cobertura (%) | Colas L / H (%) | Anchura Med / P90 (%) | Exc. L / H (bps) | Train / Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` | Baseline (sin cal.) | 508,24 | 25,68 / 25,15 | 0,00 % | 75,09 % | 12,57 / 12,33 | 2,26 / 2,33 | 118,44 / 111,72 | — |
| `E03` | LGBM base (sin cal.) | 458,04 | — | +9,88 % | 70,99 % | 15,36 / 13,66 | 1,96 / 3,23 | 87,68 / 80,22 | 7,76 / — |
| `P00` (`S10`) | LGBM + `S10` (sin cal.) | 438,90 | — | +13,64 % | 73,17 % | 14,27 / 12,56 | 2,13 / 3,90 | 79,53 / 69,75 | 7,76 / — |
| `H01` | LGBM Optuna (sin cal.) | 431,59 | — | +15,08 % | 78,46 % | 11,06 / 10,48 | 2,24 / 4,17 | 82,03 / 69,34 | 2,69 / 0,05 |
| `CB03` | CatBoost MQ bruto (sin cal.) | 454,84 | 23,61 / 21,87 | +10,51 % | 74,35 % | — | — | — | 11,43 / — |
| `CB00` | CatBoost Q bruto (sin cal.) | 449,69 | 23,30 / 21,67 | +11,52 % | 73,93 % | — | — | — | 16,28 / — |
| `CB02` | CatBoost MQ + `S10` (sin cal.) | 440,19 | 22,83 / 21,19 | +13,39 % | 75,95 % | — | — | — | 11,20 / — |
| **`CB01`** | **CatBoost Q + `S10` (sin cal.)** | **435,30** | **22,43 / 21,10** | **+14,35 %** | **75,62 %** | **12,59 / 11,79** | **2,11 / 3,88** | **80,79 / 70,74** | **16,01 / 0,03** |
| *Ref. cal.* `C01_120` | *LGBM H01 + Calib. W=120* | *429,32* | — | *+15,53 %* | *80,06 %* | *10,16 / 9,78* | *2,28 / 4,51* | *78,64 / 63,17* | *+0,49 s* |

> **Comparación justa:** `CB01` (435,30 bps) **no ha pasado todavía por Optuna ni por calibración causal**, por lo que debe compararse directamente con los modelos sin calibrar (`E03`, `P00`, `H01`), y no en igualdad de condiciones con `C01_120`.

### 5.2. Significancia estadística (Bootstrap pareado por bloques, $L=10$)

Artefacto: `data/experiments/bootstrap_catboost_cb00_cb03_gold52.json` (con sensibilidad verificada en $L=5$ y $L=20$).

- **`CB01` vs `E03` (LGBM base):** $\Delta = -22,73$ bps (IC95 $L=10$: $[-46,4, -7,0]$) → **Mejora estadísticamente significativa**.
- **`CB01` vs `P00` (LGBM + `S10` sin Optuna):** $\Delta = -3,60$ bps (IC95 $L=10$: $[-9,4, +1,1]$) → Mejora descriptiva (no significativa al 95 %), además de aportar +2,45 pp de cobertura (75,62 % frente a 73,17 %).
- **`CB01` vs `H01` (LGBM + `S10` optimizado con Optuna):** $\Delta = +3,71$ bps (IC95 $L=10$: $[-1,6, +9,4]$) → **Diferencia estadísticamente no significativa**, a pesar de que `CB01` usa hiperparámetros conservadores sin optimizar.
- **Efecto del escalado `S10` en CatBoost:** `CB01` mejora en **−14,39 bps** a `CB00` (y `CB02` mejora en **−14,65 bps** a `CB03`), confirmando que **`S10` es altamente transferible fuera de LightGBM**.
- **Efecto `Quantile` vs `MultiQuantile`:** Entrenar colas independientes (`CB01`: 435,30 bps) supera en **−4,89 bps** al entrenamiento conjunto (`CB02`: 440,19 bps), aunque `CB02` reduce el tiempo de entrenamiento en un 30 % (`11,20 s` vs `16,01 s`) y obtiene el mejor resultado en *earnings* (**1.020,37 bps**, Cov **62,60 %**).

---

## 6. Diagnóstico de Complementariedad (`CB01` vs `H01`)

El análisis pareado entre las predicciones OOF sin calibrar de `CB01` y `H01` demuestra que CatBoost aporta diversidad útil para un futuro *ensemble*:

- **Correlación de pérdidas Winkler:** $r = 0,982$ por observación y $r = 0,985$ por fecha (alta coherencia en la estructura de riesgo, pero no idéntica).
- **Incumplimientos de cobertura:** Índice de Jaccard de **0,832**, con **52 incumplimientos exclusivos de `H01`** (donde `CB01` acierta) y **266 incumplimientos exclusivos de `CB01`** (donde `H01` acierta, reflejando su menor cobertura previa a Optuna/calibración).
- **Tasa de victoria local:** `CB01` obtiene menor pérdida Winkler que `H01` en el **68,0 % de las observaciones** y en el **66,1 % de las fechas** (debido a intervalos ligeramente más ajustados en días normales, mientras `H01` protege mejor en extremos).
- **Ventajas por régimen, año y banco:** `CB01` supera a `H01` en **Días normales** (`310,97` vs `311,25` bps), **Earnings** (`1.033,74` vs `1.045,72` bps), años **2021** y **2023**, y en los bancos **`GS`** y **`MS`**.

---

## 7. Decisiones, Limitaciones y Próximos Pasos

1. **Arquitectura seleccionada para la siguiente fase:** **`CB01` (`Quantile` independiente + `S10`)**. Logra el mejor Winkler de las cuatro variantes, supera descriptivamente a `P00` sin optimización alguna, iguala estadísticamente a `H01` optimizado y muestra fuerte complementariedad en días normales, *earnings*, `GS` y `MS`.
2. **Alternativas descartadas para optimización prioritaria:** `CB00` y `CB03` (sin escalar, claramente inferiores) y `CB02` (`MultiQuantile`, ~5 bps peor en Winkler global, aunque se conservan sus OOF por su buen rendimiento en *earnings*).
3. **Limitaciones actuales:**
   - Cobertura global de `CB01` en 75,62 % (−4,38 pp respecto al 80 %), esperada al no haberse optimizado aún la regularización ni aplicado calibración causal.
   - Subcobertura persistente en *earnings* (común con LightGBM).
4. **Próximos pasos recomendados (pendientes de autorización):**
   - Optimización de hiperparámetros de `CB01` mediante Optuna con validación temporal anidada (mismo protocolo que `H01`, ver [`Optimizacion_Hiperparametros.md`](../metodologia/Optimizacion_Hiperparametros.md)).
   - Aplicación de calibración causal `C01_120` sobre el CatBoost optimizado para comparación justa frente a `C01_120` de LightGBM.
   - Evaluación posterior de un *ensemble* `LightGBM + CatBoost` (y modelos adicionales pendientes) aprovechando los artefactos ya exportados en `data/experiments/ensemble/`.
