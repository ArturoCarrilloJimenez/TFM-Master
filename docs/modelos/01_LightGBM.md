# 01 — LightGBM Quantile Regression (`E01–E03`, `S00–S10`, `P00–P06`, `H00–H02`, `C00–C03`)

Este documento consolida la evolución experimental completa de **LightGBM Quantile Regression** sobre el dataset `Gold52`, desde las pruebas iniciales de conjuntos de variables hasta la arquitectura final provisional **`S10 + H01 + C01 (W=120)`**.

Los fundamentos comunes, fórmulas y protocolos transversales se encuentran centralizados en:
- [`Validacion_Temporal.md`](../metodologia/Validacion_Temporal.md)
- [`Escaladores_Adaptativos.md`](../metodologia/Escaladores_Adaptativos.md)
- [`Optimizacion_Hiperparametros.md`](../metodologia/Optimizacion_Hiperparametros.md)
- [`Calibracion_Causal.md`](../metodologia/Calibracion_Causal.md)
- [`Metricas_Evaluacion.md`](../metodologia/Metricas_Evaluacion.md)

---

## 1. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Algoritmo y librería** | `lightgbm.LGBMRegressor(objective="quantile", alpha=tau)` |
| **Notebook principal** | [`src/notebooks/modelos/01_exp_lightgbm.ipynb`](../../src/notebooks/modelos/01_exp_lightgbm.ipynb) (Secciones 1–30) |
| **Módulos reutilizables extraídos** | [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py), [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) |
| **Pruebas de regresión** | [`src/test/test_quantile_modules.py`](../../src/test/test_quantile_modules.py) (5/5 tests superados) |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`, 21.132 filas, 55 cols) |
| **Variables predictoras efectivas** | **51** (`FEATURES_HIBRIDO_PROD`): las 52 features de `Gold52` excepto `news_sent_date_only_t0` (excluida por diseño PIT estricto). No se utiliza `ticker` como feature categórica. |
| **Protocolo temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos), semilla `42` |
| **Artefactos de referencia** | `data/experiments/oof_lgbm_hibrido_s10_h01_optuna_reg_gold52.parquet`, `data/experiments/oof_lgbm_hibrido_s10_h01_c01_sym_w120_gold52.parquet`, `data/experiments/optuna_h01_s10_gold52.db`, `data/experiments/ensemble/ensemble_oof_lgbm_hibrido_s10_h01_*.parquet` |
| **Estado** | **Fase experimental cerrada provisionalmente — Referencia principal del TFM** |

> **Nota metodológica obligatoria:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo**, al haberse utilizado de forma iterativa para seleccionar escalador, regularización y calibrador. No constituyen un test final independiente.

---

## 2. Fundamento Teórico de LightGBM Quantile Regression

LightGBM (Ke et al., 2017) construye un conjunto aditivo de árboles de decisión mediante *Gradient Boosted Decision Trees* (GBDT) con crecimiento *leaf-wise* (expande la hoja que ofrece mayor reducción de pérdida en cada paso) y discretización basada en histogramas.

Para regresión cuantílica ($\tau \in \{0.10, 0.90\}$), se entrenan **dos modelos independientes** minimizando la pérdida *pinball* $\rho_\tau(y - \hat{q})$:
- El gradiente respecto a la predicción $\hat{q}$ es constante por tramos: $-\tau$ si $y > \hat{q}$ y $(1 - \tau)$ si $y < \hat{q}$.
- El hessiano formal es nulo en casi todo punto, por lo que LightGBM utiliza un hessiano constante unitario en las divisiones y ajusta el valor óptimo de cada hoja al cuantil $\tau$ empírico ponderado de los residuos de esa hoja.

### Implicaciones prácticas en finanzas

1. **Riesgo de sobreajuste por crecimiento *leaf-wise*:** Con baja relación señal/ruido (retornos *overnight*), árboles profundos o con pocas observaciones por hoja memorizan eventos extremos puntuales y producen intervalos sistemáticamente estrechos (subcobertura).
2. **Dificultad de extrapolación multiplicativa:** Los árboles particionan el espacio con aproximaciones constantes a trozos. En crisis extremas (p. ej. marzo de 2020), si la volatilidad supera el máximo histórico de entrenamiento, un árbol sin escalado queda acotado por los valores de sus hojas extremas.
3. **Ausencia de garantía estructural de no-cruce:** Al entrenar `q10` y `q90` por separado, teóricamente es posible que $\hat{q}_{10} > \hat{q}_{90}$, por lo que es obligatorio monitorizar cruces en cada experimento y nunca corregirlos silenciosamente.

---

## 3. Resumen Ejecutivo de la Evolución Experimental (`E00` → `C01_120`)

Todos los resultados de la tabla siguiente están verificados directamente sobre los artefactos JSON/Parquet locales en `data/experiments/` para el **periodo completo 2019–2023 (N = 7.548)** y presentan **0 cruces de cuantiles**:

| Etapa | ID | Descripción | Winkler (bps) | Skill vs E00 (%) | Cobertura (%) | Error Cal. (pp) | Cola L / H (%) | Anchura Med / P90 (%) | Exc. L / H (bps) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `E00` | Cuantiles empíricos expansivos | 508,24 | 0,00 % | 75,09 % | −4,91 | 12,57 / 12,33 | 2,26 / 2,33 | 118,44 / 111,72 |
| Base LGBM | `E01` | Solo Mercado (20 vars) | 460,69 | +9,36 % | 73,04 % | −6,96 | — | — | — |
| Base LGBM | `E02` | Mercado + Macro (38 vars) | 470,30 | +7,47 % | 70,72 % | −9,28 | — | — | — |
| Base LGBM | `E03` | Híbrido Prod sin escalar (51 vars) | 458,04 | +9,88 % | 70,99 % | −9,01 | 15,36 / 13,66 | 1,96 / 3,23 | 87,68 / 80,22 |
| Escalado | `S10` (`P00`) | `E03` + Escalador híbrido `S10` | 438,90 | +13,64 % | 73,17 % | −6,83 | 14,27 / 12,56 | 2,13 / 3,90 | 79,53 / 69,75 |
| HPO Optuna | **`H01`** | **`S10` + Optuna regularización (sin calibrar)** | **431,59** | **+15,08 %** | **78,46 %** | **−1,54** | **11,06 / 10,48** | **2,24 / 4,17** | **82,03 / 69,34** |
| Calibración | **`C01_120`** | **`H01` + Calibración causal simétrica `W=120`** | **429,32** | **+15,53 %** | **80,06 %** | **+0,06** | **10,16 / 9,78** | **2,28 / 4,51** | **78,64 / 63,17** |

> **Nota sobre periodo post-warm-up (C01_120 vs H01):** Sobre las **6.048 observaciones comunes posteriores al warm-up** (desde `2019-12-30`), `H01` registra **468,41 bps** (Cov 79,33 %) y `C01_120` registra **465,71 bps** (Cov 80,54 %, $\Delta = -2,70$ bps, IC95 $L=10$ $[-12,4, +5,9]$, **no significativo en Winkler**, pero mejora sustancialmente la estabilidad temporal de cobertura).

---

## 4. Desarrollo Detallado por Fase Experimental

### 4.1. Fase 1 — Baselines, Conjuntos de Variables y Regularización Inicial (`E01–E03` y pruebas de regularización)

1. **Hipótesis inicial:** Incorporar señales de mercado, macroeconomía, noticias financieras y filings SEC mediante LightGBM Quantile Regression mejora sustancialmente los intervalos estáticos de `E00`.
2. **Fundamento metodológico:** Walk-Forward expansivo 2019–2023 sin escalado de target ([`Validacion_Temporal.md`](../metodologia/Validacion_Temporal.md)).
3. **Diseño experimental:** Se evaluaron tres bloques de variables (`E01` Mercado 20 vars, `E02` Mercado+Macro 38 vars, `E03` Híbrido 51 vars) con configuración base (`n_estimators=250`, `learning_rate=0.03`, `max_depth=5`, `num_leaves=15`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`, `random_state=42`). Adicionalmente se ejecutaron variantes exploratorias de regularización manual sobre el target sin escalar (`reg_suave`, `reg_fuerte`, `reg_early_stop`).
4. **Resultados cuantitativos:**
   - `E01`: Winkler **460,69 bps**, Skill vs `E00` **+9,36 %** (IC95 $L=10$: $[+5,39, +12,64]$), Cov **73,04 %**.
   - `E02`: Winkler **470,30 bps**, Skill vs `E00` **+7,47 %** (IC95 $L=10$: $[+3,83, +10,47]$), Cov **70,72 %**.
   - `E03`: Winkler **458,04 bps**, Skill vs `E00` **+9,88 %** (IC95 $L=10$: $[+6,88, +12,46]$), Cov **70,99 %** (−9,01 pp), tiempo de entrenamiento **7,76 s**.
   - Regularización manual sobre target sin escalar: `reg_suave` **452,04 bps** (Cov 75,64 %), `reg_early_stop` **456,43 bps** (Cov 75,53 %), `reg_fuerte` **456,66 bps** (Cov 76,74 %).
5. **Significancia estadística (bootstrap pareado `bootstrap_e00_e03_gold52.json`, $L=10$):**
   - `E01`, `E02` y `E03` superan de forma **estadísticamente significativa** a `E00`.
   - `E03` supera significativamente a `E02` ($\Delta = -12,27$ bps, IC95 $[-18,2, -6,9]$).
   - `E03` frente a `E01`: $\Delta = -2,66$ bps (IC95 $[-11,2, +6,2]$, **no significativo**).
6. **Decisiones adoptadas:** Mantener `E03` (51 features híbridas) como referencia base sin escalar (`S00`) para conservar la información de eventos (prensa y SEC) y evaluar su aprovechamiento bajo normalización de volatilidad y regularización sistemática.
7. **Alternativas descartadas y motivos:** Se descartó ajustar regularización manualmente sin escalado previo, ya que el problema dominante de `E03` era la subcobertura severa (−9,01 pp) y la incapacidad de extrapolar volatilidad en 2020.
8. **Limitaciones:** Fuerte subcobertura en `E03` (70,99 %), especialmente durante estrés sistémico y *earnings*.
9. **Hallazgo transferible:** Sin escalado adaptativo ni regularización estructural estricta, los árboles *leaf-wise* sobreajustan la anchura en periodos de calma y sufren en saltos de volatilidad.

---

### 4.2. Fase 2 — Escaladores Adaptativos (`S01–S10`)

1. **Hipótesis inicial:** Normalizar el target $z_{i,t} = y_{i,t} / s_{i,t}$ con un factor de escala $s_{i,t} > 0$ estrictamente PIT permite que los árboles aprendan la forma condicional de los cuantiles estandarizados y recuperen automáticamente la escala multiplicativa de volatilidad en periodos de crisis.
2. **Fundamento metodológico:** Definiciones exactas de `S00–S10`, transformación directa/inversa y suelo de escala $\epsilon = 10^{-4}$ en [`Escaladores_Adaptativos.md`](../metodologia/Escaladores_Adaptativos.md).
3. **Diseño experimental:** Se congelaron las 51 features, hiperparámetros de `E03`, semilla `42` y folds Walk-Forward 2019–2023. Se evaluaron 10 escaladores (`S01–S10`) frente a `E03` (`S00`).
4. **Resultados cuantitativos y significancia frente a `E03` (`bootstrap_scalers_s01_s10_gold52.json`):**

| ID | Definición | Winkler (bps) | $\Delta$ vs `E03` (bps) | IC95 $L=10$ (bps) | Sig. | Cov (%) | VIX>25 W / Cov | Earnings W / Cov |
|---|---|---:|---:|---:|:---:|---:|---:|---:|
| `S00` (`E03`) | Sin escalar ($s=1$) | 458,04 | 0,00 | — | — | 70,99 % | — | — |
| **`S10`** | **$(VIX_d + KRE_{rv20} + rv_{5d}) / 3$** | **438,90** | **−19,13** | **$[-40,3, -4,7]$** | **Sí** | **73,17 %** | **784,07 / 67,74 %** | **1.022,10 / 61,79 %** |
| `S01` | `rv_5d` | 440,23 | −17,81 | $[-39,8, -2,6]$ | Sí | 71,77 % | — | — |
| `S06` | $0.5 \cdot VIX_d + 0.5 \cdot rv_{5d}$ | 443,55 | −14,49 | $[-29,9, -3,6]$ | Sí | 72,32 % | — | — |
| `S04` | $VIX_d$ | 443,98 | −14,05 | $[-28,9, -3,6]$ | Sí | 72,48 % | — | **962,42 / 65,04 %** |
| `S05` | $0.5 \cdot rv_{5d} + 0.5 \cdot gk_{20d}$ | 446,73 | −11,31 | Cruza 0 | No | — | — | — |
| `S02` | `overnight_vol_20d` | 447,95 | −10,09 | Cruza 0 | No | 73,49 % | — | — |
| `S08` | $0.5 \cdot VIX_b + 0.3 \cdot Park_d + 0.2 \cdot rv_{5d}$ | 451,92 | −6,12 | Cruza 0 | No | — | — | — |
| `S07` | $VIX_b$ | 454,57 | −3,47 | Cruza 0 | No | — | — | — |
| `S03` | `gk_vol_20d` | 457,32 | −0,72 | Cruza 0 | No | — | — | — |
| `S09` | $\max(VIX_b, Park_d)$ | 460,87 | +2,83 | Cruza 0 | No | — | — | — |

5. **Significancia estadística:** Cuatro escaladores (`S10`, `S01`, `S06`, `S04`) logran mejoras **estadísticamente significativas** frente a `E03` de forma consistente en $L=5, 10$ y $20$. `S10` obtiene el menor Winkler global (**438,90 bps**, Skill vs `E00` **+13,64 %**).
6. **Decisiones adoptadas:** Adoptar **`S10`** como escalador adaptativo de referencia. Combina tres capas complementarias de riesgo en unidades homogéneas de volatilidad diaria decimal: sistémico ($VIX_d$), sectorial bancario ($KRE_{rv20}$) e idiosincrático ($rv_{5d}$).
7. **Alternativas descartadas y motivos:** Los escaladores multiplicados por beta (`S07`, `S08`, `S09`) y los de ventana lenta o intradía pura (`S02`, `S03`, `S05`) introducen ruido o retardo y no alcanzan significancia estadística (`S09` incluso empeora a `E03`).
8. **Limitaciones:** Aunque `S10` reduce drásticamente el error en crisis, la cobertura global sigue en 73,17 % (−6,83 pp) porque los hiperparámetros de `E03` siguen sobreajustando.
9. **Hallazgo transferible:** El escalado híbrido `S10` es agnóstico al algoritmo y transferible directamente a otras familias (confirmado posteriormente en `02_CatBoost.md`).

---

### 4.3. Fase 2B — Optimización de Pesos del Escalador `S10` (Grid Search + Selección Temporal `S_TEMP`)

1. **Hipótesis inicial:** Optimizar los pesos $(w_1, w_2, w_3)$ en el símplex ($w_j \ge 0, \sum w_j = 1$) de $s = w_1 VIX_d + w_2 KRE_{rv20} + w_3 rv_{5d}$ podría mejorar el equilibrio equiponderado $(1/3, 1/3, 1/3)$ de `S10`.
2. **Diseño experimental:**
   - **Análisis descriptivo retrospectivo:** Grid Search de 15 combinaciones con paso $0.25$ más `S10` (16 combinaciones totales), reutilizando OOF de `S01`, `S04`, `S06` y `S10`.
   - **Selección temporal causal (`S_TEMP`):** En cada fold externo $Y$, selección de pesos mediante validación interna walk-forward sobre los dos años previos $\{Y-2, Y-1\}$ minimizando Winkler medio, reentrenando después con todo el periodo permitido. Artefactos: `internal_val_2017_2018_s10_grid_gold52.json`, `metrics_lgbm_hibrido_s10_weights_temporal_gold52.json`, `bootstrap_s10_weight_opt_gold52.json`.
3. **Resultados cuantitativos y significancia:**
   - **Superficie de pérdida plana:** Las 6 mejores combinaciones retrospectivas se encuentran dentro de una franja de apenas **1,59 bps**.
   - **Mejor combinación retrospectiva (`G07`: 0,25 / 0,25 / 0,50):** Winkler **437,96 bps** ($\Delta = -0,95$ bps vs `S10`, IC95 $L=10$ $[-4,6, +2,5]$, **no significativo**).
   - **Selección temporal causal (`S_TEMP`):** Winkler **440,44 bps** ($\Delta = +1,54$ bps vs `S10`, IC95 $L=10$ $[-2,1, +5,5]$, Cov **71,82 %**, empeora descriptivamente a `S10` por varianza de selección).
   - **Contraste `S10` vs `S01`:** $\Delta = -1,32$ bps (IC95 $L=10$ $[-6,2, +3,5]$, no significativo en Winkler global), pero `S10` aporta **+1,41 pp** de cobertura global y **−64,3 bps** en *earnings* sin añadir parámetros ajustables.
4. **Decisión adoptada:** **Conservar `S10` equiponderado fijo** $(1/3, 1/3, 1/3)$ por principio de parsimonia y robustez fuera de muestra. Se descartan tanto los pesos ajustados retrospectivamente como `S_TEMP`.

---

### 4.4. Fase 3 — Ponderación de Observaciones (`P00–P06`)

1. **Hipótesis inicial:** Asignar mayor peso (`sample_weight`, normalizado a media 1 dentro de cada fold de entrenamiento) a observaciones recientes, de alta volatilidad o de *earnings* podría mejorar la adaptación a cambios de régimen y episodios de estrés.
2. **Diseño experimental:** Sobre `P00` (`S10` sin ponderar, reutilizando OOF) se evaluaron seis esquemas calculados exclusivamente con información PIT dentro de cada fold:
   - `P01`: Decaimiento temporal exponencial $w = 2^{-\text{antigüedad}/5}$ (*half-life* 5 años).
   - `P02`: Decaimiento temporal exponencial con *half-life* 3 años.
   - `P03`: Peso doble ($2\times$) cuando `vix_close_t1 > 25`.
   - `P04`: Ponderación adaptativa proporcional a `S10 / mediana_fold(S10)` acotada a $[0.5, 2.0]$.
   - `P05`: Peso doble ($2\times$) en días de *earnings* identificables antes del *cutoff* PIT.
   - `P06`: Producto `P01 × P04`.
3. **Resultados cuantitativos y significancia (`bootstrap_s10_weights_p01_p06_gold52.json`, $L=10$ vs `P00`):**

| ID | Esquema de ponderación | Winkler (bps) | $\Delta$ vs `P00` (bps) | IC95 $L=10$ (bps) | Significancia |
|---|---|---:|---:|---:|:---:|
| **`P00`** | **Sin ponderación (`S10`)** | **438,90** | **0,00** | — | **Referencia** |
| `P01` | Decaimiento temporal HL=5 años | 436,73 | −2,18 | $[-8,5, +2,5]$ | No significativo |
| `P02` | Decaimiento temporal HL=3 años | 437,50 | −1,41 | $[-8,6, +3,9]$ | No significativo |
| `P05` | Earnings PIT ($\times 2$) | 439,70 | +0,79 | $[-2,3, +3,7]$ | No significativo |
| `P03` | `vix_close_t1 > 25` ($\times 2$) | 443,10 | **+4,20** | **$[+0,2, +9,2]$** | **Empeoramiento sig.** |
| `P06` | Producto `P01 × P04` | 444,47 | **+5,56** | **$[+1,3, +9,8]$** | **Empeoramiento sig.** |
| `P04` | Adaptativa `S10` acotada $[0.5, 2]$ | 445,13 | **+6,23** | **$[+1,6, +11,6]$** | **Empeoramiento sig.** |

4. **Decisiones adoptadas:** **Descartar todos los esquemas de ponderación (`P01–P06`) y conservar `P00` sin ponderar.**
5. **Hallazgo crítico transferible:** **Sobreponderar la volatilidad sobre un target ya normalizado por volatilidad (`P03`, `P04`, `P06`) deteriora significativamente el Winkler Score** (+4,20 a +6,23 bps). Al haber dividido $y$ por `S10`, la heterocedasticidad de primer orden ya está absorbida; volver a multiplicar la importancia de los días volátiles distorsiona la estimación de cuantiles en días normales y sesga la pérdida global.

---

### 4.5. Fase 4 — Optimización de Hiperparámetros y Regularización con Optuna (`H00–H02`)

1. **Hipótesis inicial:** La subcobertura persistente de `P00` (73,17 %) responde en gran medida a un exceso de capacidad de los árboles heredados de `E03` (`max_depth=5`, `num_leaves=15`, `min_child_samples=50`). Optimizar sistemáticamente la complejidad y regularización mediante validación temporal anidada reducirá el sobreajuste y mejorará simultáneamente Winkler y cobertura.
2. **Fundamento metodológico:** Validación temporal anidada (años internos $\{Y-2, Y-1\}$ para cada fold externo $Y$), función objetivo Winkler en escala original tras invertir `S10` y muestreador TPE — ver [`Optimizacion_Hiperparametros.md`](../metodologia/Optimizacion_Hiperparametros.md).
3. **Diseño experimental y espacios de búsqueda:**
   - **`H00` (Verificación):** Reproducción exacta de `P00` (`|ΔWinkler| = 0,000000 bps`).
   - **`H01` (Arquitectura y regularización — 60 trials/fold, `optuna_h01_s10_gold52.db`, coste total `486,2 s`):** Optimiza `max_depth` $\in \{-1, 2, 3, 4, 5, 6, 7, 8\}$, `num_leaves` (rango crudo $[4, 31]$ acotado efectivamente a $\min(\text{num\_leaves}, 2^{\text{max\_depth}} - 1)$ cuando $\text{max\_depth} > 0$), `min_child_samples` $\in [20, 220]$, `reg_alpha` $\in [10^{-3}, 10]$ (log), `reg_lambda` $\in [10^{-3}, 10]$ (log) y `min_split_gain` $\in [0.0, 0.2]$. Se mantienen fijos `n_estimators=250`, `learning_rate=0.03`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`. Configuración `P00` encolada como trial de referencia.
   - **`H02` (Espacio ampliado — 100 trials/fold, `optuna_h02_s10_gold52.db`, coste total `769,1 s`):** Añade `learning_rate`, `n_estimators`, `colsample_bytree` y `subsample` (con `subsample_freq=1`). Se encolan `P00` y el mejor trial de `H01` del mismo fold externo (sin transferir información futura).
4. **Aclaración explícita sobre `num_leaves = 3` en `H01`:** En la auditoría previa el rango crudo de búsqueda de `num_leaves` comenzaba en `4`. Al incluir `max_depth = 2` como valor admisible y aplicar la restricción de coherencia estructural $\text{num\_leaves}_{\text{ef}} = \min(\text{num\_leaves}_{\text{crudo}}, 2^{\text{max\_depth}} - 1)$, cualquier árbol de profundidad 2 queda acotado a un máximo de $2^2 - 1 = 3$ hojas efectivas (un nodo raíz y un único corte adicional).
5. **Hiperparámetros efectivos seleccionados por fold en `H01` (`optuna_summary_h01_gold52.json`):**

| Fold | `max_depth` | `num_leaves` (ef.) | `min_child_samples` | `reg_alpha` | `reg_lambda` | `min_split_gain` | Inner Winkler (bps) |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| **2019** | **2** | **3** | 150 | 9,502 | 4,410 | 0,032 | 262,43 |
| **2020** | **2** | **3** | 145 | 0,501 | 0,049 | 0,114 | 271,16 |
| **2021** | **2** | **3** | 140 | 0,014 | 0,293 | 0,006 | 537,19 |
| **2022** | **2** | **3** | 187 | 0,721 | 6,693 | 0,023 | 567,62 |
| **2023** | **2** | **3** | 220 | 0,013 | 0,041 | 0,099 | 386,09 |

En contraste, `H02` mostró **inestabilidad estructural severa** entre folds (`max_depth` = `7, 2, 3, 5, 2`; `num_leaves` = `18, 3, 7, 9, 3`; `n_estimators` = `180, 240, 310, 80, 280`), indicativa de sobreajuste a la ventana interna de 2 años.

6. **Resultados cuantitativos y significancia (`bootstrap_optuna_h00_h02_gold52.json`):**

| Modelo | Winkler (bps) | $\Delta$ vs `S10` (bps) | IC95 $L=10$ vs `S10` | Cov (%) | Colas L / H (%) | Anchura Med / P90 (%) | Train / Infer (s) | Coste Optuna (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `H00` (`P00`) | 438,90 | 0,00 | — | 73,17 % | 14,27 / 12,56 | 2,13 / 3,90 | 7,76 / — | 0,0 |
| **`H01`** | **431,59** | **−7,31** | **$[-13,2, -1,7]$ (Sí)** | **78,46 %** | **11,06 / 10,48** | **2,24 / 4,17** | **2,69 / 0,05** | **486,2** |
| `H02` | 431,29 | −7,61 | — (vs `H01`: −0,30, $[-2,8, +1,8]$, No) | 77,78 % | — | — | — | 769,1 |

- `H01` supera a `S10` de forma **estadísticamente significativa** en las tres longitudes de bloque: $L=5$ ($[-12,8, -2,1]$), $L=10$ ($[-13,2, -1,7]$) y $L=20$ ($[-13,7, -1,7]$).
- `H01` mejora el Winkler Score en los **6 bancos** respecto a `S10`, reduce el tiempo de entrenamiento casi 3 veces (`2,69 s` frente a `7,76 s`) por la simplicidad de los árboles y eleva la cobertura en +5,29 pp hasta **78,46 %** (error de calibración de apenas **−1,54 pp**).
- `H02` no aporta mejora significativa frente a `H01` ($\Delta = -0,30$ bps, IC95 $[-2,8, +1,8]$), pierde 0,68 pp de cobertura, aumenta el coste computacional en +58 % y produce hiperparámetros erráticos.

7. **Decisión adoptada:** **Adoptar `H01` como modelo base optimizado sin calibrar y descartar `H02`.**
8. **Hallazgo transferible:** En retornos *overnight* normalizados por `S10`, la relación señal/ruido favorece **regularización estructural fuerte** (árboles muy poco profundos y hojas grandes, `min_child_samples` en $[140, 220]$).

---

### 4.6. Fase 5 — Calibración Causal de Intervalos (`C00–C03`)

1. **Hipótesis inicial:** Aunque `H01` ya alcanza 78,46 % de cobertura global, presenta deriva temporal entre años (subcobertura en shocks como 2020 y leve sobrecobertura en 2023). Una calibración causal móvil inspirada en *Conformalized Quantile Regression* (CQR) en el espacio normalizado `S10` puede estabilizar la cobertura en torno al 80 % permitiendo tanto ensanchar como estrechar intervalos sin fuga temporal.
2. **Fundamento metodológico:** Protocolo causal día a día agrupando los 6 bancos, espacio normalizado `S10` vs original, warm-up explícito sin datos futuros y ausencia de garantías automáticas de cobertura finita por dependencia temporal — ver [`Calibracion_Causal.md`](../metodologia/Calibracion_Causal.md).
3. **Diseño experimental:** Predicciones OOF de `H01` congeladas (`C00`). Al no existir OOF pre-2019, se aplica un **warm-up explícito** de $W$ sesiones en el que se emiten las predicciones sin calibrar. Se evaluaron:
   - `C01_120` y `C01_250`: Calibración móvil **simétrica** en espacio `S10` ($W = 120$ y $W = 250$).
   - `C02_120` y `C02_250`: Calibración móvil **asimétrica** por colas en espacio `S10` ($W = 120$ y $W = 250$).
   - `C02_orig_250`: Contraste asimétrico en espacio original del target ($W = 250$).
   - `C03_250`: Calibración asimétrica condicionada a régimen (`VIX <= 25` vs `VIX > 25`, $W = 250$, mínimo 30 fechas con *fallback* global + *shrinkage* conservador; uso efectivo de *fallback*: `5,75 %`).
4. **Resultados cuantitativos — Distinción obligatoria entre Periodo Completo y Post-Warm-Up:**

#### A. Periodo Completo 2019–2023 (N = 7.548; incluye warm-up sin calibrar)

| Variante | Winkler (bps) | Skill vs `E00` | Cobertura (%) | Error Cal. (pp) | Colas L / H (%) | Anchura Med / P90 (%) | Exc. L / H (bps) | Cruces |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C00` (`H01`) | 431,59 | +15,08 % | 78,46 % | −1,54 | 11,06 / 10,48 | 2,24 / 4,17 | 82,03 / 69,34 | 0 |
| **`C01_120` (Sym `S10`, W=120)** | **429,32** | **+15,53 %** | **80,06 %** | **+0,06** | **10,16 / 9,78** | **2,28 / 4,51** | **78,64 / 63,17** | **0** |
| `C01_250` (Sym `S10`, W=250) | 429,93 | +15,41 % | 80,22 % | +0,22 | — | — | — | 0 |
| `C02_250` (Asym `S10`, W=250) | 430,32 | +15,33 % | 79,86 % | −0,14 | — | — | — | 0 |
| `C02_orig_250` (Asym orig, W=250) | 431,29 | +15,14 % | 79,48 % | −0,52 | — | — | — | 0 |
| `C03_250` (Régimen VIX, W=250) | 432,86 | +14,83 % | 79,69 % | −0,31 | — | — | — | 0 |
| `C02_120` (Asym `S10`, W=120) | 433,59 | +14,69 % | 79,31 % | −0,69 | — | — | — | 0 |

#### B. Periodo Común Post-Warm-Up (desde `2019-12-30`, N = 6.048 observaciones exactamente alineadas)

| Variante | Winkler (bps) | $\Delta$ vs `C00` (bps) | IC95 $L=10$ (bps) | Sig. en Winkler | Cobertura (%) |
|---|---:|---:|---:|:---:|---:|
| `C00` (`H01`) | 468,41 | 0,00 | — | — | 79,33 % |
| **`C01_120`** | **465,71** | **−2,70** | **$[-12,4, +5,9]$** | **No** | **80,54 %** |
| `C01_250` | 466,35 | −2,07 | $[-9,4, +4,2]$ | No | 81,53 % |
| `C02_250` | 466,82 | −1,59 | Cruza 0 | No | 81,09 % |
| `C02_orig_250` | 468,03 | −0,38 | Cruza 0 | No | 80,61 % |
| `C03_250` | 470,00 | +1,59 | Cruza 0 | No | 80,87 % |
| `C02_120` | 470,58 | +2,17 | Cruza 0 | No | 79,75 % |

5. **Significancia estadística y comportamiento adaptativo (`bootstrap_calibration_c00_c03_*.json`):**
   - **Honestidad estadística:** La mejora de Winkler de `C01_120` frente a `C00` (−2,70 bps post-warm-up, IC95 $[-12,4, +5,9]$) es **descriptiva y no estadísticamente significativa** en Winkler.
   - **Estabilidad temporal y capacidad bidireccional:** `C01_120` añade un coste computacional despreciable (**0,49 s**), **ensancha** los intervalos en el **61,0 %** de las sesiones y los **estrecha** en el **39,0 %** (confirmando que no logra el 80 % ensanchando indiscriminadamente). Estabiliza la cobertura anual en una banda estrecha (**78,2 % / 81,4 % / 78,8 % / 79,9 % / 82,1 %** para 2019–2023), corrige la subcobertura en `VIX > 25` (alcanza **80,25 %** con Winkler **751,82 bps** post-warm-up) y mantiene un comportamiento sólido en días normales (**322,04 bps**, Cov **82,49 %**).
   - **Por qué se descartan `C02` y `C03`:** Estimar cuantiles extremos del 90 % por separado (`C02_120`) o subdividir la ventana en regímenes (`C03_250`) reduce el tamaño muestral efectivo por cola y aumenta la varianza de la corrección, empeorando el Winkler frente a la formulación simétrica `C01_120`.
6. **Decisión adoptada:** **Adoptar `C01_120` como calibrador causal provisional de LightGBM**, manteniendo siempre **`H01` sin calibrar** como referencia independiente para comparaciones justas entre algoritmos base.

---

## 5. Arquitectura Final Provisional y Desgloses Clave

La configuración de referencia provisional de LightGBM queda definida por:
- **Features:** 51 variables (`FEATURES_HIBRIDO_PROD` de `Gold52`).
- **Escalador:** `S10` equiponderado ($(VIX_d + KRE_{rv20} + rv_{5d}) / 3$, suelo $10^{-4}$).
- **Ponderación:** Ninguna (`P00`).
- **Hiperparámetros:** `H01` por fold externo mediante Optuna TPE y validación temporal anidada (`max_depth=2`, `num_leaves=3`, `min_child_samples` en $[140, 220]$).
- **Calibración:** `C01_120` (simétrica en espacio `S10`, ventana móvil de 120 sesiones, warm-up explícito).

### Desempeño en regímenes clave (`H01` vs `C01_120`)

| Régimen | `H01` (Full) W / Cov | `C01_120` (Post-WU) W / Cov | Observación |
|---|---|---|---|
| **Días normales** | 311,25 bps / 80,91 % | 322,04 bps / 82,49 % | Bien calibrado, sin deterioro injustificado |
| **VIX > 25** | 759,00 bps / 74,95 % | **751,82 bps / 80,25 %** | La calibración corrige la subcobertura en crisis |
| **Earnings** | 1.045,72 bps / 60,98 % | Subcobertura persistente | **Principal limitación pendiente** |

---

## 6. Limitaciones y Hallazgos Transferibles

### Limitaciones confirmadas
1. **Insuficiencia en días de *earnings*:** Aunque el pipeline reduce el Winkler en *earnings* desde 1.497,71 bps (`E00`) hasta ~1.045 bps (`H01`) y sube la cobertura del 29,27 % al 60,98 %, sigue existiendo un déficit cercano a 19 pp respecto al 80 % nominal. Los saltos discretos de resultados trimestrales no se capturan únicamente mediante volatilidad realizada/implícita previa ni mediante un calibrador móvil genérico.
2. **Evidencia de desarrollo:** Toda la secuencia `S10 → H01 → C01_120` se validó sobre el mismo panel OOF 2019–2023 y requerirá validación independiente posterior.
3. **Ausencia de garantía conformal clásica:** La dependencia serial y transversal entre los 6 bancos impide invocar el teorema de intercambiabilidad de CQR.

### Hallazgos transferibles a otras familias de modelos
1. **Reutilización directa de `S10` y `C01_120`:** Ambos componentes están encapsulados de forma agnóstica al modelo en [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py).
2. **Regularización estructural agresiva:** Cualquier modelo de árboles o no lineal sobre `Gold52` debe priorizar profundidad reducida y regularización fuerte antes de explorar arquitecturas complejas.
3. **No sobreponderar volatilidad tras escalar:** Confirmado como contraproducente (`P03`, `P04`, `P06`).
4. **Potencial de *ensembles*:** Las predicciones OOF de `H01` y `C01_120` ya se encuentran exportadas bajo el esquema común en `data/experiments/ensemble/` para su combinación futura con CatBoost, XGBoost, LightGBM-LSS, NGBoost, QRF, GJR-GARCH y Quantile GAM.
