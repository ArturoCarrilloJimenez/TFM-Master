# 01 — LightGBM Quantile Regression (`E01–E03`, `S00–S10`, `P00–P06`, `H00–H02`, `C00–C03`)

> **Cómo leer este documento:** Esta es la guía completa de nuestro modelo principal de referencia (**LightGBM**). Comienza explicando desde cero qué es un árbol de decisión, qué es *Gradient Boosting* y cómo predice cuantiles; después explica el papel de cada hiperparámetro y recorre paso a paso toda la evolución experimental desde `E00` hasta la arquitectura provisional **`S10 + H01 + C01 (W=120)`**.

Los protocolos comunes y las fórmulas generales se detallan en:
- [`Validacion_Temporal.md`](../metodologia/Validacion_Temporal.md) | [`Escaladores_Adaptativos.md`](../metodologia/Escaladores_Adaptativos.md) | [`Optimizacion_Hiperparametros.md`](../metodologia/Optimizacion_Hiperparametros.md) | [`Calibracion_Causal.md`](../metodologia/Calibracion_Causal.md) | [`Metricas_Evaluacion.md`](../metodologia/Metricas_Evaluacion.md)

---

## 1. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Algoritmo y librería** | `lightgbm.LGBMRegressor(objective="quantile", alpha=tau)` |
| **Notebook principal** | [`src/notebooks/modelos/01_exp_lightgbm.ipynb`](../../src/notebooks/modelos/01_exp_lightgbm.ipynb) (Secciones 1–30) |
| **Módulos reutilizables extraídos** | [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py), [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) |
| **Pruebas de regresión** | [`src/test/test_quantile_modules.py`](../../src/test/test_quantile_modules.py) (5/5 tests superados) |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`, 21.132 filas, 55 cols) |
| **Variables predictoras efectivas** | **51** (`FEATURES_HIBRIDO_PROD`: las 52 features de `Gold52` menos `news_sent_date_only_t0` por protocolo PIT estricto; no se usa `ticker` como feature). |
| **Protocolo temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos), semilla `42` |
| **Artefactos de referencia** | `data/experiments/oof_lgbm_hibrido_s10_h01_optuna_reg_gold52.parquet`, `data/experiments/oof_lgbm_hibrido_s10_h01_c01_sym_w120_gold52.parquet`, `data/experiments/optuna_h01_s10_gold52.db`, `data/experiments/ensemble/ensemble_oof_lgbm_hibrido_s10_h01_*.parquet` |
| **Estado** | **Fase experimental cerrada provisionalmente — Referencia principal del TFM** |

> **Nota metodológica obligatoria:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo** y no un test final independiente.

---

## 2. Cómo funciona LightGBM Quantile Regression desde cero

### 2.1. Anatomía de un árbol de decisión

Un **árbol de decisión** es un diagrama de preguntas de «sí o no» encadenadas para clasificar una observación en un grupo homogéneo:

```mermaid
flowchart TD
    R["Nodo raíz (profundidad 0): ¿VIX ayer > 25?"]
    R -- "No" --> H1["Hoja 1 (profundidad 1): día tranquilo → predicción pequeña"]
    R -- "Sí" --> N1["Nodo interno (profundidad 1): ¿Hay earnings hoy?"]
    N1 -- "No" --> H2["Hoja 2 (profundidad 2): día nervioso normal"]
    N1 -- "Sí" --> H3["Hoja 3 (profundidad 2): día de máxima alerta"]
```

- **Nodo:** cada pregunta (ej. `¿vix_close_t1 > 25?`) que divide los datos en dos ramas.
- **Hoja (*leaf*):** los cuadros finales donde ya no se hacen más preguntas. Cada hoja emite un número concreto como predicción.
- **Profundidad (*depth*):** el número máximo de preguntas consecutivas desde el nodo raíz hasta la hoja más lejana. En el dibujo anterior, la profundidad es **2** y el número de hojas es **3** (exactamente la estructura que Optuna eligió unánimemente en `H01`).

### 2.2. Qué es *Gradient Boosting* y cómo aprende progresivamente

Un solo árbol pequeño comete muchos errores. ***Gradient Boosting*** entrena muchos árboles **en cadena**, uno detrás de otro, de modo que **cada árbol nuevo intenta corregir los errores que dejó el conjunto anterior**:

1. Empezamos con una predicción inicial muy simple $\hat{f}_0(x)$ (una constante).
2. Calculamos en qué se equivocó el modelo actual (sus gradientes / residuos).
3. Entrenamos el árbol $m$ para predecir cómo corregir esos errores y sumamos solo una pequeña fracción de su corrección, controlada por la **tasa de aprendizaje** $\eta$ (`learning_rate`):
   $$\hat{f}_m(x) = \hat{f}_{m-1}(x) + \eta \cdot h_m(x)$$
   donde $h_m(x)$ es la salida del árbol $m$.
4. Repetimos el proceso $M$ veces (`n_estimators`, p. ej., 250 árboles). Al dar muchos pasos pequeños en lugar de pocos pasos gigantes, el modelo aprende patrones suaves y reduce el sobreajuste.

### 2.3. Qué hace especial a LightGBM y a la Regresión Cuantílica

- **Crecimiento *leaf-wise* (hoja a hoja):** en lugar de construir todos los niveles del árbol por igual, LightGBM (Ke et al., 2017) expande en cada paso la hoja concreta que más reduce el error. Es muy rápido y preciso, pero si no se le ponen frenos (profundidad y mínimo de datos por hoja), puede crear ramas muy profundas que memorizan ruido.
- **Regresión cuantílica (`objective="quantile"`):** en lugar de predecir el retorno medio, entrenamos **dos modelos LightGBM independientes**:
  - Uno con `alpha=0.10` minimizando la *Pinball Loss* para estimar el límite inferior $q_{10}$.
  - Otro con `alpha=0.90` minimizando la *Pinball Loss* para estimar el límite superior $q_{90}$.
  *(Al entrenarse por separado, no existe una barrera matemática automática contra cruces $q_{10} > q_{90}$, por lo que siempre verificamos explícitamente que haya 0 cruces).*

### 2.4. Guía individual de los hiperparámetros de LightGBM

| Hiperparámetro | Qué controla | Si es demasiado alto | Si es demasiado bajo | Por qué lo evaluamos en el TFM |
|---|---|---|---|---|
| **`max_depth`** | Máximo de preguntas encadenadas por árbol (`-1` = sin límite). | Memoriza combinaciones raras de ruido (*overfitting*). | Árboles demasiado simples (*underfitting*). | Clave para frenar la complejidad en datos financieros ruidosos. |
| **`num_leaves`** | Número máximo de hojas finales por árbol. En un árbol de profundidad $d$, nunca puede haber más de $2^d - 1$ hojas útiles (y $2^d$ en un árbol binario completo; en nuestra acotación estructural usamos $2^d - 1$). | Crea micro-grupos específicos de pocos días pasados. | Limita la capacidad de separar regímenes. | Principal control de capacidad en crecimiento *leaf-wise*. |
| **`min_child_samples`** | Mínimo de observaciones reales exigidas para crear una hoja. | Impide capturar eventos minoritarios (como *earnings*). | Hojas con 10–20 días de historia: estimación muy inestable del cuantil 10 %. | **Crítico en cuantiles:** estimar un percentil 10 % fiable exige al menos ~140–220 datos por hoja. |
| **`reg_alpha` ($L_1$)** | Penaliza los valores de las hojas proporcionalmente a su valor absoluto (puede llevar hojas débiles a 0). | Encoge demasiado las correcciones. | No filtra ruido en hojas poco informativas. | Regularización suave en `H01`/`H02`. |
| **`reg_lambda` ($L_2$)** | Penaliza los valores de las hojas al cuadrado (suaviza predicciones extremas). | Intervalos excesivamente conservadores o rígidos. | Hojas sensibles a un único día extremo. | Regularización suave en `H01`/`H02`. |
| **`min_split_gain`** | Mejora mínima de pérdida exigida para aceptar un nuevo corte. | Bloquea divisiones útiles. | Permite cortes marginales que solo ajustan ruido. | Poda automática de ramas sin señal real. |
| **`learning_rate`** ($\eta$) | Tamaño del paso con el que cada árbol corrige al anterior. | Aprende demasiado rápido y oscila o sobreajusta. | Necesita muchos más árboles para converger. | Fijo en `0.03` en `H01`; explorado en `H02`. |
| **`n_estimators`** ($M$) | Número total de árboles en la cadena. | Sobreajuste acumulado al final del entrenamiento. | El modelo se queda a medio aprender. | Fijo en `250` en `H01`; explorado en `H02`. |
| **`subsample` + `subsample_freq`** | Fracción aleatoria de filas usadas en cada árbol (si `subsample_freq=1`). | Sin aleatoriedad (`1.0`), todos los árboles ven los mismos datos. | Demasiado pocos datos por árbol → alta varianza. | Estabiliza el *boosting* (`0.8` en `H01`; explorado en `H02`). |
| **`colsample_bytree`** | Fracción aleatoria de columnas (features) consideradas en cada árbol. | Unas pocas variables dominan todos los árboles. | Puede omitir variables clave en un árbol. | Diversifica el uso de las 51 features (`0.8` en `H01`). |

---

## 3. Resumen Ejecutivo de la Evolución Experimental (`E00` → `C01_120`)

Todas las cifras siguientes están verificadas sobre los artefactos JSON/Parquet locales en `data/experiments/` para el **periodo completo 2019–2023 (N = 7.548)** y registran **0 cruces de cuantiles**:

| Etapa | ID | Qué cambia en esta etapa | Winkler (bps) | Skill vs `E00` | Cobertura (%) | Error Cal. (pp) | Colas L / H (%) | Anchura Med / P90 (%) | Exc. L / H (bps) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | `E00` | Cuantiles empíricos sin ML | 508,24 | 0,00 % | 75,09 % | −4,91 | 12,57 / 12,33 | 2,26 / 2,33 | 118,44 / 111,72 |
| Base LGBM | `E01` | Solo Mercado (20 vars) | 460,69 | +9,36 % | 73,04 % | −6,96 | — | — | — |
| Base LGBM | `E02` | Mercado + Macro (38 vars) | 470,30 | +7,47 % | 70,72 % | −9,28 | — | — | — |
| Base LGBM | `E03` | Híbrido Prod sin escalar (51 vars) | 458,04 | +9,88 % | 70,99 % | −9,01 | 15,36 / 13,66 | 1,96 / 3,23 | 87,68 / 80,22 |
| Escalado | `S10` (`P00`) | `E03` + Escalador adaptativo `S10` | 438,90 | +13,64 % | 73,17 % | −6,83 | 14,27 / 12,56 | 2,13 / 3,90 | 79,53 / 69,75 |
| HPO Optuna | **`H01`** | **`S10` + Optuna regularización (sin calibrar)** | **431,59** | **+15,08 %** | **78,46 %** | **−1,54** | **11,06 / 10,48** | **2,24 / 4,17** | **82,03 / 69,34** |
| Calibración | **`C01_120`** | **`H01` + Calibración causal simétrica `W=120`** | **429,32** | **+15,53 %** | **80,06 %** | **+0,06** | **10,16 / 9,78** | **2,28 / 4,51** | **78,64 / 63,17** |

> **Lectura honesta del salto `H01 → C01_120` (post-warm-up):** sobre las **6.048 observaciones comunes posteriores al warm-up** (desde `2019-12-30`), `H01` logra **468,41 bps** (Cov 79,33 %) y `C01_120` logra **465,71 bps** (Cov 80,54 %, $\Delta = -2{,}70$ bps, IC95 $L=10$ $[-12{,}4, +5{,}9]$). La mejora en Winkler es **descriptiva (no significativa)**; el valor real de `C01_120` está en estabilizar la cobertura año a año y corregir la subcobertura en `VIX > 25`.

---

## 4. Desarrollo Detallado por Fase Experimental

### 4.1. Fase 1 — Conjuntos de Variables y Regularización Manual (`E01–E03`)

1. **Hipótesis inicial:** añadir variables de mercado, macroeconomía, prensa y documentos SEC mediante LightGBM mejorará los intervalos fijos de `E00`.
2. **Diseño:** Walk-Forward 2019–2023 sin escalar el target, con configuración base (`n_estimators=250`, `learning_rate=0.03`, `max_depth=5`, `num_leaves=15`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`). También se exploraron 3 ajustes manuales de regularización sobre el target bruto (`reg_suave`, `reg_fuerte`, `reg_early_stop`).
3. **Resultados y significancia (`bootstrap_e00_e03_gold52.json`, $L=10$):**
   - `E01` (Mercado, 20 vars): **460,69 bps**, Skill vs `E00` **+9,36 %** (IC95 $[+5{,}39, +12{,}64]$), Cov **73,04 %**.
   - `E02` (Mercado+Macro, 38 vars): **470,30 bps**, Skill **+7,47 %** ($[+3{,}83, +10{,}47]$), Cov **70,72 %**.
   - `E03` (Híbrido, 51 vars): **458,04 bps**, Skill **+9,88 %** ($[+6{,}88, +12{,}46]$), Cov **70,99 %** (−9,01 pp), Train **7,76 s**.
   - `E03` supera significativamente a `E00` y a `E02` ($\Delta = -12{,}27$ bps, $[-18{,}2, -6{,}9]$); frente a `E01` la diferencia ($\Delta = -2{,}66$ bps, $[-11{,}2, +6{,}2]$) no es significativa.
   - Regularización manual sin escalar: `reg_suave` **452,04 bps** (Cov 75,64 %), `reg_early_stop` **456,43 bps** (75,53 %), `reg_fuerte` **456,66 bps** (76,74 %).
4. **Decisión y diagnóstico:** se conserva `E03` (51 variables) como referencia base (`S00`) para no perder las señales de prensa y SEC, pero queda claro el principal problema: **subcobertura severa (70,99 %)** porque el árbol sin escalar no logra adaptarse a saltos extremos de volatilidad.

---

### 4.2. Fase 2 — Escaladores Adaptativos (`S01–S10`)

1. **Hipótesis inicial:** normalizar el target dividiéndolo por una volatilidad causal diaria (`S01–S10`) resolverá la falta de extrapolación de los árboles en crisis (ver [`Escaladores_Adaptativos.md`](../metodologia/Escaladores_Adaptativos.md)).
2. **Diseño:** mismas 51 features, hiperparámetros de `E03`, semilla `42` y folds 2019–2023.
3. **Resultados y significancia frente a `E03` (`bootstrap_scalers_s01_s10_gold52.json`):**

| ID | Fórmula del escalador | Winkler (bps) | $\Delta$ vs `E03` | IC95 $L=10$ (bps) | Sig. | Cov (%) | VIX>25 W / Cov | Earnings W / Cov |
|---|---|---:|---:|---:|:---:|---:|---:|---:|
| `S00` (`E03`) | Sin escalar ($s=1$) | 458,04 | 0,00 | — | — | 70,99 % | — | — |
| **`S10`** | **$(VIX_d + KRE_{rv20} + rv_{5d}) / 3$** | **438,90** | **−19,13** | **$[-40{,}3, -4{,}7]$** | **Sí** | **73,17 %** | **784,07 / 67,74 %** | **1.022,10 / 61,79 %** |
| `S01` | `rv_5d` | 440,23 | −17,81 | $[-39{,}8, -2{,}6]$ | Sí | 71,77 % | — | — |
| `S06` | $0{,}5\,VIX_d + 0{,}5\,rv_{5d}$ | 443,55 | −14,49 | $[-29{,}9, -3{,}6]$ | Sí | 72,32 % | — | — |
| `S04` | $VIX_d$ | 443,98 | −14,05 | $[-28{,}9, -3{,}6]$ | Sí | 72,48 % | — | **962,42 / 65,04 %** |
| `S05` | $0{,}5\,rv_{5d} + 0{,}5\,gk_{20d}$ | 446,73 | −11,31 | Cruza 0 | No | — | — | — |
| `S02` | `overnight_vol_20d` | 447,95 | −10,09 | Cruza 0 | No | 73,49 % | — | — |
| `S08` | $0{,}5\,VIX_b + 0{,}3\,Park_d + 0{,}2\,rv_{5d}$ | 451,92 | −6,12 | Cruza 0 | No | — | — | — |
| `S07` | $VIX_b$ | 454,57 | −3,47 | Cruza 0 | No | — | — | — |
| `S03` | `gk_vol_20d` | 457,32 | −0,72 | Cruza 0 | No | — | — | — |
| `S09` | $\max(VIX_b, Park_d)$ | 460,87 | +2,83 | Cruza 0 | No | — | — | — |

4. **Decisión:** adoptar **`S10`** (mejora significativa en $L=5, 10, 20$, mayor reducción de Winkler con −19,13 bps, Skill vs `E00` +13,64 %). Combina riesgo sistémico (`VIX`), sectorial (`KRE`) e individual (`rv_5d`). Se descartan los escaladores por beta (`S07–S09`) y lentos (`S02`, `S03`, `S05`) por ruido o retardo.

---

### 4.3. Fase 2B — Optimización de Pesos de `S10` (Grid Search + Selección Temporal `S_TEMP`)

1. **Hipótesis inicial:** quizá dar más peso a `rv_5d` o al `VIX` en $s = w_1 VIX_d + w_2 KRE_{rv20} + w_3 rv_{5d}$ funcione mejor que repartir $1/3$ a cada uno.
2. **Diseño:** (A) comparación retrospectiva de 16 combinaciones en rejilla de paso `0.25` + `S10`; (B) selección estrictamente causal (`S_TEMP`) eligiendo los pesos de cada fold externo $Y$ con validación interna en $\{Y-2, Y-1\}$.
3. **Resultados (`bootstrap_s10_weight_opt_gold52.json`):**
   - La superficie es prácticamente plana (las 6 mejores combinaciones están en una franja de solo **1,59 bps**).
   - Mejor combinación retrospectiva (`G07`: 0,25 / 0,25 / 0,50): **437,96 bps** ($\Delta = -0{,}95$ bps vs `S10`, IC95 $[-4{,}6, +2{,}5]$, **no significativo**).
   - Selección temporal causal (`S_TEMP`): **440,44 bps** ($\Delta = +1{,}54$ bps vs `S10`, IC95 $[-2{,}1, +5{,}5]$, Cov **71,82 %** — empeora por ruido al elegir pesos).
   - `S10` vs `S01`: $\Delta = -1{,}32$ bps (IC95 $[-6{,}2, +3{,}5]$, no significativo en Winkler), pero `S10` ofrece **+1,41 pp** de cobertura y **−64,3 bps** en *earnings* sin añadir parámetros ajustables.
4. **Decisión:** **mantener `S10` equiponderado $(1/3, 1/3, 1/3)$** por parsimonia.

---

### 4.4. Fase 3 — Ponderación de Observaciones (`P00–P06`)

1. **Hipótesis inicial:** dar más peso (`sample_weight`, normalizado a media 1 dentro de cada fold) a los días recientes, a los días de crisis (`VIX > 25`) o a los *earnings* podría mejorar la adaptación a estrés.
2. **Resultados (`bootstrap_s10_weights_p01_p06_gold52.json`, $L=10$ vs `P00`):**

| ID | Esquema de ponderación | Winkler (bps) | $\Delta$ vs `P00` | IC95 $L=10$ (bps) | Conclusión |
|---|---|---:|---:|---:|---|
| **`P00`** | **Sin ponderación (`S10`)** | **438,90** | **0,00** | — | **Referencia conservada** |
| `P01` | Decaimiento temporal (*half-life* 5 años) | 436,73 | −2,18 | $[-8{,}5, +2{,}5]$ | No significativo |
| `P02` | Decaimiento temporal (*half-life* 3 años) | 437,50 | −1,41 | $[-8{,}6, +3{,}9]$ | No significativo |
| `P05` | Earnings PIT ($\times 2$) | 439,70 | +0,79 | $[-2{,}3, +3{,}7]$ | No significativo |
| `P03` | `vix_close_t1 > 25` ($\times 2$) | 443,10 | **+4,20** | **$[+0{,}2, +9{,}2]$** | **Empeoramiento significativo** |
| `P06` | Producto `P01 × P04` | 444,47 | **+5,56** | **$[+1{,}3, +9{,}8]$** | **Empeoramiento significativo** |
| `P04` | Adaptativa `S10 / mediana` en $[0{,}5, 2]$ | 445,13 | **+6,23** | **$[+1{,}6, +11{,}6]$** | **Empeoramiento significativo** |

3. **Lección fundamental (muy defendible ante tribunal):** **sobreponderar días volátiles sobre un target ya normalizado por volatilidad (`P03`, `P04`, `P06`) empeora significativamente el modelo**. Como dividir por `S10` ya ha absorbido el tamaño de la volatilidad, volver a multiplicar el peso de esos días «cuenta el estrés dos veces» y sesga los días normales. Se descartan `P01–P06` y se conserva `P00`.

---

### 4.5. Fase 4 — Optimización de Hiperparámetros con Optuna (`H00–H02`)

1. **Hipótesis inicial:** `P00` todavía tiene cobertura baja (73,17 %) porque sigue usando los árboles de `E03` (`max_depth=5`, `num_leaves=15`, `min_child_samples=50`), demasiado complejos para colas del 10 %.
2. **Diseño (validación temporal anidada de 2 años internos `{Y-2, Y-1}`, ver [`Optimizacion_Hiperparametros.md`](../metodologia/Optimizacion_Hiperparametros.md)):**
   - **`H00`:** verificación exacta de `P00` (`|ΔWinkler| = 0,000000`).
   - **`H01` (60 *trials*/fold, `optuna_h01_s10_gold52.db`, coste `486,2 s`):** optimiza únicamente arquitectura y regularización (`max_depth` $\in \{-1, 2..8\}$, `num_leaves` crudo $[4, 31]$ acotado a $\min(\text{num\_leaves}, 2^{\text{max\_depth}}-1)$, `min_child_samples` $\in [20, 220]$, `reg_alpha` y `reg_lambda` $\in [10^{-3}, 10]$ log, `min_split_gain` $\in [0, 0{,}2]$). Fijos: `n_estimators=250, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8`.
   - **`H02` (100 *trials*/fold, `optuna_h02_s10_gold52.db`, coste `769,1 s`):** añade `learning_rate`, `n_estimators`, `colsample_bytree` y `subsample`, encolando `P00` y el mejor `H01` del **mismo fold externo**.
3. **¿Por qué `H01` eligió unánimemente `max_depth = 2` y `num_leaves = 3` (y por qué es buena noticia)?**
   - **Aclaración técnica:** aunque el rango crudo de `num_leaves` empezaba en `4`, al aplicar la regla de coherencia estructural $\min(\text{num\_leaves}, 2^{\text{max\_depth}} - 1)$, cualquier árbol con `max_depth = 2` queda limitado a $2^2 - 1 = 3$ hojas efectivas.
   - **Interpretación intuitiva:** un árbol de profundidad 2 y 3 hojas solo hace **dos preguntas sencillas** por árbol (una interacción de orden 2) y exige entre **140 y 220 datos** en cada hoja (`min_child_samples`). En finanzas, donde el ruido diario es enorme, **un modelo más simple generaliza mejor** porque no memoriza anécdotas pasadas y suma 250 reglas sencillas muy estables.

| Fold | `max_depth` | `num_leaves` (ef.) | `min_child_samples` | `reg_alpha` | `reg_lambda` | `min_split_gain` | Inner Winkler (bps) |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| **2019** | **2** | **3** | 150 | 9,502 | 4,410 | 0,032 | 262,43 |
| **2020** | **2** | **3** | 145 | 0,501 | 0,049 | 0,114 | 271,16 |
| **2021** | **2** | **3** | 140 | 0,014 | 0,293 | 0,006 | 537,19 |
| **2022** | **2** | **3** | 187 | 0,721 | 6,693 | 0,023 | 567,62 |
| **2023** | **2** | **3** | 220 | 0,013 | 0,041 | 0,099 | 386,09 |

4. **Resultados y significancia (`bootstrap_optuna_h00_h02_gold52.json`):**
   - **`H01`:** Winkler **431,59 bps** ($\Delta = -7{,}31$ bps vs `S10`, **significativo** en $L=5$ $[-12{,}8, -2{,}1]$, $L=10$ $[-13{,}2, -1{,}7]$ y $L=20$ $[-13{,}7, -1{,}7]$), **Cobertura 78,46 %** (+5,29 pp), mejora en los **6 bancos** y entrena 3× más rápido (`2,69 s` vs `7,76 s`).
   - **`H02`:** **431,29 bps** ($\Delta = -0{,}30$ bps vs `H01`, IC95 $L=10$ $[-2{,}8, +1{,}8]$, **no significativo**), peor cobertura (77,78 %), +58 % de coste y gran inestabilidad (`max_depth` = `7, 2, 3, 5, 2`).
5. **Decisión:** **adoptar `H01`** como referencia sin calibrar y **descartar `H02`**.

---

### 4.6. Fase 5 — Calibración Causal de Intervalos (`C00–C03`)

1. **Hipótesis inicial:** una capa ligera de calibración causal sobre las predicciones congeladas de `H01` (`C00`) puede corregir las derivas de cobertura entre años sin romper el Winkler (ver [`Calibracion_Causal.md`](../metodologia/Calibracion_Causal.md)).
2. **Resultados — Periodo Completo (N = 7.548) vs. Periodo Común Post-Warm-Up (desde `2019-12-30`, N = 6.048):**

| Variante | Descripción | Full W (bps) | Full Cov (%) | Post-WU W (bps) | $\Delta$ Post-WU vs `C00` | IC95 $L=10$ (Post-WU) | Post-WU Cov (%) |
|---|---|---:|---:|---:|---:|---|---:|
| `C00` (`H01`) | Sin calibrar | 431,59 | 78,46 % | 468,41 | 0,00 | — | 79,33 % |
| **`C01_120`** | **Simétrica `S10`, W=120** | **429,32** | **80,06 %** | **465,71** | **−2,70** | **$[-12{,}4, +5{,}9]$ (No sig.)** | **80,54 %** |
| `C01_250` | Simétrica `S10`, W=250 | 429,93 | 80,22 % | 466,35 | −2,07 | $[-9{,}4, +4{,}2]$ (No sig.) | 81,53 % |
| `C02_250` | Asimétrica `S10`, W=250 | 430,32 | 79,86 % | 466,82 | −1,59 | Cruza 0 (No sig.) | 81,09 % |
| `C02_orig_250` | Asimétrica original, W=250 | 431,29 | 79,48 % | 468,03 | −0,38 | Cruza 0 (No sig.) | 80,61 % |
| `C03_250` | Régimen VIX, W=250 (*fallback* 5,75 %) | 432,86 | 79,69 % | 470,00 | +1,59 | Cruza 0 (No sig.) | 80,87 % |
| `C02_120` | Asimétrica `S10`, W=120 | 433,59 | 79,31 % | 470,58 | +2,17 | Cruza 0 (No sig.) | 79,75 % |

3. **Por qué adoptamos `C01_120` (y conservamos `H01` en paralelo):**
   - **No ensancha a ciegas:** `C01_120` ensancha en el **61,0 %** de las sesiones y **estrecha** en el **39,0 %** (coste adicional: solo **0,49 s**, 0 cruces).
   - **Estabilidad temporal real:** mantiene la cobertura anual en una franja muy estable (**78,2 % / 81,4 % / 78,8 % / 79,9 % / 82,1 %** para 2019–2023) y eleva la cobertura en `VIX > 25` hasta **80,25 %** (Winkler **751,82 bps** post-warm-up) sin dañar días normales (**322,04 bps**, Cov **82,49 %**).
   - **Por qué se descartan `C02` y `C03`:** al estimar cuantiles más extremos (percentil 90 %) o partir la ventana en dos regímenes, aumenta la varianza y empeora el Winkler.

---

## 5. Limitaciones Honestas y Hallazgos Transferibles

1. **Insuficiencia en *earnings*:** aunque `H01` baja el Winkler en *earnings* de 1.497,71 bps (`E00`) a **1.045,72 bps** y sube la cobertura de 29,27 % a **60,98 %**, sigue habiendo un déficit cercano a 19 pp respecto al 80 %. Es la principal limitación abierta del proyecto.
2. **Transferibilidad demostrada:** `S10`, la regularización estructural fuerte y `C01_120` son independientes de LightGBM y ya están empaquetados en [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py).
3. **Preparado para *ensembles*:** tanto `H01` como `C01_120` están exportados en `data/experiments/ensemble/` para combinarse con CatBoost y el resto de familias pendientes.
