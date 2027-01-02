# 02 — CatBoost Quantile Regression (`CB00–CB03`)

> **Cómo leer este documento:** Aquí explicamos desde cero qué diferencia a **CatBoost** de LightGBM (sus **árboles simétricos** y su modo conjunto **MultiQuantile**), justificamos sus hiperparámetros conservadores iniciales, presentamos los resultados reales de `CB00–CB03` y analizamos cómo se complementa con LightGBM de cara a un futuro *ensemble*.

Los protocolos comunes se encuentran en [`docs/metodologia/`](../metodologia/Validacion_Temporal.md).

---

## 1. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Algoritmo y librería** | `catboost.CatBoostRegressor` (`Quantile:alpha=...` y `MultiQuantile:alpha=0.1,0.9`) |
| **Notebook principal** | [`src/notebooks/modelos/02_exp_catboost.ipynb`](../../src/notebooks/modelos/02_exp_catboost.ipynb) |
| **Módulos reutilizados** | [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py), [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`) |
| **Variables predictoras** | **51** (`FEATURES_HIBRIDO_PROD`; idénticas a LightGBM; sin `ticker`) |
| **Protocolo temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos), semilla `42` |
| **Artefactos OOF / Métricas** | `data/experiments/oof_catboost_*_gold52.parquet`, `data/experiments/metrics_catboost_*_gold52.json`, `data/experiments/bootstrap_catboost_cb00_cb03_gold52.json` |
| **Artefactos Ensemble** | `data/experiments/ensemble/ensemble_oof_catboost_*_gold52.parquet` (y `ensemble_meta_*.json`) |
| **Estado** | **Fase inicial completada (sin Optuna ni calibración) — `CB01` seleccionado para optimización** |

> **Nota metodológica obligatoria:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo** y no un test final independiente.

---

## 2. Cómo funciona CatBoost desde cero (y en qué se diferencia de LightGBM)

CatBoost (Prokhorenkova et al., 2018) también es un algoritmo de ***Gradient Boosting* con árboles de decisión** (entrena árboles en cadena corrigiendo los errores previos), pero construye los árboles con una filosofía distinta a LightGBM:

### 2.1. Árboles simétricos (*oblivious trees*) frente a árboles *leaf-wise*

- En **LightGBM (*leaf-wise*)**, cada rama puede hacer preguntas diferentes y crecer más por un lado que por otro (árbol asimétrico).
- En **CatBoost (árboles simétricos)**, **todos los nodos del mismo nivel hacen exactamente la misma pregunta y con el mismo umbral**.

```mermaid
flowchart TD
    R["Nivel 0: ¿VIX ayer > 25?"]
    R -- "No" --> N1["Nivel 1: ¿rv_5d > 0.02?"]
    R -- "Sí" --> N2["Nivel 1: ¿rv_5d > 0.02? (MISMA pregunta)"]
    N1 -- "No" --> H1["Hoja 1"]
    N1 -- "Sí" --> H2["Hoja 2"]
    N2 -- "No" --> H3["Hoja 3"]
    N2 -- "Sí" --> H4["Hoja 4"]
```

**¿Por qué es interesante para finanzas?**
1. **Regularización estructural natural:** al obligar a todo el nivel a compartir regla, el árbol no puede crear una rama hiper-especializada para memorizar un solo día anómalo. Reduce el sobreajuste de forma nativa.
2. **Estructura diferente = diversidad para *ensembles*:** como CatBoost y LightGBM particionan el espacio de forma distinta, sus errores no son idénticos.

### 2.2. Dos modos de predecir cuantiles: `Quantile` vs. `MultiQuantile`

- **`Quantile:alpha=tau` (2 modelos independientes):** entrena un CatBoost para `q10` y otro para `q90`. Cada cola tiene libertad total para elegir las variables que mejor explican sus riesgos (por ejemplo, caídas bruscas vs. rebotes).
- **`MultiQuantile:alpha=0.1,0.9` (1 modelo conjunto):** entrena un único modelo que devuelve `[q10, q90]` a la vez en cada hoja. Es más rápido (~30 % menos tiempo) y comparte estructura entre ambas colas, pero sacrifica algo de especialización por cola.

### 2.3. Guía individual de los hiperparámetros iniciales de CatBoost

No copiamos los parámetros de LightGBM (`max_depth=2, num_leaves=3`) porque un árbol simétrico tiene otra dinámica. Elegimos una configuración inicial **conservadora y regularizada** común a `CB00–CB03`:

| Hiperparámetro | Valor inicial | Qué controla | Efecto esperado y por qué se eligió así |
|---|---:|---|---|
| **`depth`** | `4` | Niveles del árbol simétrico ($2^4 = 16$ hojas balanceadas). | Suficiente capacidad sin crear hojas diminutas; buen punto de partida antes de Optuna. |
| **`iterations`** | `400` | Número total de árboles en la cadena. | Combinado con `lr=0.03`, permite convergencia suave sin usar *early stopping* sobre test. |
| **`learning_rate`** | `0.03` | Paso de aprendizaje de cada árbol. | Ritmo conservador para evitar sobreajuste rápido. |
| **`l2_leaf_reg`** | `10.0` | Penalización $L_2$ sobre los valores de las hojas. | Freno fuerte (el valor por defecto es `3.0`) para evitar predicciones extremas por ruido. |
| **`random_strength`** | `1.0` | Ruido aleatorio añadido al evaluar divisiones candidatas. | Ayuda a no fijarse siempre en la misma variable y reduce sobreajuste. |
| **`bootstrap_type` + `subsample`** | `Bernoulli`, `0.8` | Cada árbol usa un 80 % aleatorio de las filas. | Estabiliza el entrenamiento (compatible con pérdida `Quantile`/`MultiQuantile`). |
| **`rsm`** (*Random Subspace Method*) | `0.8` | Cada nivel considera un 80 % aleatorio de las 51 features. | Equivalente a `colsample_bytree`; diversifica las variables usadas. |

---

## 3. Auditoría Previa (PIT y Cero Fuga)

- **Dependencias:** `catboost` ya estaba instalado en el entorno `uv` (sin cambios en `pyproject.toml` ni `uv.lock`).
- **Variables categóricas y PIT:** CatBoost es famoso por su *ordered target encoding* para columnas categóricas, pero nuestras 51 predictoras (`FEATURES_HIBRIDO_PROD`) son **100 % numéricas** y **no incluyen `ticker`**. Por tanto, no existe ningún riesgo de fuga por encoding categórico del mismo día o futuro.

---

## 4. Diseño Experimental (`CB00–CB03`) y Resultados Reales

Aislamos dos efectos de forma limpia: **escalar con `S10` vs. no escalar**, y **`Quantile` separado vs. `MultiQuantile` conjunto**, todo ello **sin Optuna ni calibración**. Todos los experimentos presentan **0 cruces de cuantiles** sobre las 7.548 observaciones OOF (2019–2023).

### 4.1. Comparativa global (separando modelos sin calibrar y calibrados)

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

### 4.2. Qué nos dice el bootstrap pareado ($L = 10$, `bootstrap_catboost_cb00_cb03_gold52.json`)

1. **El escalador `S10` también funciona de maravilla en CatBoost:** reduce el Winkler en **−14,39 bps** en modo `Quantile` (`CB00 → CB01`) y en **−14,65 bps** en `MultiQuantile` (`CB03 → CB02`). Esto demuestra que `S10` no era un truco exclusivo de LightGBM.
2. **`CB01` supera significativamente a `E03`:** $\Delta = -22{,}73$ bps (IC95 $[-46{,}4, -7{,}0]$).
3. **`CB01` frente a `P00` (comparación más justa entre modelos sin Optuna):** $\Delta = -3{,}60$ bps (IC95 $[-9{,}4, +1{,}1]$, mejora descriptiva no significativa al 95 %, con +2,45 pp de cobertura).
4. **`CB01` sin optimizar frente a `H01` optimizado con Optuna:** $\Delta = +3{,}71$ bps (IC95 $[-1{,}6, +9{,}4]$, **diferencia no significativa**). Es un resultado muy prometedor: sin haber ajustado hiperparámetros todavía, `CB01` ya está estadísticamente empatado con nuestro mejor LightGBM sin calibrar.
5. **`Quantile` vs. `MultiQuantile`:** entrenar colas separadas (`CB01`: 435,30 bps) gana en **−4,89 bps** al modelo conjunto (`CB02`: 440,19 bps), aunque `CB02` es más rápido (`11,20 s` vs `16,01 s`) y logra el mejor desempeño en *earnings* (**1.020,37 bps**, Cov **62,60 %**).

---

## 5. Diagnóstico de Complementariedad (`CB01` vs `H01`)

¿Para qué sirve combinar dos modelos en un *ensemble*? Solo aporta valor si **no se equivocan exactamente en los mismos días**. Medimos esto con tres herramientas sencillas:

- **Correlación de pérdidas Winkler:** $r = 0{,}982$ por observación y $r = 0{,}985$ por fecha. Ambos capturan la misma estructura general de riesgo, pero mantienen diferencias locales.
- **Índice de Jaccard de incumplimientos (`0,832`):** mide qué proporción de los fallos totales coinciden en ambos modelos (`1,0` = fallan exactamente en los mismos días). Un `0,832` revela discrepancias reales: hay **52 días en los que `H01` falla pero `CB01` acierta**, y **266 días en los que `CB01` falla pero `H01` acierta** (en parte porque `CB01` aún tiene menor cobertura previa a Optuna/calibración).
- **Dónde gana cada uno:** `CB01` logra un Winkler más bajo que `H01` en el **68,0 % de las observaciones** y en el **66,1 % de las fechas**, superando a `H01` en **Días normales** (`310,97` vs `311,25` bps), **Earnings** (`1.033,74` vs `1.045,72` bps), años **2021** y **2023**, y bancos **`GS`** y **`MS`**. En cambio, `H01` protege mejor los días de estrés extremo.

---

## 6. Decisiones, Limitaciones y Próximos Pasos

1. **Candidato seleccionado:** **`CB01` (`Quantile` independiente + `S10`)** pasa a la siguiente fase de optimización. Se descartan `CB00`/`CB03` (sin escalar) y se mantiene `CB02` como referencia secundaria por su buen comportamiento en *earnings*.
2. **Limitaciones actuales:** cobertura global todavía en 75,62 % (−4,38 pp respecto al 80 %) al no haberse ejecutado Optuna ni calibración causal, y subcobertura persistente en *earnings*.
3. **Próximos pasos (pendientes de autorización):**
   - Optimizar `CB01` con Optuna TPE y validación temporal anidada (mismo protocolo que `H01`).
   - Aplicar calibración causal `C01_120` para compararlo en igualdad de condiciones con LightGBM `C01_120`.
   - Explorar posteriormente un *ensemble* `LightGBM + CatBoost` aprovechando los OOF ya exportados en `data/experiments/ensemble/`.
