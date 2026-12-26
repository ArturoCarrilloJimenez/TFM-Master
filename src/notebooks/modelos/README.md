# Catálogo de Familias de Modelos y Algoritmos para la Capa Gold

Este documento define las **familias de modelos** y los **algoritmos concretos** seleccionados para explotar la Capa Gold ([`../gold/readme.md`](../gold/readme.md)). Está redactado con un enfoque didáctico para que cualquier lector —conozca o no previamente estas arquitecturas— entienda la **filosofía** de cada familia, **cómo funciona por dentro**, sus **fortalezas y debilidades** sobre nuestros datos financieros y **por qué se eligen estos algoritmos y no otros**.

> **Contrato Gold vigente:** 21.132 filas, 55 columnas y 52 features predictoras. Los grupos canónicos son: mercado + calendario (20), mercado + macro (38), híbrido de producción (51; excluye deliberadamente `news_sent_date_only_t0`) e híbrido completo (52). Los resultados guardados en notebooks corresponden a ejecuciones históricas; una comparación Gold52 requiere artefactos con sufijo `_gold52` y trazabilidad del dataset.
>
> **Dataset vigente (`2026-12-26`, `ADR-NEWS-06`):** Gold `SHA-256 4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`. Los notebooks activos cargan Gold con `cargar_parquet_local_o_r2(..., expected_sha256=CANONICAL_GOLD_SHA256)` (`shared.parquet_cache`): si la caché local en `data/` es de otra versión, la carga falla con un error explícito (no se sobrescribe nada; borra o respalda el archivo local para descargar la versión vigente de R2). Los resultados y OOF previos a esta fecha (incluidos los de prensa: `lgbm_hibrido_*`, `lgbm_reg_*`, ablaciones `C` y `E`) son **históricos** y no comparables con los obtenidos sobre este Gold; los de solo precio/mercado-macro/SEC no dependen de la corrección.

---

## 1. Punto de Partida: Qué Condiciona la Elección de Modelos en Nuestra Capa Gold

Antes de elegir algoritmos, conviene tener presentes las 4 características estructurales de nuestra matriz Gold (`gold/market_sentiment_2010_2023.parquet`):

1. **Tamaño muestral efectivo limitado en colas:** Aunque el panel tiene `21.132` filas (`2010–2023` × `6` bancos de EE.UU.), los 6 bancos se mueven con una correlación diaria elevada ($\rho \approx 0.75\text{–}0.85$). En la práctica, esto equivale a unos **`350–600` días extremos independientes** en cada cola ($q_{0.10}$ y $q_{0.90}$). Los modelos con demasiados parámetros sin regularizar tienden a memorizar ruido (*overfitting*).
2. **Datos tabulares heterogéneos con `NaN` informativos:** Casi la mitad del panel (`48,6 %`) no tiene noticias de prensa ese día y la mayoría de días no hay un Form `8-K` de la SEC. Que un sentimiento sea `NaN` (*"hoy no hubo noticias"*) **no significa lo mismo** que `0.0` (*"hoy hubo noticias neutras"*).
3. **Target de colas pesadas y volatilidad cambiante:** El objetivo (`target_overnight_gap`) no sigue una campana de Gauss estable: alterna periodos tranquilos con saltos bruscos provocados por resultados (`Item 2.02`), crisis bancarias o repuntes del `^VIX`.
4. **Objetivo cuantílico simultáneo $[y_{0.10}, y_{0.90}]$:** No predecimos un único precio medio, sino una **banda de confianza empírica del 80 %** (un suelo pesimista $q_{0.10}$ y un techo optimista $q_{0.90}$) optimizando la ***Pinball Loss*** (pérdida cuantílica) y evitando que ambos cuantiles se crucen ($q_{0.10} > q_{0.90}$).

> **Tratamiento de `NaN` y escalas según el modelo:**
> * Los modelos con **soporte nativo de `NaN`** aprenden directamente hacia qué rama enviar los días vacíos sin necesidad de imputar.
> * Los modelos **sin soporte nativo de `NaN`** reciben `SimpleImputer(strategy="constant", fill_value=0.0)` aislado dentro de su propio `Pipeline` de entrenamiento (y `RobustScaler` cuando son sensibles a la escala, como lineales y redes neuronales; en Deep Learning tabular se añaden además indicadores binarios `is_na` para no perder la señal de ausencia).

---

## 2. Familias de Modelos Objetivo (6 Familias)

A continuación se detallan las **6 familias de Machine Learning y Deep Learning** seleccionadas como candidatas para modelar la Capa Gold, ordenadas de mayor a menor encaje natural con datos tabulares financieros.

---

### Familia 1: Gradient Boosting sobre Árboles de Decisión (GBDT Cuantílico)

#### Filosofía y cómo funciona
Un árbol de decisión simple hace preguntas en cascada (*"¿VIX > 25? ¿Hay resultados hoy?"*). El **Gradient Boosting (GBDT)** construye cientos de árboles pequeños **de forma secuencial, uno detrás de otro**:
* El **Árbol 1** hace una primera predicción aproximada y comete errores.
* El **Árbol 2** no intenta predecir el salto bursátil desde cero, sino **corregir los errores (el gradiente de la *Pinball Loss*) que dejó el Árbol 1**.
* Cada nuevo árbol va corrigiendo poco a poco (en pasos pequeños controlados por `learning_rate`) lo que todavía falla el conjunto anterior.

```mermaid
flowchart LR
    X["Datos Gold (Día t)"] --> T1["Árbol 1"]
    T1 --> E1["Error / Residuo 1"]
    E1 --> T2["Árbol 2 (corrige Error 1)"]
    T2 --> E2["Error / Residuo 2"]
    E2 --> TN["Árbol N (corrige Error N-1)"]
    TN --> OUT["Predicción [q10, q90]"]
```

#### Encaje con nuestra Capa Gold
* **Fortalezas:** Es la familia reina en datos tabulares financieros. Maneja **`NaN` nativos** sin imputación, no requiere escalar variables, captura de forma automática interacciones no lineales complejas (como `VIX × earnings` o `range × CLV`) y permite explicabilidad exacta mediante **TreeSHAP**.
* **Limitaciones:** Los árboles **no extrapolan** fuera de los valores vistos en entrenamiento (si en el futuro ocurre un shock mayor que el máximo histórico visto en *train*, su predicción se queda plana en el techo de la hoja). Además, si se entrenan `q10` y `q90` por separado, existe un pequeño riesgo de cruce de cuantiles.

#### Algoritmos seleccionados
| Algoritmo | Librería | `NaN` nativo | Multi-cuantil simultáneo | Rol y justificación |
| :--- | :--- | :---: | :---: | :--- |
| **LightGBM Quantile** (`objective="quantile"`) | `lightgbm` | Sí | No (2 modelos) | Rapidísimo, crecimiento *leaf-wise* muy preciso en interacciones finas y referencia estándar en tabular. |
| **XGBoost Multi-Quantile** (`reg:quantileerror`) | `xgboost >= 2.0` | Sí | **Sí** (`[0.10, 0.90]`) | Predice ambos cuantiles a la vez (reduce cruces), regularización L1/L2 muy sólida y aceleración GPU nativa. |
| **CatBoost MultiQuantile** (`MultiQuantile`) | `catboost` | Sí | **Sí** (`0.10,0.90`) | Usa árboles simétricos (*oblivious trees*), que actúan como un fuerte freno contra el sobreajuste en ruido financiero. |

> **Nota sobre descartes y recortables:**
> * *Recortable (si hay tiempo):* **`HistGradientBoostingRegressor`** (`scikit-learn`, `loss="quantile"`). Es una implementación nativa de `sklearn` inspirada en LightGBM, útil como referencia sin dependencias externas, pero menos configurable que los tres anteriores.
> * *Descartados:* `GradientBoostingRegressor` clásico (lento y sin `NaN` nativos) y `AdaBoost` (no está diseñado para *Pinball Loss* cuantílica).

---

### Familia 2: Modelos Probabilísticos / Distribucionales (LSS)

#### Filosofía y cómo funciona
En lugar de predecir un único número (media) o dos rayas sueltas (`q10` y `q90`), un modelo probabilístico **LSS (*Location, Scale, Shape*)** predice **la curva de probabilidad entera** para cada día y banco.

Por debajo sigue entrenándose **un único modelo unificado** (por ejemplo, árboles de *boosting*), pero en lugar de sacar una sola salida por día, predice a la vez los **parámetros que dibujan la curva** de una distribución elegida (en finanzas, ***Student-t*** o ***Skew-t*** por sus colas pesadas):
* **$\mu_t$ (*Location*):** dónde está el centro esperado hoy.
* **$\sigma_t$ (*Scale*):** qué tan ancha es la curva hoy (volatilidad esperada).
* **$\nu_t$ (*Shape*):** qué tan gruesas son las colas hoy (riesgo de evento extremo).

Una vez dibujada la curva completa de ese día, se leen directamente `q10`, `q90` o cualquier otro cuantil deseado.

#### Encaje con nuestra Capa Gold
* **Fortalezas:** **Cero cruce de cuantiles por construcción matemática**; permite extraer cualquier percentil (`q05`, `q10`, `q90`, `q95`) y métricas bancarias de riesgo como *Expected Shortfall (CVaR)*; extrapola mejor el riesgo de cola en crisis que un árbol cuantílico aislado.
* **Limitaciones:** Exige **elegir de antemano una familia de curva** (si eliges Normal/Gaussiana, subestimas los desplomes; por eso se usa *Student-t* o *Skew-t*). Su convergencia numérica es algo más delicada que la *Pinball Loss* directa.

#### Algoritmos seleccionados
| Algoritmo | Librería | `NaN` nativo | Multi-cuantil simultáneo | Rol y justificación |
| :--- | :--- | :---: | :---: | :--- |
| **LightGBM-LSS (*Student-t* / *Skew-t*)** | `lightgbmlss` | Sí | **Sí** (curva completa) | Combina `NaN` nativos y velocidad de LightGBM con curvas de colas pesadas (y asimétricas en *Skew-t* para dar más peso a la cola bajista $q_{0.10}$). |
| **NGBoost (*Student-t*)** | `ngboost` | No* | **Sí** (curva completa) | Optimiza mediante *Natural Gradient* (gradiente natural de Fisher), más estable en escala que el gradiente clásico; fuerte referencia académica. |

> **Nota sobre descartes y recortables:**
> * *Recortable (si hay tiempo):* **`XGBoost-LSS`** (`xgboostlss`). Muy similar en enfoque a `LightGBM-LSS` cambiando el motor base a XGBoost con GPU; si se busca evitar redundancia, `LightGBM-LSS + NGBoost` ya cubren dos mecanismos matemáticos distintos.
> * *Descartados:* `CatBoost RMSEWithUncertainty` (asume distribución Gaussiana, inadecuada para colas pesadas bursátiles) y `GAMLSS` clásico (ecosistema nativo en R).

---

### Familia 3: Bosques Cuantílicos (Bagging Empírico)

#### Filosofía y cómo funciona
A diferencia del *Gradient Boosting* (que construye árboles en fila corrigiendo errores), un **Random Forest** entrena cientos de árboles **en paralelo y de forma independiente**, dando a cada árbol una muestra aleatoria distinta de filas y columnas.

Un **Quantile Regression Forest (`QRF`)** se entrena exactamente igual que un Random Forest normal (un único entrenamiento), pero cambia **cómo predice**:
* Un Random Forest clásico guarda solo la **media** en cada hoja.
* Un **Bosque Cuantílico** guarda **todos los valores reales históricos de `y`** que cayeron en cada hoja. Cuando llega un día nuevo, reúne todos los valores reales de las hojas activas de sus árboles y calcula directamente los percentiles `0.10` y `0.90` sobre esa **distribución empírica**.

#### Encaje con nuestra Capa Gold
* **Fortalezas:** **Muy baja varianza** (difícil de sobreajustar), **0 % de cruce de cuantiles por construcción**, no asume ninguna forma de curva paramétrica y obtiene ambos cuantiles con un solo entrenamiento.
* **Limitaciones:** No soporta `NaN` nativos (requiere imputar a `0.0` dentro de su `Pipeline`), tiene algo menos de precisión fina en interacciones secuenciales que GBDT y ocupa más memoria en disco/RAM.

#### Algoritmos seleccionados
| Algoritmo | Librería | `NaN` nativo | Multi-cuantil simultáneo | Rol y justificación |
| :--- | :--- | :---: | :---: | :--- |
| **Quantile Random Forest (`QRF`)** | `quantile-forest` | No* | **Sí** (empírica) | Algoritmo de referencia (*Meinshausen, 2006*) para estimación no paramétrica y estable de cuantiles. |
| **Extra-Trees Quantile (`ET-QRF`)** | `quantile-forest` | No* | **Sí** (empírica) | Introduce cortes aleatorios adicionales: reduce todavía más la varianza ante días extremos (COVID 2020 / SVB 2023) y entrena más rápido que `QRF`. |

> **Nota sobre descartes:** `RandomForestRegressor` estándar (solo estima la media) y `Generalized Random Forests (GRF)` (ecosistema principal en R).

---

### Familia 4: Modelos Lineales Regularizados y Aditivos Generalizados (GAM)

#### Filosofía y cómo funciona
Es la familia más transparente y clásica del aprendizaje estadístico:
* **Regresión Cuantílica Lineal:** asigna un **peso fijo** a cada columna (`peso_1 × VIX + peso_2 × sentimiento + ...`) para minimizar directamente la *Pinball Loss*, aplicando regularización (penalización L1/L2) para encoger a cero las variables que no aportan.
* **Quantile GAM (Modelos Aditivos Generalizados):** en lugar de obligar a que cada variable tenga un efecto en línea recta, permite que cada variable tenga su propia **curva suave** (mediante *splines*), sumando después todas las curvas.

#### Encaje con nuestra Capa Gold
* **Fortalezas:** **Interpretabilidad total** (se sabe exactamente cuánto suma cada variable); sirven como referencia científica para medir cuánto aportan realmente los modelos no lineales; además, al ser funciones continuas, **sí extrapolan** ante valores extremos nunca vistos en *train* (ej. un repunte extremo del `VIX`).
* **Limitaciones:** No descubren interacciones complejas entre 2 o 3 variables automáticamente (salvo que se creen a mano) y requieren imputar `NaN` + escalar variables (`RobustScaler`).

#### Algoritmos seleccionados
| Algoritmo | Librería | `NaN` nativo | Multi-cuantil simultáneo | Rol y justificación |
| :--- | :--- | :---: | :---: | :--- |
| **Quantile Linear Regression (L1)** | `scikit-learn` (`QuantileRegressor`) | No* | No (2 modelos) | Baseline lineal obligatorio (*Koenker & Bassett, 1978*) con regularización L1 para selección automática de variables. |
| **Quantile GAM (Splines Aditivos)** | `scikit-learn` (`SplineTransformer` + `QuantileRegressor`) | No* | No (2 modelos) | Captura relaciones no lineales suaves (ej. curvatura de `VIX` o `drawdown_60d`) optimizando *Pinball Loss* exacta sin dependencias frágiles. |

> **Nota sobre descartes:** `OLS / Ridge / Lasso / ElasticNet / Huber` (predicen la media/mediana central, no las colas cuantílicas) y `pygam` (problemas frecuentes de mantenimiento en Python moderno y basado en *expectiles* en lugar de cuantiles exactos).

---

### Familia 5: Deep Learning Tabular (Redes Neuronales sobre la Tabla Gold)

#### Filosofía y cómo funciona
En lugar de partir el espacio en escalones rectangulares (como hacen los árboles), una **red neuronal tabular** pasa la fila de `52` features de hoy por varias capas de neuronas interconectadas que combinan variables de forma continua y suave. Su capa final puede tener **dos salidas simultáneas (`[q10, q90]`)** entrenadas con *Pinball Loss* más una penalización explícita que impide el cruce de cuantiles (`relu(q10 - q90)`).

#### Encaje con nuestra Capa Gold
* **Fortalezas:** Aprende representaciones suaves y distintas a los árboles (muy valioso para comparar enfoques estructuralmente diferentes); predice ambos cuantiles a la vez en GPU Colab T4.
* **Limitaciones:** Con solo `~350–600` días extremos independientes y muchos `NaN` estructurales, las redes neuronales tienen **mayor riesgo de *overfitting*** que GBDT y exigen un preprocesado muy cuidadoso (`SimpleImputer` + indicadores `is_na` + `RobustScaler` + *Dropout* + *Weight Decay*).

#### Algoritmos seleccionados
| Algoritmo | Librería | `NaN` nativo | Multi-cuantil simultáneo | Rol y justificación |
| :--- | :--- | :---: | :---: | :--- |
| **Tabular ResNet / MLP Multi-Cuantil** | `PyTorch` | No** | **Sí** (cabeza dual) | Arquitectura neuronal tabular más robusta y equilibrada en datasets de tamaño medio (~21k filas) según la literatura reciente (*Gorishniy et al., 2021*). |
| **FT-Transformer** (*Feature Tokenizer*) | `PyTorch` (`rtdl`) | No** | **Sí** (cabeza dual) | Aplica mecanismos de *atención* entre columnas para capturar interacciones (`VIX × earnings`) de forma completamente distinta a un árbol. |

> **Nota sobre recortables, comodines y descartes:**
> * *Recortable (si hay tiempo):* **`TabNet Cuantílico`** (`pytorch-tabnet`). Aporta máscaras interpretables por día, pero en benchmarks tabulares suele rendir por debajo de `Tabular ResNet` y `FT-Transformer` con mayor tiempo de ajuste.
> * *Comodín opcional (si hay tiempo):* **`TabPFN v2`** (`tabpfn`). Modelo fundacional *Transformer* preentrenado para datos tabulares con soporte cuantílico; aunque está optimizado para subconjuntos más pequeños (~10k filas, requiriendo submuestreo o ventana reciente en *Walk-Forward*), puede ser una prueba moderna muy llamativa en Colab GPU.
> * *Descartados:* `NODE` (lento y superado en la práctica por `CatBoost`).

---

### Familia 6: Deep Learning Secuencial (Redes sobre Secuencias Temporales)

#### Filosofía y cómo funciona
Mientras las 5 familias anteriores miran **una sola foto** (la fila del día $t$, que ya resume el pasado en columnas *rolling*), una **red neuronal secuencial** recibe **una película**: una secuencia de los últimos $L$ días consecutivos (p. ej. 20 días) para que la propia red descubra patrones temporales y memoria de volatilidad.

> **Ajuste crítico para evitar redundancia sobre la Capa Gold:**
> Pasar a una red secuencial los últimos 20–30 días de las `52` features *rolling* de Gold sería redundante (repetiría 20 veces `gk_vol_20d`, `rv_60d`, `drawdown_60d` o `news_sent_decay_3d`). Por ello, esta familia se alimenta con:
> 1. **Secuencia pasada ($t-L \dots t-1$):** únicamente **señales atómicas diarias** (retorno diario, gap diario, rango diario, `VIX` del día, sentimiento diario, etc., sin ventanas *rolling*).
> 2. **Covariables conocidas en $t_0$:** señales ya disponibles antes de la apertura de hoy (`news_sent_overnight_t0`, `sec_8k_sent_t0`, `sec_8k_is_earnings_today`, `is_cpi_day`, `days_since_prev_session`), concatenadas en la cabeza final.

#### Encaje con nuestra Capa Gold
* **Fortalezas:** Permite contrastar empíricamente si el aprendizaje temporal *end-to-end* logra extraer patrones que nuestras ventanas manuales (`5d`, `20d`, `60d`) no capturan.
* **Limitaciones:** Parte con desventaja estadística frente a GBDT en este problema porque nuestras variables *rolling* ya empaquetan fórmulas financieras exactas (*Garman-Klass*, *Amihud*, *HAR-RV*) con 0 parámetros extra, mientras que la red debe intentar redescubrirlas desde cero con pocos días extremos independientes.

#### Algoritmos seleccionados
| Algoritmo | Librería | Entrada | Multi-cuantil simultáneo | Rol y justificación |
| :--- | :--- | :--- | :---: | :--- |
| **GRU / LSTM Híbrida Multi-Cuantil** | `PyTorch` | Secuencia $L=20$ atómica + vector $t_0$ | **Sí** (cabeza dual) | Arquitectura secuencial ligera y controlada (1–2 capas) para probar el enfoque secuencial sin disparar el riesgo de *overfitting*. |

> **Nota sobre recortables y descartes:**
> * *Recortable (si hay tiempo):* **`Temporal Fusion Transformer (TFT)`** (`pytorch-forecasting`, `QuantileLoss`). Es el referente académico para series con covariables pasadas y futuras conocidas, pero tiene mayor complejidad de ingeniería y riesgo de sobreajuste en paneles medianos.
> * *Descartados:* `PatchTST / N-BEATS / DLinear` (brillan en series con estacionalidad fuerte, pero encajan mal con eventos discretos exógenos en $t_0$) y *Foundation Models* de series temporales (`Chronos`, `TimesFM`, `Moirai`), que no integran bien 52 covariables heterogéneas con `NaN` informativos.

---

### Familia Descartada por Diseño: Métodos de Kernels y Distancias (`k-NN`, `SVR`, Procesos Gaussianos)

Estos algoritmos funcionan midiendo la **distancia geométrica** entre el día de hoy y todos los días históricos para buscar "días parecidos". Se **descartan explícitamente** en nuestra Capa Gold por tres motivos estructurales:
1. **No estacionariedad financiera:** en bolsa nunca hay dos días verdaderamente iguales; días con valores parecidos en algunas variables pueden pertenecer a regímenes macroeconómicos completamente distintos, introduciendo un sesgo elevado.
2. **Maldición de la dimensionalidad:** en 52 dimensiones las distancias se vuelven poco informativas y cualquier columna con ruido contamina la vecindad.
3. **Coste computacional e incompatibilidad con `NaN`:** exigen matrices de similitud $N \times N$ (`21.132 × 21.132`, o $O(N^3)$ en Procesos Gaussianos) y no manejan `NaN` ni flags binarias esporádicas (`is_earnings_today`) de forma natural.

---

## 3. Benchmarks de Referencia: Econometría Financiera Clásica

Además de las 6 familias de modelos objetivo anteriores, se incluye un bloque dedicado a la **Econometría Financiera Clásica**. Estos modelos **no compiten por ser el motor final en producción**, sino que actúan como **suelo científico obligatorio** para construir una escalera de comparación limpia:

```text
1. Benchmark Econométrico (solo precios)
        │  ¿Cuánto aporta añadir Machine Learning + contexto Macro?
        ▼
2. ML Cuantitativo (Mercado + Macro, sin NLP)
        │  ¿Cuánto aporta añadir nuestro motor LLM (SEC + Prensa)?
        ▼
3. ML Híbrido Completo (Mercado + Macro + SEC + Prensa)
```

#### Filosofía y cómo funciona
Los modelos econométricos de volatilidad no utilizan noticias, ni informes SEC, ni decenas de indicadores macro: se alimentan **exclusivamente del histórico de retornos/volatilidad de precios** de cada banco para modelar el *volatility clustering* (los periodos turbulentos tienden a agruparse) y el *efecto apalancamiento* (las caídas generan más volatilidad futura que las subidas).

#### Algoritmos de Benchmark seleccionados
| Algoritmo | Librería | Entrada | Cómo genera $[q_{0.10}, q_{0.90}]$ | Justificación |
| :--- | :--- | :--- | :--- | :--- |
| **GJR-GARCH(1,1) — *Student-t*** | `arch` | Solo serie histórica de retornos del banco | Estima la volatilidad condicional asimétrica $\sigma_t$ y extrae los cuantiles de una distribución *Student-t*. | Estándar clásico de la banca y la literatura (*Glosten, Jagannathan & Runkle, 1993*) para volatilidad asimétrica y colas pesadas. |
| **HAR-RV Cuantílico** | `scikit-learn` | Solo las escalas de volatilidad (`rv_5d`, `gk_vol_20d`, `rv_60d`, `overnight_vol_20d`) | Regresión cuantílica lineal sobre las 3 escalas temporales (semanal, mensual, trimestral). | Estándar de memoria larga de volatilidad realizada (*Corsi, 2009*) usando únicamente precios del propio activo. |

> **Nota sobre recortables, comodines y descartes en Econometría:**
> * *Recortable (si hay tiempo):* **`CAViaR` (*Asymmetric Slope*, *Engle & Manganelli, 2004*)**. Modela directamente la evolución del cuantil $q_t$ a partir de $q_{t-1}$ y $|y_{t-1}|$; es un referente econométrico muy potente, pero requiere optimización numérica propia (`scipy.optimize`) sensible a mínimos locales.
> * *Comodín opcional (si hay tiempo):* **`EGARCH(1,1)` (*Student-t*)** (`arch`), alternativa directa a `GJR-GARCH` que modela la varianza en escala logarítmica.
> * *Descartados:* **`ARIMA / SARIMA / Prophet`**, porque modelan la **media** y estacionalidades de calendario; en retornos diarios (`overnight_gap`) la media condicional es prácticamente ruido blanco (`~0`), por lo que la señal real reside en la volatilidad y las colas, no en la tendencia media.

---

## 4. Tabla Resumen Global de Algoritmos

| Bloque / Familia | Núcleo Duro (Prioritarios) | Recortables (si hay tiempo) | Comodín Opcional |
| :--- | :--- | :--- | :--- |
| **1. GBDT Cuantílico** | `LightGBM`, `XGBoost`, `CatBoost` | `HistGradientBoosting` | — |
| **2. Probabilísticos (LSS)** | `LightGBM-LSS` (*Student-t*/*Skew-t*), `NGBoost` | `XGBoost-LSS` | — |
| **3. Bosques Cuantílicos** | `QRF`, `Extra-Trees Quantile` | — | — |
| **4. Lineales y GAM** | `QuantileRegressor`, `Quantile GAM (Splines)` | — | — |
| **5. Deep Learning Tabular** | `Tabular ResNet / MLP`, `FT-Transformer` | `TabNet` | `TabPFN v2` |
| **6. Deep Learning Secuencial** | `GRU / LSTM híbrida` (atómicas + $t_0$) | `TFT` | — |
| **Benchmark Econométrico** | `GJR-GARCH (Student-t)`, `HAR-RV Cuantílico` | `CAViaR` | `EGARCH` |

---

## 5. Marco de Evaluación y Métricas Cuantílicas (`[q10, q90]`)

Para que todos los experimentos del equipo sean 100 % comparables y defendibles ante un tribunal, **estandarizamos la evaluación exclusivamente en el túnel de colas `[q10, q90]`** (intervalo empírico del 80 %).

### 5.1 Decisiones metodológicas clave (en lenguaje natural)

* **¿Por qué solo `[q10, q90]` y no `q50`?** En retornos diarios de apertura (*overnight gap*), la mediana condicional `q50` está prácticamente pegada a `0` (ruido blanco). Mezclar `q50` en la media de *Pinball* diluye lo que realmente importa (el riesgo de cola) y añade ~33 % de cómputo extra en modelos que entrenan un estimador por cuantil.
* **¿Por qué se expresan los errores en `bps` y no en `%`?** `1 % = 100 bps` (*basis points*, `1 bps = 0,01 % = 0,0001`). En finanzas se usa por dos motivos:
  1. Evita la confusión entre *cambio relativo en %* y *puntos porcentuales* ("bajó `7 bps`" es 100 % inequívoco).
  2. Los errores diarios son muy pequeños (`0,00226` = `22,6 bps`), mucho más legibles sin ceros delante.
* **¿Qué métricas se descartan explícitamente?**
  * **`MAPE / sMAPE`:** error matemático grave sobre retornos que cruzan `0,0` (dividir entre `~0` dispara el error a infinito).
  * **`MAE / RMSE / Directional Accuracy` en el cuadro principal:** requieren una predicción puntual optimizada (`q50`); usar el punto medio `(q10 + q90)/2` en distribuciones asimétricas no equivale a la mediana ni a la esperanza.
  * **`Interval Score` y `Hit Rate`:** son sinónimos exactos de **`Winkler 80`** y **`Coverage 80 %`**.

### 5.2 Catálogo de métricas (5 bloques)

#### Bloque 1 — Rendimiento predictivo
| Métrica | Cabecera en tablas | Qué mide (lenguaje cotidiano) | Qué aporta | Objetivo |
| :--- | :--- | :--- | :--- | :---: |
| **`Pinball q10`** | `Pinball q10 (error suelo, bps ↓)` | Error asimétrico del borde bajista: castiga **9×** más si el precio cae por debajo de `q10` que si queda por encima. | Detecta si el modelo falla más en las **caídas**. | Más bajo |
| **`Pinball q90`** | `Pinball q90 (error techo, bps ↓)` | Espejo en el borde alcista: castiga **9×** más si el precio supera `q90`. | Detecta si falla más en las **subidas**. | Más bajo |
| **`Pinball colas`** | `Pinball colas (media, bps ↓)` | Media simple `(Pinball q10 + Pinball q90) / 2`. | Resumen de precisión en ambas colas. | Más bajo |
| **`Winkler 80`** | `Winkler (rango+multa, bps ↓)` | **Nota global del túnel:** suma el ancho `(q90 - q10)` más una **multa `×10`** por lo que se salga el precio real. Con `[q10, q90]` se cumple exactamente **`Winkler 80 = 20 × Pinball colas`**. | Premia túneles **estrechos pero bien calibrados** (impide hacer trampa con bandas gigantes). | **Más bajo** |

#### Bloque 2 — Calibración del intervalo
| Métrica | Cabecera en tablas | Qué mide (lenguaje cotidiano) | Qué aporta | Objetivo |
| :--- | :--- | :--- | :--- | :---: |
| **`Coverage 80 %`** | `Cov 80% (dentro ≈80%)` | `%` de mañanas en las que el salto real cayó **dentro** de `[q10, q90]`. | Comprueba si el túnel del 80 % cumple su promesa. | **`≈ 80 %`** |
| **`Tail Low %`** | `Tail Low (bajo suelo ≈10%)` | `%` de mañanas en las que el salto rompió **por debajo** de `q10`. | Distingue si una descalibración viene de subestimar **caídas** (riesgo bajista). | **`≈ 10 %`** |
| **`Tail High %`** | `Tail High (sobre techo ≈10%)` | `%` de mañanas en las que el salto rompió **por encima** de `q90`. | Distingue si la descalibración viene de subestimar **subidas** (sesgo asimétrico). | **`≈ 10 %`** |
| **`Cal Error`** | `Cal Err (desvío pp ≈0)` | `Coverage 80 % - 80,0` en puntos porcentuales. | Lectura directa del déficit (`-`) o exceso (`+`) de cobertura. | **`≈ 0 pp`** |
| **`Crossing %`** | `Cross (cruces =0%)` | `%` de días donde el modelo predice un absurdo (`q10 > q90`). | Control de coherencia estructural. | **`0 %`** |

#### Bloque 3 — Calidad del túnel y riesgo de cola
| Métrica | Cabecera en tablas | Qué mide (lenguaje cotidiano) | Qué aporta | Objetivo |
| :--- | :--- | :--- | :--- | :---: |
| **`Width Mean / Med`** | `Width Med (ancho normal %)` | Media y **mediana** de `(q90 - q10)` en `%`. | La mediana muestra el tamaño del túnel en un **día normal**, sin que marzo 2020 distorsione el promedio. | Menor a igual `Cov` |
| **`Width P90`** | `Width P90 (ancho crisis %)` | Percentil 90 de la anchura `(q90 - q10)`. | Muestra cuánto **abre el túnel en crisis** (delata si un modelo basado en árboles se queda "plano"). | Dinámico |
| **`Mean Lower Exceedance`** | `Low Exc (exceso caída, bps ↓)` | Cuando el precio rompe por debajo de `q10`, **cuánto se pasa de media** (`E[q10 - y \| y < q10]`). | Mide la **severidad del susto bajista** cuando falla el suelo. | Más bajo |
| **`Mean Upper Exceedance`** | `High Exc (exceso subida, bps ↓)` | Cuando el precio rompe por encima de `q90`, **cuánto se pasa de media** (`E[y - q90 \| y > q90]`). | Mide la **severidad del susto alcista** cuando falla el techo. | Más bajo |

#### Bloque 4 — Valor añadido y utilidad práctica
| Métrica | Cabecera en tablas | Qué mide (lenguaje cotidiano) | Qué aporta | Objetivo |
| :--- | :--- | :--- | :--- | :---: |
| **`Winkler Skill`** | `Skill (% mejora vs base ↑)` | `1 - (Winkler_modelo / Winkler_benchmark)` en `%` (equivalente a `Pinball Skill`). | Responde en una cifra **cuánto valor aporta** el modelo frente al baseline empírico, `HAR-RV` o `QuantileLinear L1`. | **`> 0 %`** |
| **`Conditional Coverage by Width`** | Tabla por tramos de anchura | Frecuencia y cobertura real separadas por tamaño del túnel (`<1 %`, `1–2 %`, `2–3 %`, `>3 %`). | Verifica si el modelo mantiene ~80 % tanto cuando promete un día tranquilo (`<1 %`) como cuando avisa de tormenta (`>3 %`). | Estable ~80 % |

#### Bloque 5 — Robustez estadística y segmentación
* **Significancia en panel (*Block Bootstrap* agrupado por fecha):** como los 6 bancos están correlacionados ($\rho \approx 0,80$), se remuestrean **días completos** (manteniendo los 6 bancos juntos) para calcular el IC 95 % de la mejora en `Winkler` y `Skill` frente a los benchmarks.
* **Tests formales de cobertura:**
  * **Test de Kupiec (POF):** contrasta si la frecuencia de rupturas es estadísticamente compatible con el 20 % (o 10 % por cola).
  * **Test de Christoffersen (Independencia):** detecta si las rupturas se **agrupan en rachas** durante varios días seguidos de crisis (aunque la media global parezca buena).
* **Matriz `6 Bancos × 5 Regímenes`:** cruza cada banco (`JPM`, `BAC`, `WFC`, `C`, `GS`, `MS`) con `Global`, `Días con Evento`, `Sin Evento`, `Earnings` y `VIX > 25`, reportando siempre **`n`** y el **IC 95 % (Wilson)** de cobertura (imprescindible en celdas pequeñas como *Earnings*, con ~20 observaciones por banco).

### 5.3 Metas orientativas de referencia para el modelo campeón del TFM

| Métrica | Meta orientativa |
| :--- | :---: |
| **`Coverage 80 %` global** | `78 % – 82 %` |
| **`Tail Low %` y `Tail High %`** | `9 % – 11 %` cada cola (simetría de riesgo) |
| **`Crossing %`** | `0,0 %` |
| **`Winkler Skill`** | Positivo y estadísticamente significativo frente a Empírico y `HAR-RV` |
| **Ablación textual (`+Prensa` / `+SEC`)** | Mejora medible en `Días con Evento` y `Earnings` frente a `Mercado + Macro` |

