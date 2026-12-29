# Validación Temporal, Restricciones PIT y Zero Leakage

> **Cómo leer este documento:** Esta guía explica, paso a paso y sin asumir conocimientos previos de econometría financiera, cómo dividimos los datos en el tiempo para entrenar y evaluar nuestros modelos de forma honesta. Su objetivo es que cualquier estudiante de Data Science pueda entender **por qué** validamos así, **cómo** se ejecuta en el TFM y **cómo defenderlo** ante un tribunal académico.

---

## 1. Intuición: ¿por qué validar datos temporales es distinto?

Cuando entrenamos un modelo clásico de clasificación de imágenes (por ejemplo, distinguir perros de gatos), el orden de las fotos no importa: podemos barajar el dataset al azar, quedarnos con el 80 % para entrenar y evaluar en el 20 % restante (*train/test split* aleatorio o *k-fold* estándar).

En bolsa ocurre lo contrario: **el tiempo tiene una única dirección**. Si queremos predecir cuánto se moverá la acción de JPMorgan esta noche (entre el cierre de ayer y la apertura de hoy), en la vida real **solo conocemos el pasado**. Si barajáramos los días al azar, el modelo entrenaría con datos del jueves para predecir el miércoles: estaría «haciendo trampa» mirando el futuro.

Peor aún: en los mercados financieros, los días de pánico vienen en rachas (como marzo de 2020 por la COVID-19). Si el 16 de marzo cae en entrenamiento y el 17 de marzo cae en evaluación, el modelo ya «sabe» que el mercado está en pánico aunque no haya visto el día exacto. El resultado sería una nota artificialmente alta que se desplomaría al usar el modelo en el mundo real.

---

## 2. El problema que queremos resolver

Nuestro TFM predice cada mañana, justo antes de que abra la bolsa de Nueva York (**09:30 hora del Este, ET**), un **intervalo predictivo** $[q_{10}, q_{90}]$ para el **retorno *overnight*** (`target_overnight_gap`) de los seis grandes bancos estadounidenses (**US Big Six**: `BAC`, `C`, `GS`, `JPM`, `MS`, `WFC`).

> **¿Qué es el retorno *overnight*?** Es la variación porcentual del precio de la acción desde que cierra la bolsa un día (16:00 ET) hasta que vuelve a abrir al día siguiente (09:30 ET). Por ejemplo, si JPMorgan cierra a 100 $ y abre a 101,50 $, su retorno *overnight* es $+0{,}015$ en formato decimal, es decir, $+1{,}5\,\%$ (o $+150$ puntos básicos).

Para evaluar nuestros modelos de forma justa necesitamos responder a dos preguntas:
1. ¿Qué datos puede ver el modelo para **aprender** y cuáles debe dejar ocultos para **examinarse**?
2. ¿Cómo garantizamos que **ningún dato futuro** se cuele por error en las variables de entrada?

---

## 3. Conceptos clave explicados desde cero

### 3.1. Entrenamiento (*Train*), Validación (*Validation*) y Test (*Test*)

Piensa en la preparación de unas oposiciones:

| Conjunto | Analogía académica | Papel en el proyecto |
|---|---|---|
| **Entrenamiento (*Train*)** | Los apuntes y ejercicios que estudias. | Datos históricos con los que el modelo ajusta sus reglas internas (p. ej., los cortes de los árboles). |
| **Validación (*Validation*)** | Los simulacros de examen que haces para ajustar tu estrategia de estudio. | Datos que el modelo **no ha visto al entrenar**, pero que nosotros usamos para elegir hiperparámetros, escaladores o pesos. |
| **Test (*Test*)** | El examen oficial final, que solo ves una vez. | Datos completamente reservados que nunca se usan para tomar decisiones de diseño, para medir el rendimiento real final. |

### 3.2. ¿Qué es *Data Leakage* (fuga de información)?

Hay ***data leakage*** cuando el modelo accede durante el entrenamiento o la predicción a información que **no existiría todavía** en el momento real de tomar la decisión.

- **Ejemplo ilustrativo de fuga evidente:** usar el precio de apertura de hoy a las 09:30 ET como variable para predecir el retorno *overnight* que precisamente termina a las 09:30 ET.
- **Ejemplo ilustrativo de fuga sutil:** calcular la media o la mediana de una variable usando todos los años 2010–2023 antes de dividir en *train* y *test*, o incluir una noticia del día $t$ que en realidad se publicó a las 14:00 ET (después de la apertura).

### 3.3. ¿Qué significa *Point-in-Time* (PIT)?

***Point-in-Time* (en el instante exacto)** significa reconstruir la base de datos tal y como existía en el segundo exacto en el que el modelo emite su predicción (**09:30 ET** del día $t$).

En la vida real, muchos datos macroeconómicos (como la inflación o el PIB) se revisan semanas después de publicarse. Un dato *Point-in-Time* usa la cifra **que se publicó originalmente ese día** (su *vintage*), no la versión corregida meses más tarde. Del mismo modo, una noticia o un documento oficial de la SEC (8-K) solo puede usarse si su hora de publicación es **estrictamente anterior a las 09:30 ET** del día $t$.

### 3.4. ¿Qué es un *Fold*, *Walk-Forward*, Ventana Expansiva y *OOF*?

- ***Fold* (partición temporal):** un bloque concreto de tiempo dividido en un periodo de entrenamiento (pasado) y un periodo de evaluación (futuro inmediato). En nuestro proyecto, cada *fold* evalúa **un año completo**.
- ***Walk-Forward* (avance paso a paso):** en lugar de hacer una única división en el tiempo, avanzamos el reloj año tras año. Primero entrenamos hasta 2018 y predecimos 2019; luego avanzamos un año, entrenamos hasta 2019 y predecimos 2020; y así sucesivamente hasta 2023.
- **Ventana expansiva (*expanding window*):** el inicio del entrenamiento se queda fijo en `2010-01-04` y el final va creciendo cada año. Así, el modelo acumula cada vez más historia (y más episodios de crisis pasadas, esenciales para estimar colas del 10 % y 90 %). *Alternativa:* una **ventana móvil (*rolling window*)** descartaría los años más antiguos para mantener siempre una longitud fija (p. ej., los últimos 5 años).
- **Predicciones *OOF* (*Out-Of-Fold*):** son las predicciones que cada modelo hace sobre el año de evaluación de su *fold*, es decir, **siempre fuera de muestra** (sobre datos que no usó para entrenarse). Al apilar las predicciones de los 5 *folds* anuales (2019, 2020, 2021, 2022 y 2023), obtenemos un único historial continuo de 5 años de predicciones honestas.

---

## 4. Esquema cronológico y formulación del Walk-Forward en el TFM

### 4.1. Esquema visual de la ventana expansiva (2019–2023)

```mermaid
flowchart LR
    subgraph F1 ["Fold 2019"]
        T1["Train: 2010–2018 (13.584 filas)"] --> E1["OOF Test: 2019 (1.512)"]
    end
    subgraph F2 ["Fold 2020"]
        T2["Train: 2010–2019 (15.096 filas)"] --> E2["OOF Test: 2020 (1.518)"]
    end
    subgraph F3 ["Fold 2021"]
        T3["Train: 2010–2020 (16.614 filas)"] --> E3["OOF Test: 2021 (1.512)"]
    end
    subgraph F4 ["Fold 2022"]
        T4["Train: 2010–2021 (18.126 filas)"] --> E4["OOF Test: 2022 (1.506)"]
    end
    subgraph F5 ["Fold 2023"]
        T5["Train: 2010–2022 (19.632 filas)"] --> E5["OOF Test: 2023 (1.500)"]
    end
```

### 4.2. Formulación matemática de las particiones

**1. Problema que resuelve:** definir sin ambigüedad qué fechas pertenecen al entrenamiento y cuáles a la evaluación en cada año $Y$, asegurando que los seis bancos viajen siempre juntos.

**2. Fórmula:**

$$\mathcal{T}_Y = \{(i, t) : \text{año}(t) < Y\}, \qquad \mathcal{E}_Y = \{(i, t) : \text{año}(t) = Y\}, \qquad Y \in \{2019, 2020, 2021, 2022, 2023\}$$

**3. Definición de símbolos:**
- $i \in \{\text{BAC}, \text{C}, \text{GS}, \text{JPM}, \text{MS}, \text{WFC}\}$: índice que identifica a cada uno de los 6 bancos.
- $t$: fecha de sesión bursátil (día laborable con mercado abierto).
- $(i, t)$: una observación concreta (un banco en un día concreto).
- $\mathcal{T}_Y$: conjunto (*set*) de entrenamiento para el *fold* del año $Y$.
- $\mathcal{E}_Y$: conjunto de evaluación fuera de muestra (OOF) para el año $Y$.
- El símbolo $<$ («estrictamente menor») garantiza que ninguna fecha del año $Y$ ni posterior entra en el entrenamiento.

**4. Unidades:** filas del panel (pares banco-sesión).

**5. Interpretación:** todo modelo que predice cualquier día de 2020 solo ha visto datos hasta el `2019-12-31`. Nunca ve marzo de 2020 antes de que ocurra.

**6. Ejemplo práctico con años del TFM:**
En el **Fold 2021**, $\mathcal{T}_{2021}$ contiene todas las sesiones desde el `2010-01-04` hasta el `2020-12-31` ($16.614$ filas = $2.769$ sesiones × 6 bancos). El modelo se entrena con esas filas y predice el año 2021 completo ($\mathcal{E}_{2021}$, $1.512$ filas = $252$ sesiones × 6 bancos).

**7. Aplicación concreta en el TFM:** implementada en `generar_splits_walk_forward(..., mode="expanding")` dentro de [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py).

| Fold externo ($Y$) | Ventana de entrenamiento ($\mathcal{T}_Y$) | Ventana OOF ($\mathcal{E}_Y$) | Filas Train ($N_{\text{train}}$) | Filas OOF ($N_{\text{test}}$) |
|---:|---|---|---:|---:|
| **2019** | `2010-01-04` a `2018-12-31` | `2019-01-02` a `2019-12-31` | 13.584 | 1.512 |
| **2020** | `2010-01-04` a `2019-12-31` | `2020-01-02` a `2020-12-31` | 15.096 | 1.518 |
| **2021** | `2010-01-04` a `2020-12-31` | `2021-01-04` a `2021-12-31` | 16.614 | 1.512 |
| **2022** | `2010-01-04` a `2021-12-31` | `2022-01-03` a `2022-12-30` | 18.126 | 1.506 |
| **2023** | `2010-01-04` a `2022-12-30` | `2023-01-03` a `2023-12-29` | 19.632 | 1.500 |
| **Total OOF** | — | **2019–2023 (1.258 sesiones × 6 bancos)** | — | **7.548** |

---

## 5. Validación temporal anidada (cómo elegir hiperparámetros sin hacer trampa)

### 5.1. Intuición y problema

Supongamos que queremos probar 60 configuraciones distintas de LightGBM para predecir el año 2020. Si probáramos las 60 configuraciones directamente sobre 2020 y nos quedáramos con la que mejor resultado saca en 2020, estaríamos **eligiendo el ganador mirando el examen**. Eso introduciría fuga de selección (*selection leakage*).

### 5.2. Solución: dos niveles de validación (bucle interno + bucle externo)

La **validación temporal anidada** crea un «mini Walk-Forward» **dentro del pasado permitido** para cada año externo $Y$:

1. **Nivel interno (elegir configuración):** para decidir qué hiperparámetros usar en el año $Y$, miramos **únicamente los dos años inmediatamente anteriores** $\{Y-2, Y-1\}$:
   - Entrenamos con años $< Y-2$ y validamos en $Y-2$.
   - Entrenamos con años $< Y-1$ y validamos en $Y-1$.
   - Promediamos el error sobre esos dos años internos (~3.012–3.030 filas). Usar dos años en lugar de uno evita que un único año atípico dicte todos los hiperparámetros.
2. **Nivel externo (evaluar de forma honesta):** con los hiperparámetros ganadores del nivel interno, reentrenamos el modelo con **todo el pasado permitido** ($< Y$) y predecimos el año $Y$, que nunca intervino en la elección.

```mermaid
flowchart TD
    A["Objetivo: predecir Fold Externo 2021 (oculto)"] --> B["Nivel Interno: elegir hiperparámetros solo con pasado"]
    B --> B1["Interno 1: Train 2010–2018 → Val 2019"]
    B --> B2["Interno 2: Train 2010–2019 → Val 2020"]
    B1 & B2 --> C["Seleccionar mejor configuración en 2019+2020"]
    C --> D["Reentrenar con TODO 2010–2020"]
    D --> E["Predecir Fold Externo 2021 (primera vez que se ve)"]
```

| Fold externo ($Y$) | Nivel interno 1 (train → val) | Nivel interno 2 (train → val) | Filas mín. de entrenamiento interno |
|---:|---|---|---:|
| **2019** | `2010–2016` → `2017` | `2010–2017` → `2018` | 10.572 |
| **2020** | `2010–2017` → `2018` | `2010–2018` → `2019` | 12.078 |
| **2021** | `2010–2018` → `2019` | `2010–2019` → `2020` | 13.584 |
| **2022** | `2010–2019` → `2020` | `2010–2020` → `2021` | 15.096 |
| **2023** | `2010–2020` → `2021` | `2010–2021` → `2022` | 16.614 |

---

## 6. Reglas prácticas de protección PIT en el TFM

1. **Contrato del dataset `Gold52`:** el archivo canónico `data/gold_market_sentiment_2010_2023.parquet` (verificado por huella SHA-256 `CANONICAL_GOLD_SHA256` en [`src/shared/parquet_cache.py`](../../src/shared/parquet_cache.py)) contiene `21.132` filas (`3.522` sesiones × `6` bancos) y `55` columnas (`session_date`, `ticker`, `target_overnight_gap` y `52` variables explicativas).
2. **Por qué usamos 51 predictoras (`FEATURES_HIBRIDO_PROD`):** se excluye deliberadamente `news_sent_date_only_t0` porque agrupa noticias del día $t$ sin hora exacta de publicación; incluirla podría filtrar noticias publicadas después de las 09:30 ET.
3. **Agrupación transversal obligatoria:** los 6 bancos se mueven de forma muy parecida el mismo día (correlación $\rho \approx 0{,}75\text{–}0{,}85$). Por eso **nunca** ponemos a JPMorgan del 12 de marzo en entrenamiento y a Bank of America del mismo 12 de marzo en evaluación: los 6 bancos siempre van en bloque por fecha.
4. **Cero doble desplazamiento:** las variables ya desplazadas antes del corte en `src/gold/etl_gold.py` (`vix_close_t1`, `range_1d_t1`, `kre_rv_20d_t1`, `sec_8k_is_earnings_today` con `cutoff_time="09:30"`, sorpresas macro ALFRED con *vintage* PIT) **no se vuelven a desplazar** en los notebooks.
5. **Preprocesamiento y calibración dentro del pasado:** cualquier mediana, peso de muestra (`sample_weight`) o ajuste de calibración se calcula usando únicamente observaciones estrictamente pasadas.
6. **Huellas criptográficas de integridad:** cada OOF guardado pasa por `validar_oof` y genera tres firmas SHA-256 (`oof_alignment_sha256`, `oof_predictions_sha256`, `crossing_keys_sha256`) en [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py) para garantizar que dos modelos comparados evalúan exactamente las mismas filas.

---

## 7. Limitaciones honestas (qué decir ante un tribunal)

1. **Los OOF 2019–2023 son evidencia de desarrollo, no un test virgen:** aunque cada modelo individual nunca vio el futuro al entrenarse, nosotros como investigadores hemos mirado los resultados OOF de 2019–2023 varias veces para elegir escaladores, hiperparámetros y calibradores. Por honestidad científica, ese periodo es nuestra **evidencia de desarrollo**; la validación definitiva del modelo final elegido requerirá un periodo futuro posterior a 2023 nunca tocado.
2. **Ventana expansiva vs. cambios estructurales:** mantener datos desde 2010 aporta muchos ejemplos de colas, pero supone que patrones antiguos siguen siendo parcialmente útiles. (El código soporta `mode="rolling"` con `window_years` si se desea contrastar esta hipótesis).
3. **Ausencia de *embargo* adicional:** como nuestro target es de 1 sola sesión (cierre de ayer a apertura de hoy), el último día de diciembre y el primero de enero no se solapan en el tiempo; si el proyecto predijera horizontes de 5 o 20 días, sí sería obligatorio añadir un periodo de purga (*embargo*).

---

## 8. Referencias

- **Implementación:** [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py) (`validar_contrato_gold_pit`, `generar_splits_walk_forward`, `validar_oof`, `oof_fingerprints`), [`src/gold/etl_gold.py`](../../src/gold/etl_gold.py).
- **Bibliografía:**
  - Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213.
  - López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
  - Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
