# Diseño y Análisis Empírico de la Capa Gold (`gold/market_sentiment_2010_2023.parquet`)

Este documento centraliza el análisis empírico realizado sobre nuestras capas Silver (`2010–2023`), las decisiones de ingeniería de características diseñadas para la Capa Gold y las referencias académicas (*peer-reviewed*) que respaldan cada ventana temporal.

> **Glosario rápido de lectura (términos financieros clave):**
> * **`bps` (puntos básicos):** unidad estándar de variación porcentual en bolsa (**`100 bps = 1 %`**; p. ej., `+196 bps = +1,96 %`).
> * **Túnel $[y_{0.10}, y_{0.90}]$:** banda de confianza empírica del **80 %** donde se espera que caiga el salto de apertura; su **ancho** (`q90 − q10`) funciona como un termómetro directo de incertidumbre/volatilidad.
> * **SEC EDGAR (`8-K`, `10-Q`, `10-K`):** base oficial del regulador bursátil de EE.UU. El **`8-K`** es un aviso urgente de hechos relevantes (resultados, multas, M&A); el **`10-Q`** es el informe financiero trimestral; el **`10-K`** es el informe anual auditado completo.
> * **Spread direccional (`Positivo − Negativo`):** diferencia media de retorno bursátil entre sesiones precedidas por noticias positivas frente a noticias negativas (mide si el sentimiento separa de verdad subidas de bajadas).
> * **`^VIX` (*Índice del Miedo*):** índice calculado en el mercado de opciones del S&P 500 que refleja la volatilidad esperada por los inversores institucionales para los próximos 30 días.
> * **SEP / *Dot Plot* (reuniones FOMC trimestrales):** de las 8 reuniones anuales de la Reserva Federal (Fed), 4 (marzo, junio, septiembre y diciembre, marcadas con más de un año de antelación en su calendario oficial) publican además el *Summary of Economic Projections* (**SEP**), cuyo gráfico de puntos (***Dot Plot***) muestra dónde proyecta cada miembro de la Fed que estarán los tipos de interés en los próximos 2–3 años. Mientras una reunión ordinaria solo dice qué hace la Fed *hoy*, una reunión con *Dot Plot* actualiza toda la hoja de ruta futura de tipos, sacudiendo bonos y expectativas bancarias.

---

## 1. Principios Rectores y Presupuesto Anti-Sobreajuste

* **Objetivo predictivo:** Predecir antes de la apertura NYSE (`08:30–09:30 AM ET`) el **salto logarítmico de cierre a apertura** (`target_overnight_gap` = cierre `16:00 ET` de ayer $\rightarrow$ apertura `09:30 AM ET` de hoy) a un **intervalo de confianza empírico del 80 %** $[y_{0.10}, y_{0.90}]$ mediante Regresión Cuantílica (`LightGBM` / `XGBoost`, *Pinball Loss*).
* **Grano del panel Gold:** `(session_date, ticker)` para los Big 6 bancos de EE.UU. (`JPM`, `BAC`, `WFC`, `C`, `GS`, `MS`) en `2010–2023` ($\approx 21.132$ filas, usando `2009` exclusivamente como *warm-up* para ventanas *rolling*).
* **Zero Data Leakage (regla estricta de alineación temporal):**
  * **Mercado y Macro:** todas las variables cuantitativas van con `shift(1)` (conocidas al cierre de ayer `t-1`).
  * **SEC y Artículos:** `premarket` (antes de `09:30 AM ET`) $\rightarrow$ impacta hoy (`t+0`); `intraday`, `afterhours` y **`date_only`** (sin hora exacta) $\rightarrow$ pasan estrictamente al **siguiente día hábil NYSE** (`t+1`).
* **Zero Ticker Leakage:** El modelo debe generalizar entre bancos. Prohibido incluir `ticker`, precios brutos o conteos absolutos de noticias/volumen que delaten el tamaño mediático del banco (`WFC`/`MS`/`GS` tienen ~2× más noticias que `BAC`).
* **Presupuesto contra sobreajuste:** Debido a la correlación diaria entre los 6 bancos ($\rho \approx 0.75\text{–}0.85$), el tamaño muestral efectivo en cada cola ($q_{0.10}$ y $q_{0.90}$) es de unos **`350–600` días extremos independientes**. Por ello fijamos:
  * **Candidatas en Capa Gold:** `~40–50` variables limpias y ortogonales (`49` definitivas, incluyendo `news_sent_date_only_t0` exclusiva de entrenamiento).
  * **Modelo final (tras Boruta congelado en *train* inicial `2010–2018`):** `15–25` variables fijas para evaluar `2019–2023` sin *selection leakage*, con validación **Walk-Forward**, árboles poco profundos (`max_depth = 3–4`, `min_child_samples = 30–50`) y evaluación estratificada (**Global** vs. **Días con Evento**).

---

## 2. Bloque SEC EDGAR (Form 8-K, 10-Q y 10-K)

### 2.1 Evidencia Empírica sobre Nuestros Datos (`2.908` Form 8-K + `336` Form 10-K/10-Q)

![Impacto Temporal Empírico de Filings SEC EDGAR](../../../img/impacto_temporal_sec.png)

* **Baseline mercado (2010–2023):** `|log_ret_1d|` medio = **`136,7 bps`**; `|overnight_gap|` medio = **`77,4 bps`**.
* **Dominio *Overnight*:** el **`69,4 %`** de los 8-K (`afterhours` + `premarket`) y el **`87,8 %`** de los 10-K/10-Q se publican fuera de horario regular.
* **Ruido estructural filtrado:** el **`76,7 %`** de las `5.611` filas de 8-K son anexos legales/deuda (`deterministic_neutral_*`, `vol_ratio = 0.93×`). Solo 3 ítems (`Item 2.02`, `8.01`, `7.01`) concentran el **`98,2 %`** de la señal polar evaluada por LLM.
* **Comportamiento real por tipo de documento:**
  * **`Item 2.02` (*Earnings*, `n=360`):** `98,1 %` se presenta el día `0`. En `t+0` dispara la volatilidad a **`1.81×`** (`Gap abs. = 192 bps = 2.48×`) y el *spread* direccional a **`+77,5 bps`**. En `t+1` conserva **`1.17×`** y **`+26,3 bps`**. En `t+2` se normaliza (`0.92×`) y pasa a compresión post-resultados (`0.87×–0.92×`).
  * **`Item 8.01` (*Other Events*, `n=438` LLM):** *spread* de **`+66,2 bps`** en `t+0` (fuente principal de malas noticias para $q_{0.10}$), agotado en `t+1` (`+5,8 bps`).
  * **`Item 5.02` (*Directivos*, `n=255`):** `264/266` son neutros y presentan un desfase medio `filing_date - report_date` de **`1,76` días** (ya descontados por Bloomberg). Se excluye del sentimiento para no diluir `2.02`/`8.01`.
  * **Form 10-Q (`n=252`) y Form 10-K (`n=84`):** Llegan una mediana de **`18` días** (10-Q) y **`39` días** (10-K) después del `Item 2.02`. En `t+0` del 10-K no hay choque (`0.89×`, efecto *Lazy Prices*), pero sí digestión de riesgo en **`t+1..t+3`** (`1.12×`, `1.13×`, **`1.20×`**), normalizada en `t+5` (`0.99×`). En 10-Q el repunte ocurre en **`t+0..t+2`** (`1.04×`, **`1.10×`**, **`1.10×`**), normalizado en `t+3` (`0.97×`).

### 2.2 Variables Definitivas SEC para la Capa Gold (`7` columnas)

> **Diseño sin redundancias ni sesgos manuales:**
> * **Sin `max`/`min` redundantes en `t0`:** Como en el ~95 % de días con 8-K sustantivo solo hay un único filing, `sent_t0`, `max_t0` y `min_t0` repetían el mismo valor dividiendo la importancia en Boruta/SHAP. Se agrupa primero por `accession_number` y se deja únicamente **`sec_8k_sent_t0`**.
> * **Memoria corta sin solapamiento (`[t-3..t-1]`):** Se fusionan `lag1` y `0_3d` en una sola columna **`sec_8k_sent_prev_1_3d`** estrictamente sobre sesiones pasadas `[t-3..t-1]` (sin pisar `t0`, ignorando días vacíos `NaN` para no diluir con ceros). El árbol conoce la antigüedad exacta gracias a `days_since_last_8k_llm`.
> * **Sin flags rígidas para 10-Q / 10-K:** Contadores continuos separados (**`days_since_last_10q`** y **`days_since_last_10k`**) para que los árboles aprendan el corte óptimo sin sesgos.

| # | Variable Gold (SEC) | Tipo | Definición (en sesiones hábiles NYSE) | Rol en $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **`sec_8k_sent_t0`** | `float` | Sentimiento medio hoy de **todos los registros `8-K` evaluados por LLM en `processed/sec/`** (`5.611` registros sin asumir neutralidad determinista ni excluir ítems, dejando fuera solo anexos duplicados `EX-99.2` y vacíos; agrupado primero por `accession_number`); `NaN` si no hay. | Sesgo direccional inmediato (`+77 / +66 bps`) y distinción limpia entre `0.0` (filing neutro) y `NaN` (sin filing). |
| 2 | **`sec_8k_sent_prev_1_3d`** | `float` | Media de `sec_8k_sent_t0` estrictamente en `[t-3..t-1]` (sin pisar `t0`, ignorando `NaN`; `NaN` si vacío). | Inercia/normalización reciente (`+26 bps` en `t+1` de `2.02`) sin solapamiento. |
| 3 | **`sec_8k_is_earnings_today`** | `0/1` | `1` en `t+0` si `resolved_8k_items` contiene `2.02` (o `linked_item == "Item 2.02"`, *Results of Operations*, `n=364`). | Ensancha el túnel (`1.81×` vol, `2.48×` gap). |
| 4 | **`sec_8k_has_overnight_t0`** | `0/1` | `1` si hubo `8-K` en canal `overnight` (`afterhours` ayer, fin de semana/festivo o `premarket` hoy). | Distingue si el 8-K salió con bolsa cerrada (golpea directo al `overnight_gap`). |
| 5 | **`days_since_last_8k_llm`** | `int` | Sesiones NYSE desde el último `8-K` evaluado por LLM (capado a `65`). | Informa al árbol la frescura exacta del último evento 8-K. |
| 6 | **`days_since_last_10q`** | `int` | Sesiones NYSE desde el último Form 10-Q (capado a `10`). | Delega al árbol el corte de digestión (`t+0..t+2`) sin memorizar meses. |
| 7 | **`days_since_last_10k`** | `int` | Sesiones NYSE desde el último Form 10-K (capado a `15`). | Captura el pico `t+1..t+3` (`1.20×`) sin actuar como calendario anual de marzo. |

*(El análisis textual profundo tipo "Lazy Prices" de 10-K y 10-Q queda documentado como **Trabajo Futuro** por operar en horizontes de 6–18 meses.)*

---

## 3. Bloque Artículos de Prensa (`27.350` Silver)

### 3.1 Evidencia Empírica sobre Nuestros Datos (`10.855` días activos = `51,4 %` del panel)

![Impacto Temporal Empírico de Artículos de Prensa](../../../img/impacto_temporal_articulos.png)

* **Flujo semicontinuo:** A diferencia de la SEC, el `51,4 %` de los días tienen noticias (media `2,52` artículos/día activo), con balance sano (`27,6 %` pos, `46,1 %` neu, `26,3 %` neg).
* **Hallazgo crítico por sesión (`market_session`):**
  * **`premarket` (hoy):** **`+196,2 bps`** en `t+0` (`1.31×` vol, `1.54×` gap) seguido de **reversión `-29,4 bps`** en `t+1`.
  * **`afterhours` (ayer $\rightarrow$ hoy):** **`+31,2 bps`** en `t+0` (`1.23×` vol) y `+12,4 bps` en `t+1`.
  * **`date_only` (ayer $\rightarrow$ hoy, *Zero Data Leakage*):** **`+22,1 bps`** en `t+0`, absorbido en `t+1` (`+2,0 bps`).
  * **`intraday` (ayer $\rightarrow$ hoy):** **`-18,9 bps`** en `t+0` (ya descontado durante la sesión de ayer $\rightarrow$ reversión a la media hoy).
  * **Conclusión:** Separar sentimiento *overnight* fresco (`premarket` hoy + `afterhours` ayer) de `date_only` + `intraday` de ayer evita cancelar impulso (`+196 bps`) con reversión (`-19 bps`).
* **Intensidad de noticias como predictor de volatilidad:** Días con `4+` noticias registran **`1.18×`** de volatilidad en `t+0` (`1.32×` gap) y mantienen volatilidad elevada hasta **`t+3`** (`1.06×–1.08×`). Para evitar *ticker leakage*, **no** se usa `news_count_t0` bruto sino **`news_rel_vol_20d`** (normalizado por banco).
* **Asimetría Banca Universal vs. Banca de Inversión:** En `macro`, Banca Universal (`JPM, BAC, WFC, C`) registra `1.19×` vol y `+52,2 bps` frente a `1.01×` y `+23,6 bps` en Banca de Inversión (`GS, MS`); en `earnings`, `+46,8 bps` vs. `+17,5 bps`. Por categorías globales, `legal` persiste `t+0..t+3` y `credit` dispara la volatilidad (`1.28×–1.31×`).

### 3.2 Cobertura Horaria por Año (`has_exact_time`) y Justificación del Enfoque de Doble Canal

Una decisión crítica del diseño es **NO degradar todas las noticias a `date_only`** (pese a que el `58,1 %` del histórico carece de hora exacta). Los datos demuestran que degradar a `date_only` destruye el **`+196,2 bps`** de `premarket` reduciéndolo a **`+22,1 bps`** (**pérdida del ~89 % de la señal direccional**), y además rompe la coherencia con el sistema en producción (pre-apertura NYSE), donde el **100 %** de las noticias llegan con marca horaria exacta.

| Periodo | `premarket` | `afterhours` | `intraday` | `date_only` | % con hora exacta | Implicación en *Walk-Forward* |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **2010–2013** | `928` | `908` | `2.633` | `793` | **`80,9 % – 89,7 %`** | Canal *overnight* muy denso |
| **2014–2020** | `2.080` | `796` | `2.908` | `9.030` | **`30,9 % – 68,2 %`** | Convivencia equilibrada de ambos canales |
| **2021–2022** | `118` | `80` | `108` | `3.734` | **`4,8 % – 11,7 %`** | Relevo automático vía `news_sent_general_t0` + `NaN` nativo en *overnight* |
| **2023** | `283` | `327` | `281` | `2.343` | **`27,6 %`** | Recuperación de cobertura horaria |

### 3.3 Tratamiento de Fines de Semana, Festivos y Días sin Noticias

* **Días sin noticias (`48,6 %` del panel):** En las columnas de sentimiento (`overnight`, `general`, `max`, `min`) se deja **`NaN` nativo** (no `0.0`) para que LightGBM/XGBoost distingan *"ausencia de noticias / sin hora exacta en 2021–2022"* frente a *"noticias neutras (`0.0`)"*. En **`news_rel_vol_20d`** sí se imputa **`0.0`** (cero noticias es un valor real).
* **Fines de semana y festivos (`days_since_prev_session` de Silver Mercado):**
  * Valores reales en `2010–2023`: `1` día hábil normal (`16.566`), `2` festivo entre semana (`186`), `3` lunes tras fin de semana (`3.798`), `4` puente (`576`), `5` Huracán Sandy oct. 2012 (`6`).
  * Como NYSE permanece cerrada desde el viernes `16:00 ET` hasta el lunes `09:30 ET`, **todo el bloque** (viernes `afterhours` + sábado + domingo + lunes `premarket`) es **100 % fresco** y se acumula en el `t+0` del lunes (`news_sent_overnight_t0`). Si el sábado hay pánico (`-0.80`) y el domingo calma (`+0.60`), la acumulación en `news_rel_vol_20d` junto con `news_sent_min_t0` / `news_sent_max_t0` y `days_since_prev_session = 3` captura exactamente la tensión que golpeará la apertura del lunes.
  * Solo viernes `intraday` y viernes `date_only` van a `news_sent_general_t0` del lunes (al haber podido descontarse parcialmente el viernes).

* **Volumen de noticias por sesión NYSE (no por días naturales):** Se comprobó empíricamente que un lunes acumula una media de **`1,364` noticias/sesión** frente a **`1,264`** en martes–viernes (solo `+7,9 %`, porque en fin de semana se publica mucha menos prensa). Dividir entre `days_since_prev_session` (`3`) hundiría artificialmente todos los lunes a `0,455`; por ello `news_rel_vol_20d` se calcula estrictamente por **sesiones NYSE** y el efecto fin de semana lo aporta `days_since_prev_session`.
* **Por qué se descarta `days_since_last_news`:** Al crecer la densidad del histórico (`977` noticias en 2010 vs. `3.234` en 2023), un contador de días silenciosos permitiría al árbol memorizar la época en vez de señales de mercado. La ausencia de noticias hoy ya queda cubierta de forma limpia con `NaN` en sentimiento y `0.0` en `news_rel_vol_20d`.

### 3.4 Variables Definitivas de Artículos para la Capa Gold (`7` columnas + `days_since_prev_session`)

> **Separación en 3 canales puros (Train vs. Producción YFinance/Benzinga):** En vez de mezclar `intraday` ayer (`-18,9 bps`, reversión) con `date_only` ayer (`+22,1 bps`) —que se cancelaban mutuamente—, los separamos en **`news_sent_intraday_prev_t0`** (disponible en producción con YFinance/Benzinga) y **`news_sent_date_only_t0`** (**exclusiva de entrenamiento**; en producción irá como `NaN` nativo o se excluirá del modelo productivo sin contaminar el resto de canales).

| # | Variable Gold (Artículos) | Tipo | Definición exacta (*Zero Data & Ticker Leakage*) | Rol en $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **`news_sent_overnight_t0`** | `float` | Sentimiento medio **fresco** (`premarket` hoy + `afterhours` ayer + todo fin de semana/festivo cerrado); `NaN` si no hay. *(Train + Producción)*. | Impulso puro sin descontar (`+196 bps` / `+31 bps`). |
| 2 | **`news_sent_intraday_prev_t0`** | `float` | Sentimiento medio de noticias con hora exacta publicadas durante la sesión regular anterior (`<= 16:00 ET`); `NaN` si no hay. *(Train + Producción)*. | Captura la reversión limpia post-`intraday` (`-18,9 bps`). |
| 3 | **`news_sent_date_only_t0`** | `float` | Sentimiento medio de noticias históricas sin hora exacta (`has_exact_time == False`) desplazadas a la sesión NYSE siguiente; `NaN` si no hay. *(**Solo entrenamiento**)*. | Aporta señal histórica (`+22,1 bps`, clave en `2021–2022`) sin contaminar los canales productivos. |
| 4 | **`news_sent_decay_3d`** | `float` | EMA / *Sentiment Decay* (`halflife = 3` sesiones hábiles NYSE) sobre sesiones **previas (`<= t-1`, con `shift(1)`)**. | Captura el arrastre de los últimos 3 días sin solaparse ni mezclar el `overnight` fresco de `t0`. |
| 5 | **`news_sent_max_t0`** | `float` | Máximo `sentiment_score` en `t0` (`[-1, +1]`); `NaN` si no hay noticias. | Captura el pico alcista más fuerte para $q_{0.90}$. |
| 6 | **`news_sent_min_t0`** | `float` | Mínimo `sentiment_score` en `t0` (`[-1, +1]`); `NaN` si no hay noticias. | Captura el pico bajista más fuerte para $q_{0.10}$ (y `max - min` = tensión). |
| 7 | **`news_rel_vol_20d`** | `float` | `count_t0 / (count.shift(1).rolling(20, min_periods=1).mean() + 1.0)` sobre **sesiones NYSE** (`0.0` si no hay noticias). | Anomalía de volumen normalizada por banco (**cero *ticker leakage***; `1.18×` vol). |

### 3.5 Reglas Técnicas de Implementación (Calidad y Compatibilidad)

1. **Mapeo causal por timestamp real frente al calendario NYSE (en vez de `market_session`):**
   * Los artículos **`date_only` (`has_exact_time == False`)** llevan hora ficticia `00:00` en Silver; para impedir que entren erróneamente como `premarket`, se ignora su hora y se desplazan siempre a la **primera sesión NYSE estrictamente posterior** en el canal `general`.
   * Los eventos con **`has_exact_time == True`** se asignan a la primera sesión NYSE cuya hora de corte (`cutoff_time`, configurable en `src/gold/etl_gold.py`, por defecto `09:30` ET) sea estrictamente posterior a su timestamp. Si el timestamp es posterior al cierre (`16:00` ET) de la sesión NYSE anterior (lo que incluye *afterhours* previo, **fines de semana**, festivos y *premarket* de hoy), va al canal `overnight`; en caso contrario va a `general`. Así las 359 noticias de fin de semana no quedan mal clasificadas como `intraday`.
2. **Cálculo correcto de la EMA en `news_sent_decay_3d`:** Aunque las columnas diarias de sentimiento conservan `NaN` nativo en días sin noticias, al calcular `ewm(halflife=3, adjust=False).mean()` se rellena temporalmente la serie intermedia con `0.0` (`daily_sent.fillna(0.0).ewm(...)`). Sin este paso, `pandas.ewm` congelaría el último sentimiento conocido durante los días silenciosos en lugar de hacerlo decaer hacia `0.0`.
3. **Efecto borde en enero de 2010 (`days_since_last_*`):** A diferencia de Mercado y Macro (que cuentan con todo `2009` de *warm-up*), SEC arranca en enero de `2010`. Los `NaN` previos al primer evento de cada banco se inicializan en el tope de cada contador (`65` para `8k_llm`, `10` para `10q` y `15` para `10k`), evitando tanto valores nulos como ceros falsos al inicio del panel.
4. **Compatibilidad con modelos fuera de LightGBM / XGBoost:** El Parquet Gold mantiene `NaN` nativo en las columnas diarias de sentimiento SEC y Artículos (óptimo para árboles con manejo nativo de ausentes). En la comparativa frente a modelos que no aceptan `NaN` (ej. `QuantileRandomForest` o regresión cuantílica lineal), se aplica `SimpleImputer(strategy="constant", fill_value=0.0)` exclusivamente dentro de su `Pipeline` de entrenamiento.

> **Paridad *train–serving* (`--cutoff-time`):** La ETL Gold (`src/gold/etl_gold.py`) expone el parámetro `--cutoff-time` (por defecto `09:30` ET) para alinear con un único valor la hora exacta de ejecución operativa del cron en producción (p. ej., `08:45` o `09:15` AM ET) con el entrenamiento histórico.

---

## 4. Bloque Cotizaciones y Calendario NYSE (`stocks_2009_2023.parquet`)

### 4.1 Auditoría de Silver (`21` columnas $\rightarrow$ qué entra y qué queda prohibido)

El dataset Silver `processed/yfinance/stocks_2009_2023.parquet` contiene **`22.644` filas** (`2009–2023`), de las cuales **`2009` (`252` sesiones)** actúa exclusivamente como *warm-up* para las ventanas móviles, garantizando **`0` valores nulos** en las **`21.132` sesiones** del panel Gold (`2010–2023`), incluso para la media móvil anual (`200d`).

* **❌ Columnas PROHIBIDAS en bruto como *features* (`11` columnas):**
  * `open, high, low, close, adj_close, adj_open, adj_high, adj_low, adj_factor` (`9`): **no estacionarias y fuente directa de *ticker leakage*** ($\eta^2 = 0,737$: `GS` cotiza en `$66–$375` frente a `BAC` en `$3,8–$44`). Se usan únicamente como materia prima para ratios adimensionales y gráficos.
  * `volume` bruto (`1`): ***ticker leakage* severo** ($\eta^2 = 0,467$: mediana de `74,6 M` acciones/día en `BAC` frente a `3,1 M` en `GS`, `24×` menos). Se transforma en volumen relativo normalizado por banco (`log_rel_vol_20d`).
  * `ticker` (`1`): clave de agrupación, nunca variable del modelo.
* **🎯 Target único en Gold (sin `shift`, sesión `t`):**
  * **`target_overnight_gap = overnight_gap`** ($\ln(\text{adj\_open}_t / \text{adj\_close}_{t-1})$, percentil 10 empírico = **`−1,09 %`**, percentil 90 empírico = **`+1,20 %`**): salto exacto de cierre de ayer (`16:00 ET`) a la apertura de hoy (`09:30 AM ET`), donde se descarga directamente toda la información *afterhours*, de fin de semana y *premarket* (SEC 8-K y prensa).

### 4.2 Evidencia Empírica sobre Nuestros Datos (`N = 21.132` sesiones, 2010–2023)

![Evidencia Empírica de Cotizaciones y Calendario NYSE](../../../img/impacto_cotizaciones_mercado.png)

* **Motor nº 1 del ancho del túnel $[y_{0.10}, y_{0.90}]$:** Cuando `gk_vol_20d` (conocida al cierre `t-1`) pasa del **Quintil 1 (calma)** al **Quintil 5 (estrés)**, el ancho real del túnel del día siguiente se multiplica por **`2,6×`** (de **`2,70 %`** `[-1,33 %, +1,36 %]` a **`6,98 %`** `[-3,45 %, +3,54 %]`).
* **Ranking empírico de correlación de Spearman frente a `|target_overnight_gap|` (todas con `shift(1)`):**
  1. **`gk_vol_20d`**: **`+0,340`** *(supera a la volatilidad clásica cierre-a-cierre, confirmando la mayor eficiencia estadística de Garman-Klass)*.
  2. **`downside_vol_20d`**: **`+0,319`** *(confirma el efecto apalancamiento asimétrico en caídas)*.
  3. **`range_1d_t1`**: **`+0,307`** y **`overnight_vol_20d`**: **`+0,302`** *(el rango máximo–mínimo de ayer y la volatilidad propia de gaps nocturnos superan a `rv_60d`)*.
  4. **`rv_60d`**: **`+0,288`** | **`rv_5d`**: **`+0,284`** | **`drawdown_60d`**: **`-0,262`** | **`dist_sma_200`**: **`-0,198`** | **`pos_in_range_20d`**: **`-0,175`**.
* **Efecto Calendario NYSE (`days_since_prev_session`):** Tras un fin de semana (`3` días) el salto nocturno absoluto (`|overnight_gap|`) sube un **`+14 %`** (`74,9` $\rightarrow$ `85,3 bps`) y tras un puente festivo (`4` días) un **`+29 %`** (`96,8 bps`, con retorno absoluto de `154,3 bps`).

![Validación Empírica de Variables Técnicas de Cotizaciones](../../../img/impacto_variables_tecnicas_cotizaciones.png)

* **Validación visual y explicación intuitiva de las variables técnicas menos obvias (`N = 21.132`):**
  * **`gk_vol_20d` (*Volatilidad intradía de Garman-Klass*):** la volatilidad clásica cierre-a-cierre (`rv_20d`) queda ciega si un banco cae `-8 %` a mediodía y rebota para cerrar en `0 %`. Garman-Klass usa los 4 precios diarios (`O, H, L, C`) para medir la sacudida intradía con **7,4× menos ruido estadístico**, aunque no ve los saltos nocturnos — por eso se complementa con `rv_5d`, `rv_60d`, `downside_vol_20d` y `overnight_vol_20d`.
  * **`downside_vol_20d` (*Semivolatilidad bajista*):** calcula la volatilidad contando únicamente los días negativos del último mes; captura el *efecto apalancamiento* (las caídas disparan más pánico futuro que las subidas equivalentes) y ayuda a abrir la cola bajista $q_{0.10}$.
  * **`pos_in_range_20d` (Panel A):** relación monotónica perfecta — cerrar en **mínimos del mes (`0.0–0.2`)** ensancha el túnel del día siguiente a **`5,30 %`** frente a **`3,35 %`** en máximos del mes (`+58 %`).
  * **`drawdown_60d` (Panel B):** en correcciones trimestrales severas (**`< −15 %`**) el túnel real se multiplica por **`2,3×`** (`7,24 %` frente a `3,16 %` cerca de máximos).
  * **`vol_ratio_5_60` (Panel C):** cuando la volatilidad semanal supera en `> 1,35×` a la trimestral (aceleración), la volatilidad de mañana salta a **`179 bps`** (ancho `5,1 %`) frente a **`122 bps`** (`3,8 %`) en compresión (`< 0,65`).
  * **`clv_t1` (Panel D):** captura la reversión a corto plazo — cerrar ayer en **mínimos (`−1.0 a −0.6`)** precede a un rebote medio de **`+11,1 bps`** hoy (túnel `4,59 %`), mientras que cerrar en **máximos (`+0.6 a +1.0`)** precede a **`−5,2 bps`** (túnel `3,93 %`).
  * **`log_rel_vol_20d`:** cuando el volumen relativo de ayer supera `+0,3` (pico de negociación), el ancho del túnel hoy salta a **`5,55 %`** (`184,8 bps`) frente a **`3,90 %`** en sesiones de bajo volumen.
  * **`amihud_rel_20_60` (*Iliquidez Relativa de Amihud*):** mide la **fragilidad del libro de órdenes** — cuánto se mueve el precio por cada dólar negociado (`|log_ret_1d| / (close × volume)`) en el último mes (`20d`) frente a su propia media trimestral (`60d`, normalizada por banco para cero *ticker leakage*). Es prácticamente ortogonal al volumen (`ρ = +0,045` con `log_rel_vol_20d`) y muestra un fuerte efecto umbral sobre el salto nocturno (`target_overnight_gap`): pasa de un túnel estable de **`2,07 %`** (`69,7 bps`) en el cuartil más líquido a **`2,79 %`** (**`+35 %`**) y **`97,7 bps`** (**`+40 %`**) en el cuartil más frágil/ilíquido.

### 4.3 Variables Definitivas de Cotizaciones (`17`) y Calendario NYSE (`3`) para la Capa Gold

> **Por qué ventanas `5d`, `20d` y `60d` en volatilidad (y por qué se excluye `rv_20d`):** Seguimos la estructura **HAR-RV (*Corsi, 2009*)** en escalas semanal (`5d`), mensual (`20d`) y trimestral (`60d`). En la escala mensual (`20d`) se elimina `rv_20d` por presentar correlación `0,88` con `gk_vol_20d` y `0,84` con `downside_vol_20d` (quedándonos con las 3 variantes especializadas de 20d: `gk_vol_20d` intradía, `overnight_vol_20d` nocturna y `downside_vol_20d` bajista, todos los pares `< 0,81`). En tendencia anual, **`dist_sma_200`** aporta referencia estacionaria sin nulos gracias al *warm-up* de `2009`.

| # | Variable Gold | Origen | `shift(1)` | Fórmula / Definición | Qué aporta al túnel $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | **`log_ret_1d_t1`** | Silver directo | Sí | $\ln(\text{adj\_close}_{t-1} / \text{adj\_close}_{t-2})$ | Retorno total de ayer (inercia / reversión 1d). |
| 2 | **`overnight_gap_t1`** | Silver directo | Sí | $\ln(\text{adj\_open}_{t-1} / \text{adj\_close}_{t-2})$ | Salto nocturno de ayer (33–42 % de la varianza diaria). |
| 3 | **`clv_t1`** | Silver directo | Sí | $\frac{(C-L)-(H-C)}{(H-L) + \varepsilon} \in [-1, +1]$ | *Close Location Value*: presión compradora (`+1`) o vendedora (`-1`) al cierre (`eps = 1e-8`). |
| 4 | **`range_1d_t1`** | Gold (`adj_H/L`) | Sí | $\ln(\text{adj\_high}_{t-1} / \text{adj\_low}_{t-1})$ | Amplitud **máx–mín del día anterior** ($\rho = +0,307$ vs. `\|overnight_gap\|`). |
| 5 | **`rv_5d`** | Gold (`log_ret`) | Sí | `std(log_ret_1d, 5)` | Volatilidad realizada **corto plazo** (1 semana, HAR-RV). |
| 6 | **`rv_60d`** | Gold (`log_ret`) | Sí | `std(log_ret_1d, 60)` | Volatilidad realizada **largo plazo** (1 trimestre). |
| 7 | **`gk_vol_20d`** | Gold (`adj_OHLC`) | Sí | $\sqrt{\frac{1}{20}\sum [0.5\ln(H/L)^2 - (2\ln 2 - 1)\ln(C/O)^2]}$ | Volatilidad intradía *Garman-Klass* 20d ($\rho = +0,340$ vs. `\|overnight_gap\|`). |
| 8 | **`overnight_vol_20d`** | Gold (`overnight_gap`) | Sí | `std(overnight_gap, 20)` | Volatilidad reciente **específica del salto nocturno** ($\rho = +0,302$ vs. target). |
| 9 | **`vol_ratio_5_60`** | Gold (`rv_5/60`) | Sí | `rv_5d / (rv_60d + 1e-6)` | Aceleración (`>1`) o compresión (`<1`) de la volatilidad actual. |
| 10 | **`downside_vol_20d`** | Gold (`log_ret<0`) | Sí | $\sqrt{\text{mean}_{20d}(\min(r, 0)^2)}$ | Semivolatilidad bajista (*leverage effect* $\rightarrow$ abre cola $q_{0.10}$). |
| 11 | **`ret_5d`** | Gold (`log_ret`) | Sí | `sum(log_ret_1d, 5)` | Retorno acumulado **corto plazo** (1 semana). |
| 12 | **`ret_20d`** | Gold (`log_ret`) | Sí | `sum(log_ret_1d, 20)` | Retorno acumulado **medio plazo** (1 mes). |
| 13 | **`pos_in_range_20d`** | Gold (`adj_H/L/C`) | Sí | $\frac{C_{t-1} - \min_{20d}(L)}{\max_{20d}(H) - \min_{20d}(L) + \varepsilon} \in [0, 1]$ | Posición en el rango **máx–mín de `20d`** (soportes/resistencias sin *leakage*, `eps = 1e-8`). |
| 14 | **`drawdown_60d`** | Gold (`adj_close`) | Sí | $C_{t-1} / \max_{60d}(C) - 1 \le 0$ | Caída desde el **máximo de `60d`** (detector de estrés/crisis, $\rho = -0,262$). |
| 15 | **`dist_sma_200`** | Gold (`adj_close`) | Sí | $C_{t-1} / \text{SMA}_{200} - 1$ | Régimen de tendencia **anual** (alcista `>0` vs. bajista `<0`). |
| 16 | **`log_rel_vol_20d`** | Gold (`volume`) | Sí | $\ln\big(\frac{\text{vol}_{t-1} + 1}{\text{ma20}(\text{vol})_{t-2} + 1}\big)$ | Actividad relativa normalizada por banco (**cero *ticker leakage***). |
| 17 | **`amihud_rel_20_60`** | Gold (`ret/vol/px`) | Sí | $\frac{\text{ma}_{20d}(\lvert r\rvert / (\text{close}\cdot V + \varepsilon))}{\text{ma}_{60d}(\lvert r\rvert / (\text{close}\cdot V + \varepsilon)) + \varepsilon}$ | Fragilidad del libro de órdenes (`close·V` consistente ante *splits*; Q4 ilíquido: **`+35 %`** túnel de *gap*, `+40 %` `\|gap\|`). |
| 18 | **`days_since_prev_session`** | Silver directo | **No** | Días naturales cerrados (`1, 2, 3, 4, 5`) | Calendario NYSE conocido antes de abrir (+14 %/+29 % en *overnight gap*). |
| 19 | **`is_quarter_end`** | Silver directo | **No** | `0/1` última sesión de mar, jun, sep o dic | *Window dressing* institucional y ajustes regulatorios de balance bancario. |
| 20 | **`is_ex_dividend`** | Silver directo | **No** | `0/1` día de descuento del dividendo trimestral | Flujos atípicos de arbitraje y volumen en fechas ex-dividendo. |

---

## 5. Bloque Macroeconómico, Crédito, Banca Regional y Calendario Macro

### 5.1 Auditoría de Silver Macro y Ampliación con 4 ETFs Institucionales (`HYG`, `LQD`, `KRE`, `TLT`)

Además de los 4 índices ya presentes en `processed/yfinance/macro_2009_2023.parquet` (`^VIX`, `^GSPC`, `^TNX`, `^IRX`), incorporamos **4 ETFs líquidos** desde capa Bronze/Silver (`0` nulos en `yfinance` en todo `2009–2023`) para cubrir 3 dimensiones críticas del riesgo bancario ausentes en el S&P 500: **estrés de bonos soberanos (`TLT`)**, **riesgo de impago corporativo (`HYG − LQD`)** y **estrés del sector bancario regional (`KRE`)** sin acoplar los 6 bancos entre sí.

* **❌ Qué NO entra en Gold (y por qué):**
  * `spx_close`, `tnx_close`, `irx_close` brutos: no estacionarios o fuera de rango en *Walk-Forward* (`2022–2023`).
  * `term_spread_10y_3m` en nivel: solo presenta **2 inversiones** en 14 años (`2019` y `2022–2023`), con riesgo de memorizar épocas concretas.
  * `tnx_chg_5d_t1`: sustituida por **`tlt_rv_20d_t1`** (2,5× más potente y evita la colinealidad `+0,68` con `hyg_lqd_spread_5d_t1`).
  * `spx_rv_20d` y `peers_ret_1d_t1`: la primera es colineal con `vix_close_t1` (`~0,85`); la segunda acoplaría los 6 bancos entre sí (resuelto limpiamente de forma externa con `KRE`).

### 5.2 Evidencia Empírica sobre Nuestros Datos (`N = 21.132`, 2010–2023)

![Evidencia Empírica Macroeconómica](../../../img/impacto_macro_mercado.png)

* **Predictor nº 1 absoluto del ancho del túnel (`vix_close_t1`, $\rho = +0,352$ vs. `|target_overnight_gap|`):** al pasar del Quintil 1 (`VIX 9–13`) al Quintil 5 (`VIX 23–83`), el ancho real del túnel se multiplica por **`2,64×`** (`2,66 %` $\rightarrow$ `7,01 %`). Se complementa con **`vix_ratio_20d`** (`> 1,15` $\rightarrow$ túnel `5,61 %`, `+51 %`).
* **Volatilidad de renta fija (`tlt_rv_20d_t1`, $\rho = +0,190$):** proxy líquido y replicable del **ICE BofA MOVE Index** (*"el VIX de los bonos del Tesoro"*, vigilado a diario en mesas de tesorería bancaria porque los bonos del Tesoro son el colateral del sistema bancario y su volatilidad genera pérdidas latentes en cartera). Separa el túnel de **`1,70 %`** a **`4,05 %`** (`2,4×`) y es ortogonal al crédito (`+0,06`).
* **Riesgo de crédito corporativo (`hyg_lqd_spread_5d_t1`, $\rho = -0,085$):** diferencia de retornos de 5 días entre bonos *High Yield* (`HYG`) y *Investment Grade* (`LQD`), **100 % estacionaria** (siempre centrada en `0 %`, sin riesgo de memorizar años) y prácticamente ortogonal a todo (`−0,09` con VIX). En el decil de estrés crediticio abre el túnel del salto nocturno a **`3,45 %`** frente a `2,61 %` en calma.
* **Estrés bancario regional desacoplado (`kre_vs_spx_1d_t1` y `kre_rv_20d_t1`):** el ETF **`KRE`** corrige el sesgo tecnológico del S&P 500 y detecta crisis puramente bancarias (como SVB 2023) sin acoplar los 6 bancos del panel. `kre_rv_20d_t1` logra **$\rho = +0,252$** (túnel **`1,53 % → 4,68 %`**, `3,1×`) y `kre_vs_spx_1d_t1` es 100 % ortogonal (`0,00` con VIX).
* **Sensibilidad bancaria continua (`beta_spx_60d`) y movimiento propio (`rel_ret_vs_spx_1d_t1`):** la *beta* móvil mide cuánto amplifica cada banco los movimientos del S&P 500 (`MS: 1,50×` frente a `WFC: 1,17×`), diferenciando perfiles de riesgo sin *ticker leakage*. `rel_ret_vs_spx_1d_t1` aísla si una caída ayer fue propia del banco o de toda la bolsa.
* **Calendario y sorpresas macroeconómicas (IPC Subyacente, FOMC y descarte empírico del PIB — ver `Yfinance_Silver_EDA.ipynb` §5C, §5D y §5E):**
  * **IPC Subyacente (`cpi_core_accel_z_t0`, sustituyendo a `is_cpi_day`):** saber solo *"hoy sale el IPC: sí o no"* (`is_cpi_day`) casi no ayuda (`78,5 bps = 1,06×`, `p = 0,20`), porque si el dato sale tranquilo la bolsa abre normal. Tampoco sirve el IPC general (`CPIAUCNS`, `Spearman = +0,009`), porque la gasolina y los alimentos meten mucho ruido. Lo que **sí funciona** es la **inflación subyacente** (*Core CPI* `CPILFENS` NSA, sin energía ni alimentos y **sin revisiones posteriores**): en vez de dar al modelo el porcentaje bruto (ej. `9 %` en 2022, que haría memorizar ese año), medimos **si la inflación se está acelerando (`+`, mala noticia) o frenando (`-`, buena noticia) respecto al ritmo del último año** mediante un ***z-score* causal de 12 meses**. El dato sale a las `08:30 AM ET` (una hora antes de abrir) y muestra una relación direccional muy clara y consistente: cuando se acelera, los bancos tienden a abrir cayendo, y cuando se frena, subiendo (**`Spearman = -0,206, p = 0,007**`** global; **`-0,208, p = 0,016*`** en los años tranquilos `2010–2020`; **`-0,203`** en `2021–2023`). Los días sin anuncio queda vacía (`NaN`), evitando memorizar épocas y manteniendo intacto el total de `49` variables.
    * **Qué es un *z-score* y por qué se aplica aquí:** un *z-score* mide **cuán sorprendente es un dato respecto a lo habitual** (`(dato − media_12m_previos) / desviación_12m_previos`). En un año tranquilo como `2015`, un salto de `+0,2` puntos en la inflación es una gran sorpresa (`z ≈ +2`), mientras que en `2022` es algo rutinario (`z ≈ +0,4`). Estandarizar con los 12 meses anteriores (estrictamente causal, sin mirar al futuro) pone todas las épocas en una misma escala comparable —en `2010–2023`, el `90,5 %` de los anuncios cae entre **`-2,0` y `+1,8`** (mediana `+0,04`, extremos históricos `-5,70` y `+4,88`)— evitando que el modelo memorice años concretos.
    * **Desglose del nombre `cpi_core_accel_z_t0`:**
      * **`cpi`** → *Consumer Price Index* (IPC, igual que la columna anterior `is_cpi_day`).
      * **`core`** → subyacente (sin gasolina ni alimentos, para distinguirlo del IPC general).
      * **`accel`** → aceleración (si la inflación está subiendo más rápido `+` o frenándose `-` frente al mes anterior).
      * **`z`** → estandarizada (*z-score*) respecto a los últimos 12 meses (`0` = normal, `+1/+2` = aceleración fuerte, `-1/-2` = frenazo fuerte).
      * **`t0`** → disponible hoy antes de abrir la bolsa (`08:30 AM ET` → apertura `09:30 AM ET`), igual que `sec_8k_sent_t0` o `news_sent_overnight_t0` (frente a las variables `_t1`, que vienen del cierre de ayer).
  * **Descarte empírico del PIB Avance (`GDPC1_QOQ_ANN`, §5E):** en 14 años solo hay `56` anuncios trimestrales y los bancos no muestran diferencia frente a un día normal (`75,0 bps = 0,94×`, `p = 0,41`, sin relación por sorpresa). Además, casi **8 de cada 10 anuncios (`76,8 %`, `43/56`) coinciden con la semana del FOMC**; al limpiar ese solapamiento solo quedan `13` días en 14 años (`p = 0,29`). Por tanto, **no entra en Gold** para no introducir ruido.

![Impacto Temporal Empírico del IPC EE.UU.](../../../img/impacto_temporal_ipc.png)

![Impacto Temporal Empírico del PIB Avance EE.UU.](../../../img/impacto_temporal_pib.png)

  * **Comportamiento empírico FOMC (`14:00 ET`, ver `Yfinance_Silver_EDA.ipynb` §5C):** el Event Study sobre `2010–2023` (baseline `|gap| = 81,5 bps`, túnel `P90–P10 = 2,32 %`) demuestra que el FOMC **no** es un choque aislado de 1 día, sino un patrón asimétrico en tres fases:
    1. **Compresión pre-FOMC + *drift* (`tau = -4..0`):** en la mañana del anuncio (`tau = 0`, `09:30 ET`, antes de las `14:00 ET`), `|overnight_gap|` cae a **`63,4 bps` (`0,78×`, `p = 0,016*`)** y el túnel se estrecha a **`1,74 %` (`0,75×`)** en **4/4 regímenes de tipos**, acompañado de un sesgo positivo de **`+23,1 bps`** (`+26,0 bps` excluyendo CPI/Earnings; *Pre-FOMC Announcement Drift*, Lucca & Moench, 2015).
    2. **Choque intradía (`tau = 0`, `14:00 ET`) y cola post-FOMC (`tau = +1..+3`):** el intradía salta a `123,5 bps` (`1,11×`) y el túnel *overnight* se abre a **`2,66 %`** en `tau = +1` (`p = 0,026*`, reversión `-14,3 bps`), **`2,55 %`** en `tau = +2` y **`2,68 %`** en `tau = +3` (`87,7 bps`, `p = 0,015*`; `2,70 %` limpio), normalizándose bruscamente en `tau = +4` (`2,11 %`).
    3. **Efecto *Dot Plot* / SEP (mar, jun, sep, dic — 100 % público con >1 año de antelación):** las 4 reuniones anuales con proyecciones económicas (SEP) amplifican la compresión en `tau = 0` (`1,66 %` vs. `1,80 %`), disparan el intradía a `143,1 bps` (`+37 %` vs. `104,1 bps`) y mantienen el túnel abierto en `tau = +2..+3` en **`2,85 %`** frente a **`2,35 %`** (ya normalizado) en las reuniones ordinarias.
  * **Diseño resultante (`cap = 5`, sustituyendo `is_fomc_prev_day`):** dos contadores acotados a `5` sesiones hábiles (`days_to_next_fomc` $\in [0, 5]$ y `days_since_last_fomc` $\in [1, 5]$, que subsume `is_fomc_prev_day` cuando vale `1`, evitando sobreajustar ruido en $|\tau| \ge 5$) más la bandera **`is_fomc_sep_window`** (`1` solo en `tau ∈ [0, +3]` de reuniones SEP, evitando memorizar meses).

![Impacto Temporal Empírico de Anuncios FOMC](../../../img/impacto_temporal_fomc.png)

  * **Elecciones Generales (Presidenciales) y *Midterms* de EE.UU. (§5F — fuera del árbol ML, sí como capa de seguridad en producción):** las fechas electorales vienen fijadas por ley (primer martes tras el primer lunes de noviembre de cada año par), por lo que se calculan con una fórmula matemática exacta sin APIs ni mantenimiento. El análisis sobre `2010–2023` (`[-20, +10]` sesiones) deja tres conclusiones muy claras:
    1. **Las *Midterms* (`2010, 2014, 2018, 2022`) no mueven la apertura bancaria:** el miércoles posterior los bancos se mueven incluso menos que un día normal (`59,9 bps = 0,78×`, túnel `1,58 %`). **Descartadas.**
    2. **Antes de las Presidenciales (`[-10, -1]`) el mercado sí se pone nervioso, pero ya lo ve el modelo:** la semana previa el `VIX` sube de `18,6` a **`25,1` (+35 %)** mientras la apertura sigue tranquila esperando el resultado (`70,8 bps = 0,91×`). Como `vix_close_t1` y `vix_ratio_20d` ya están en Gold, el modelo ML ya detecta esa tensión previa sin añadir nada.
    3. **El golpe real llega el miércoles (`tau = +1`) y jueves (`tau = +2`) tras Presidenciales:** en las 3 elecciones presidenciales (`2012`: `-244 bps`, `2016`: `+188 bps`, `2020`: `-194 bps`), el miércoles dispara el salto de apertura a **`208,8 bps` (`2,70×` un día normal)** con un túnel de **`5,03 %`** (y el jueves sigue alto en **`114,9 bps` = `1,48×`**), justo cuando el `VIX` empieza a bajar. Como en entrenamiento (`2010–2018`) solo hay **2 ejemplos** (`12` filas, por debajo de `min_child_samples = 30–50`), un árbol ML no puede aprenderlo y lo ignoraría. Por ello **no se añade al árbol Gold** (seguimos en `49` candidatas), sino que se define como una **capa de seguridad (*risk overlay*) a la salida del servicio de inferencia** para `tau ∈ [+1, +2]` de años presidenciales (`2024, 2028, 2032...`): no fuerza dirección (porque a veces sube y a veces baja), pero alerta de riesgo extremo y abre simétricamente las paredes del túnel alrededor de la mediana `q50`.

![Impacto Temporal Empírico de Elecciones EE.UU.](../../../img/impacto_temporal_elecciones.png)

### 5.3 Variables Definitivas Macro y Calendario Macro para la Capa Gold (`15` columnas)

| # | Variable Gold (Macro) | Origen | `shift(1)` | Fórmula / Definición | Qué aporta al túnel $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | **`vix_close_t1`** | Silver Macro | Sí | Nivel de cierre del `^VIX` ayer (estacionario) | **Predictor nº 1** del ancho del túnel ($\rho = +0,352$ vs. `\|overnight_gap\|`). |
| 2 | **`vix_ratio_20d`** | Gold Macro | Sí | `vix_close / ma_20d(vix_close)` | Detecta repuntes súbitos de pánico (`>1,15` $\rightarrow$ túnel `5,61 %`). |
| 3 | **`tlt_rv_20d_t1`** | Gold (`TLT`) | Sí | `std(log_ret(TLT), 20)` | Proxy del MOVE Index: estrés en bonos soberanos ($\rho = +0,190$, túnel `2,4×`). |
| 4 | **`hyg_lqd_spread_5d_t1`** | Gold (`HYG/LQD`) | Sí | `ret_5d(HYG) - ret_5d(LQD)` (estacionaria) | Riesgo de crédito corporativo privado (ortogonal; estrés $\rightarrow$ túnel `3,45 %`). |
| 5 | **`kre_vs_spx_1d_t1`** | Gold (`KRE/SPX`) | Sí | `log_ret_1d(KRE) - spx_log_ret_1d` | Choque bancario regional aislado del S&P 500 tecnológico (ej. SVB 2023). |
| 6 | **`kre_rv_20d_t1`** | Gold (`KRE`) | Sí | `std(log_ret(KRE), 20)` | Volatilidad sostenida del sector bancario EE.UU. ($\rho = +0,252$, túnel `3,1×`). |
| 7 | **`spx_log_ret_1d_t1`** | Silver Macro | Sí | Retorno diario del S&P 500 ayer | Pulso direccional externo e independiente de Wall Street. |
| 8 | **`spx_ret_5d_t1`** | Gold Macro | Sí | `sum(spx_log_ret_1d, 5)` | Tendencia semanal de Wall Street ($\rho = -0,114$ vs. `\|overnight_gap\|`). |
| 9 | **`rel_ret_vs_spx_1d_t1`** | Gold (Cruce) | Sí | `log_ret_1d_t1 - spx_log_ret_1d_t1` | **Alpha idiosincrático del banco ayer** (separa shock propio vs. mercado). |
| 10 | **`beta_spx_60d`** | Gold (Cruce) | Sí | $\text{Cov}_{60d}(r_{\text{banco}}, r_{\text{SPX}}) / \text{Var}_{60d}(r_{\text{SPX}})$ | Sensibilidad de riesgo continua del banco (cero *ticker leakage*). |
| 11 | **`tnx_chg_1d_t1`** | Silver Macro | Sí | Variación diaria del bono 10 años (`^TNX`) | Reacción inmediata a inflación/Fed (correlación `+0,30` a `+0,38` con banca). |
| 12 | **`cpi_core_accel_z_t0`** | FRED/ALFRED (`CPILFENS`) | **No** (`08:30 ET`) | `float`: z-score causal 12m de la aceleración del IPC subyacente NSA (`NaN` si no hay IPC hoy) | Indica si la inflación "limpia" se acelera (`+` → apertura bajista) o se frena (`-` → alcista), estable en `2010–2020` y `2021–2023` (`Spearman = -0,206, p = 0,007`). |
| 13 | **`days_to_next_fomc`** | Calendario Fed | **No** | `int` (`0..5`, cap `5`): sesiones NYSE hasta el próximo FOMC **programado** (excl. emergencias) | Captura la compresión pre-FOMC (`tau = 0`: túnel `1,74 %`, `0,78×`) y *pre-FOMC drift* (`+23,1 bps`) sin *leakage*. |
| 14 | **`days_since_last_fomc`** | Calendario Fed | **No** | `int` (`1..5`, cap `5`): sesiones NYSE desde el último FOMC **programado** (`== 1` subsume `is_fomc_prev_day`) | Captura la expansión y cola de digestión post-FOMC en `tau = +1..+3` (`2,55 %–2,68 %`) y normalización en `+4`. |
| 15 | **`is_fomc_sep_window`** | Calendario Fed | **No** | `0/1` igual a `1` solo en `tau ∈ [0, +3]` de reuniones trimestrales con **SEP / *Dot Plot*** (mar/jun/sep/dic) | Diferencia las 4 reuniones con proyecciones (`2,72 %–2,85 %` en `+1..+3`) de las ordinarias (`2,35 %`) sin memorizar meses. |

---

## 6. Resumen Global de la Capa Gold (`49` Candidatas + `1` Target)

| Bloque | Nº Variables | Alineación Temporal | Papel Principal |
| :--- | :---: | :--- | :--- |
| **1. SEC EDGAR (`8-K`, `10-Q`, `10-K`)** | `7` | `premarket` $\rightarrow$ `t+0`; resto $\rightarrow$ `t+1` | Choque regulatorio *overnight* (todos los `8-K` LLM sin excluir neutros), resultados `Item 2.02` y ciclos periódicos |
| **2. Artículos de Prensa (`Claude`)** | `7` | `premarket` $\rightarrow$ `t+0`; `intraday` y `date_only` (*train-only*) $\rightarrow$ `t+1` | Sentimiento fresco *overnight*, reversión `intraday`, señal histórica `date_only` (*train-only*) y anomalía de volumen |
| **3. Cotizaciones (`stocks`)** | `17` | Estricto `shift(1)` (cierre `t-1`) | Volatilidad HAR-RV / Garman-Klass / `overnight_vol_20d`, rangos, Amihud y liquidez |
| **4. Calendario NYSE** | `3` | Sin `shift(1)` (conocido antes de abrir) | Fines de semana/puentes, cierres de trimestre y fechas ex-dividendo |
| **5. Macro, Crédito, Banca (`KRE`) y CPI/FOMC** | `15` | `shift(1)` (y sin `shift` en calendario CPI/FOMC programado) | `^VIX`, estrés bonos (`TLT`), crédito (`HYG−LQD`), `KRE`, SPX, Beta 60d, CPI y ventana FOMC/SEP (`cap = 5`) |
| **TOTAL CANDIDATAS GOLD** | **`49`** | **Zero Data & Ticker Leakage** | **Pasa por Boruta (congelado en `2010–2018`) $\rightarrow$ `15–25` variables finales** |
| **Target ($y_t$)** | **`1`** | Apertura `09:30 AM ET` (sin `shift`) | `target_overnight_gap` ($\ln(\text{adj\_open}_t / \text{adj\_close}_{t-1})$) $\rightarrow$ cuantiles $[y_{0.10}, y_{0.90}]$ |

> **Nota sobre estructura temporal del VIX (`^VIX / ^VIX3M`):** Para estrategias de medio/largo plazo el cociente a 3 meses (*contango* vs. *backwardation*) sería muy informativo, pero para nuestro horizonte inmediato de apertura diaria mantenemos `vix_close_t1` + `vix_ratio_20d` por mayor simplicidad y enfoque de corto plazo.

---

## 7. Fuentes Académicas (*Peer-Reviewed*) y a Qué Decisión Afectan

| Estudio (*Peer-Reviewed*) | Hallazgo Cuantificable Principal | A Qué Decisión de Nuestra Capa Gold Afecta |
| :--- | :--- | :--- |
| **Ben-Rephael, A., Da, Z., Easton, P. D., & Israelsen, R. D. (2022).** *Who Pays Attention to SEC Form 8-K?* **The Accounting Review**, 97(5), 59–88. | **62,7 %–63,5 %** de los 8-K ya tienen cobertura en Bloomberg el día del evento (en prensa salta del 16 % al 33 % el día del filing; en `Item 5.02`, del 12 % al 43 %). En *large-caps*, la absorción es casi inmediata. | Justifica **excluir `Item 5.02`** del sentimiento 8-K (lag medio `1,76` d) y usar **ventanas cortas sin solapamiento (`t0` y `prev_1_3d`)** en vez de arrastres de semanas. |
| **Lerman, A., & Livnat, J. (2010).** *The New Form 8-K Disclosures.* **Review of Accounting Studies**, 15(4), 752–778. | Volumen y volatilidad anormal concentrados en **`[0, +1]`** tras la reforma SEC de 2004 (plazo 4 días hábiles); solo ciertos ítems fundamentales muestran *drift*. | Respalda el bloque **SEC 8-K (`t0` y `prev_1_3d`)** y aislar **`Item 2.02`** (`sec_8k_is_earnings_today`). |
| **Li, E. X., & Ramesh, K. (2009).** *Market Reaction Surrounding the Filing of Periodic SEC Reports.* **The Accounting Review**, 84(4), 1171–1208. | Los anuncios previos de resultados (8-K `2.02`) preemptan la reacción inmediata del 10-Q; en 10-K la reacción es mayor en ventanas de **~5 días** en cierre de periodo. | Explica por qué 10-Q/10-K llegan `18`/`39` días tras `2.02` sin choque en `t+0` y valida modelarlos con **contadores temporales sin NLP** en esta fase. |
| **Griffin, P. A. (2003).** *Got Information? Investor Response to Form 10-K and Form 10-Q EDGAR Filings.* **Review of Accounting Studies**, 8(4), 433–460. | Exceso de retorno absoluto y volumen en **días `0`, `+1` y `+2`**, sistemáticamente más intenso en **10-K** que en **10-Q**. | Justifica separar **`days_since_last_10q`** y **`days_since_last_10k`** para diferenciar el impacto mayor del informe anual. |
| **Loughran, T., & McDonald, B. (2011).** *When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks.* **The Journal of Finance**, 66(1), 35–65. | Establecen **`[0, +3]` días hábiles** (4 sesiones) como ventana estándar de absorción de mercado tras la publicación de un Form 10-K. | Confirma el pico empírico `t+1..t+3` (`1.20×`) de nuestros 10-K que el árbol captura directamente vía **`days_since_last_10k`**. |
| **Cohen, L., Malloy, C., & Nguyen, Q. (2020).** *Lazy Prices.* **The Journal of Finance**, 75(3), 1371–1415. | **Cero reacción** en `t+0` ante cambios textuales en 10-K/10-Q; deriva lenta de **6 a 18 meses** (hasta `188 bps/mes` de *alpha*). | Justifica que el análisis textual año-contra-año de 10-K/10-Q **no** encaja en predicción diaria $t+1$ y se documente como **Trabajo Futuro**. |
| **Drake, M. S., Roulstone, D. T., & Thornock, J. R. (2015).** *The Determinants and Consequences of Information Acquisition via EDGAR.* **Contemporary Accounting Research**, 32(3), 1128–1161. | La descarga y atención en EDGAR se concentra en los primeros días tras el filing y decae rápidamente después. | Respalda incluir los contadores **`days_since_last_10q`** y **`days_since_last_10k`** para capturar el pico inicial de atención y su decaimiento. |
| **Heston, S. L., & Sinha, N. R. (2017).** *News vs. Sentiment: Predicting Stock Returns from News Stories.* **Financial Analysts Journal**, 73(3), 67–83. | Las noticias **diarias** predicen retornos solo **1 a 2 días**; las positivas se absorben rápido y las negativas muestran deriva más prolongada; el tono agregado semanal persiste más. | Explica el decaimiento en `t+1` de nuestros artículos y justifica separar el choque diario (`t0`) de una señal suavizada de **3 días** (`news_sent_decay_3d`) + **`news_sent_min_t0`**. |
| **Tetlock, P. C. (2007) & Tetlock et al. (2008).** *Giving Content to Investor Sentiment* / *More Than Words.* **The Journal of Finance**, 62(3) & 63(3). | El pesimismo mediático genera presión a corto plazo con **reversión hacia fundamentales en ~4 días**; las noticias específicas de empresa se incorporan rápidamente. | Explica la reversión empírica en `t+1` de `premarket` (`-29,4 bps`) y en `t+0` de `intraday` de ayer (`-18,9 bps`), justificando **separar `overnight` de `intraday/date_only`**. |
| **Glasserman, P., & Mamaysky, H. (2019).** *Does Unusual News Forecast Market Stress?* **Journal of Financial and Quantitative Analysis**, 54(5), 1937–1974. | Sobre **`360.000`** noticias de **50 grandes bancos/aseguradoras de EE.UU.**, demuestran que las **noticias inusuales negativas** predicen aumentos sostenidos de **volatilidad**. | Justifica **`news_rel_vol_20d`** (anomalía de volumen normalizada por banco) y **`news_sent_min_t0`** para calibrar el ancho del túnel $[y_{0.10}, y_{0.90}]$. |
| **Lopez-Lira, A., & Tang, Y. (2023).** *Can ChatGPT Forecast Stock Price Movements?* **University of Florida / SSRN**. | El sentimiento extraído por **LLMs** sobre titulares corporativos predice retornos $t+1$ superando a FinBERT/diccionarios, especialmente en sesiones fuera de horario y noticias negativas. | Respalda nuestra arquitectura Silver con **Claude Haiku** (`88,8 %` Acc vs. `60,1 %` FinBERT) y el foco en **`news_sent_overnight_t0`** (`+196,2 bps`). |
| **Corsi, F. (2009).** *A Simple Approximate Long-Memory Model of Realized Volatility.* **Journal of Financial Econometrics**, 7(2), 174–196. | Demuestra que combinar volatilidad realizada en **3 horizontes heterogéneos** (diario/semanal/mensual-trimestral, modelo **HAR-RV**) captura la memoria larga de la volatilidad mejor que modelos complejos GARCH. | Justifica nuestras 3 escalas **`rv_5d`, `gk_vol_20d`, `rv_60d`** + **`vol_ratio_5_60`** (y descartar `rv_200d`). |
| **Garman, M. B., & Klass, M. J. (1980).** *On the Estimation of Security Price Volatilities from Historical Data.* **The Journal of Business**, 53(1), 67–78. | El estimador OHLC de volatilidad es hasta **7,4× más eficiente** estadísticamente que la desviación estándar clásica cierre-a-cierre al incorporar máximos, mínimos y aperturas. | Justifica **`gk_vol_20d`** (top predictor de amplitud de `target_overnight_gap` con $\rho = +0,340$) y **`range_1d_t1`**. |
| **Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993).** *On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks.* **The Journal of Finance**, 48(5), 1779–1801. | Documentan el **efecto apalancamiento asimétrico** (*GJR-GARCH*): los retornos negativos aumentan la volatilidad futura significativamente más que los positivos de igual magnitud. | Justifica **`downside_vol_20d`** ($\rho = +0,319$) y **`drawdown_60d`** para modelar la asimetría de la cola bajista $q_{0.10}$. |
| **Lou, D., Polk, C., & Skouras, S. (2019).** *A Tug of War: Overnight versus Intraday Expected Returns.* **Journal of Financial Economics**, 134(1), 192–213. | Demuestran que los retornos *overnight* e intradía tienen dinámicas y participantes distintos, con persistencia diferenciada y fuerte peso del salto nocturno en la varianza diaria. | Justifica separar **`overnight_gap_t1`** de **`log_ret_1d_t1`** (33–42 % de la varianza diaria en nuestros 6 bancos). |
| **French, K. R. (1980).** *Stock Returns and the Weekend Effect.* **Journal of Financial Economics**, 8(1), 55–69. | Documenta diferencias sistemáticas en la distribución de retornos y acumulación de información tras cierres de fin de semana y festivos frente a sesiones consecutivas. | Justifica incluir **`days_since_prev_session`** (`+14 %` en *gap* tras fin de semana y `+29 %` tras puentes festivos). |
| **Whaley, R. E. (2009).** *Understanding the VIX.* **The Journal of Portfolio Management**, 35(3), 98–105. | Demuestra que el índice VIX (volatilidad implícita a 30d en opciones del S&P 500) actúa como predictor adelantado (*forward-looking*) del estrés y la volatilidad futura del mercado. | Justifica **`vix_close_t1`** (predictor nº 1 del proyecto, $\rho = +0,352$) y **`vix_ratio_20d`** (`+51 %` de ancho en shocks `>1,15`). |
| **Sharpe, W. F. (1964).** *Capital Asset Prices: A Theory of Market Equilibrium under Conditions of Risk.* **The Journal of Finance**, 19(3), 425–442. | Formaliza el riesgo sistemático ($\beta$) frente al índice de mercado y el retorno idiosincrático residual ($\alpha$) como descomposición estándar del riesgo de un activo. | Justifica **`beta_spx_60d`** (diferencia perfil de riesgo de cada banco sin *ticker leakage*) y **`rel_ret_vs_spx_1d_t1`**. |
| **Amihud, Y. (2002).** *Illiquidity and Stock Returns: Cross-Section and Time-Series Effects.* **Journal of Financial Markets**, 5(1), 31–56. | Introduce la ratio `|retorno| / volumen en dólares` como medida directa del impacto en precio por dólar negociado y fragilidad del libro de órdenes. | Justifica **`amihud_rel_20_60`** (en el cuartil más frágil el túnel del salto nocturno se ensancha un **`+35 %`** y `\|gap\|` un **`+40 %`**). |
| **Lucca, D. O., & Moench, E. (2015).** *The Pre-FOMC Announcement Drift.* **The Journal of Finance**, 70(1), 329–371. | Documentan una deriva alcista anómala y compresión de volatilidad en renta variable durante las horas previas a los anuncios programados del FOMC, distinta de la reacción posterior a las `14:00 ET`. | Respalda sustituir `is_fomc_prev_day` por **`days_to_next_fomc`** (`cap = 5`, compresión `1,74 %` y `+23,1 bps` en `tau = 0`), **`days_since_last_fomc`** (`cap = 5`, cola `2,55 %–2,68 %` en `tau = +1..+3`) e **`is_fomc_sep_window`** (SEP / *Dot Plot*). |
| **Andersen, T. G., Bollerslev, T., Diebold, F. X., & Vega, C. (2003).** *Micro Effects of Macro Announcements: Real-Time Price Discovery in Foreign Exchange.* **American Economic Review**, 93(1), 38–62. | Demuestran que los precios no reaccionan al simple hecho de que haya anuncio ni al nivel bruto, sino al **componente de sorpresa estandarizada** en el instante de publicación. | Respalda sustituir el flag binario `is_cpi_day` por la aceleración estandarizada **`cpi_core_accel_z_t0`** (`Spearman = -0,206, p = 0,007**`, estable en `2010–2020` y `2021–2023`) y descartar el PIB avance (`p = 0,41`). |
| **Savor, P., & Wilson, M. (2013).** *How Much Do Investors Care About Macroeconomic Risk? Evidence from Scheduled Economic Announcements.* **Journal of Financial and Quantitative Analysis**, 48(2), 343–375. | Analizan el perfil de riesgo-retorno en días de anuncios macro programados (FOMC, inflación, empleo), destacando la asimetría entre anuncios de política monetaria y datos trimestrales muy anticipados. | Respalda el bloque de calendario/sorpresas macro en Gold (FOMC + *Core CPI*) y el descarte empírico del PIB avance (76,8 % solapado con FOMC). |

---

## 8. Ampliación Propuesta: Bloque Macro BLS y Calendario Continuo *(Pendiente de Integración en ETL)*

> **Estado:** Apartado informativo de diseño para consolidar conjuntamente con la investigación en paralelo del equipo (**PIB, Índice de Consumo, Elecciones EE.UU. y calendario CPI/FOMC**) antes de modificar `src/gold/etl_gold.py`. El presupuesto pasa de `47` a **`50` candidatas** (dentro del límite anti-sobreajuste `40–50` previo a Boruta).

### 8.1 Origen de los Datos: Qué es el BLS y de Dónde se Descargan

* **¿Qué es el BLS?** El **U.S. Bureau of Labor Statistics** (*Oficina de Estadísticas Laborales*, `bls.gov`) es el organismo oficial del gobierno de EE.UU. equivalente al INE en España. Publica los dos grandes termómetros que dicta el mandato dual de la Reserva Federal (y que mueven a diario a los 6 bancos): **inflación** (*Consumer Price Index*) y **empleo** (*Employment Situation*).
* **¿De dónde se descargan los valores mensuales? (sin scraping, API REST oficial gratuita):**
  * **Opción A — BLS Public Data API v2:** endpoint `POST https://api.bls.gov/publicAPI/v2/timeseries/data/` (gratuita con `registrationkey`; admite hasta `50` series y `20` años por petición → **1 sola llamada HTTP** descarga `2009–2023` completo, usando `2009` como *warm-up*).
  * **Limitación importante de la API del BLS:** devuelve el dato mensual (`year`, `period = M01..M12`) ya **revisado**, pero **no** incluye el día exacto en que se hizo público ni el valor original sin revisar.
* **¿De dónde salen las fechas exactas de publicación (`release_date`, `08:30 AM ET`) para *Zero Data Leakage*?**
  * **Calendario oficial del BLS (`bls.gov/schedule/news_release/`):** publica con un año de antelación el calendario exacto de publicación del **CPI** (`cpi.htm`) y del **Employment Situation / NFP** (`empsit.htm`), siempre a las **`08:30 AM ET`** (1 hora antes de abrir el NYSE a las `09:30 AM ET`).
  * **ALFRED / FRED (Reserva Federal de St. Louis, `api.stlouisfed.org`, gratuita):** republica exactamente las mismas series oficiales del BLS guardando el **`realtime_start`** (fecha real en la que salió cada dato) y el **valor *vintage* original sin revisiones retroactivas** — ideal para garantizar *Point-in-Time* exacto en el backtesting `2010–2023`, mientras la API del BLS (o FRED) cubre producción diaria.

### 8.2 Las 3 Nuevas Variables Propuestas para la Capa Gold

Para no diluir la predicción diaria de `target_overnight_gap` (`16:00 ET` $\rightarrow$ `09:30 AM ET`) ni memorizar años concretos en *Walk-Forward*, se descartan los niveles crudos mensuales del BLS y se proponen únicamente **3 variables estacionarias** (cuyos valores se repiten en rangos comparables a lo largo de todo `2010–2023`):

1. **`days_to_nfp` — Proximidad al informe de Nóminas No Agrícolas (NFP)**
   * **Qué es el NFP:** *Nonfarm Payrolls* mide la creación o destrucción neta mensual de empleo en EE.UU. (excluyendo agricultura; cubre ~80 % de la economía) y se publica el **primer viernes de cada mes a las `08:30 AM ET`** junto a la tasa de paro y salarios.
   * **De dónde viene:** Calendario oficial del informe *Employment Situation* del BLS (`bls.gov/schedule/news_release/empsit.htm`). Sin `shift(1)` porque las fechas son públicas con meses de antelación.
   * **Cómo se calcula:** distancia en sesiones hábiles NYSE hasta la publicación más cercana (`0` = día del NFP, `-5..-1` = semana previa, `+1..+5` = semana posterior; **`NaN` fuera de `[-5, +5]`**).
   * **Qué aporta:** captura la compresión previa en `t-1` (**`59,1 bps` / `0.76×`**, túnel `1,76 %`) y el choque inmediato en apertura `t=0` (**`92,8 bps` / `1.20×`**, túnel `2,72 %`) y `t+1` (**`94,5 bps` / `1.22×`**).

2. **`core_cpi_yoy_diff_3m` — Aceleración trimestral de la inflación subyacente**
   * **Qué mide:** si la inflación subyacente de EE.UU. (**Core CPI-U**, que excluye alimentos y energía por su volatilidad estacional) está **acelerando (`> 0`)** o **frenando (`< 0`)** respecto a hace 3 meses.
   * **De dónde viene:** Serie oficial BLS **`CUSR0000SA0L1E`** (*Seasonally Adjusted*, equivalente en FRED/ALFRED: **`CPILFESL`**), cruzada al panel diario exclusivamente por su **`release_date`** (`08:30 AM ET`) mediante `merge_asof(direction="backward")`.
   * **Cómo se calcula (paso a paso):**
     1. A partir del índice mensual (`2009–2023`), se calcula la inflación interanual: $\text{CoreCPI\_YoY}_m = (\text{IPC}_m / \text{IPC}_{m-12} - 1) \times 100$.
     2. Se toma su variación a 3 meses: $\text{core\_cpi\_yoy\_diff\_3m}_m = \text{CoreCPI\_YoY}_m - \text{CoreCPI\_YoY}_{m-3}$.
   * **Por qué no hace *overfitting*:** el nivel `CoreCPI_YoY` delata el año (`1,5 %` en 2014 vs. `6,5 %` en 2022), mientras que su cambio a 3 meses oscila en torno a `[-0,8 %, +0,8 %]` durante toda la década y le indica al árbol hacia dónde gira la política de tipos de la Fed.

3. **`unemp_sahm_proxy` — Deterioro laboral (Proxy de la Regla de Sahm)**
   * **Qué mide:** si el mercado laboral de EE.UU. está sano (`~0,0 %`) o entrando en deterioro / inicio de recesión (`≥ +0,3 % / +0,5 %`), señal temprana de morosidad bancaria (*credit loss provisions*).
   * **De dónde viene:** Serie oficial BLS **`LNS14000000`** (*Unemployment Rate U-3, Seasonally Adjusted*, equivalente en FRED/ALFRED: **`UNRATE`**), publicada junto al NFP (`08:30 AM ET`) y cruzada por su **`release_date`** vía `merge_asof(direction="backward")`.
   * **Cómo se calcula (paso a paso):**
     1. Se suaviza la tasa mensual con media móvil de 3 meses: $\text{U3\_ma3}_m = \text{mean}(\text{U3}_{m-2..m})$.
     2. Se resta su propio mínimo de los últimos 12 meses: $\text{unemp\_sahm\_proxy}_m = \text{U3\_ma3}_m - \min_{12m}(\text{U3\_ma3}) \ge 0$.
   * **Por qué no hace *overfitting*:** independientemente de si el paro base está en `9 %` (2011) o en `3,5 %` (2019), vale `~0,0` en expansión y solo repunta cuando el empleo se deteriora de verdad; es completamente ortogonal a `core_cpi_yoy_diff_3m` y refuerza la cola bajista $q_{0.10}$.
   * **Referencia académica:** **Sahm, C. (2019).** *Direct Stimulus Payments to Individuals.* **Brookings Institution / The Hamilton Project**.

| # | Variable Gold (BLS) | Origen (BLS / FRED) | Tipo / Rango | Regla Temporal (*Zero Leakage*) | Papel en $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | **`days_to_nfp`** | Calendario BLS *Empsit* | `float` `[-5, +5]` / `NaN` | Sin `shift(1)` (calendario público `08:30 ET`) | Compresión `t-1` (`0.76×`) + choque `t=0/+1` (`1.20×–1.22×`). |
| 2 | **`core_cpi_yoy_diff_3m`** | `CUSR0000SA0L1E` / `CPILFESL` | `float` *(estacionaria)* | `merge_asof` por `release_date` (`08:30 ET`) | Giro de inflación subyacente (presión de tipos Fed). |
| 3 | **`unemp_sahm_proxy`** | `LNS14000000` / `UNRATE` | `float` ($\ge 0$, *estacionaria*) | `merge_asof` por `release_date` (`08:30 ET`) | Detector suavizado de deterioro laboral / cola $q_{0.10}$. |

### 8.3 Encaje en la Arquitectura Medallion y Separación Modelo vs. Producto

* **Bronze (`raw/bls/` o extensión de `src/mercado/etl_bronze.py`):** descarga y persistencia en Parquet (ZSTD vía `ParquetCompactor` + `S3StorageRepository`) de las series mensuales crudas `2009–2023` junto a sus fechas reales de publicación (`release_date`).
* **Silver (`processed/yfinance/macro_2009_2023.parquet`):** alineación diaria al calendario NYSE mediante `merge_asof(direction="backward")` sobre `release_date` (respetando `--cutoff-time`: si el cron corre antes de las `08:30 AM ET` rige el dato del mes anterior; si corre a las `08:45–09:15 AM ET` ya entra el dato recién publicado hoy).
* **Gold (`src/gold/etl_gold.py`):** consume únicamente las **3 columnas estacionarias** anteriores (pendiente de integrar tras consolidar las pruebas del compañero).
* **Dashboard de Producto (Streamlit):** los niveles oficiales completos del BLS (*Tasa de Paro U-3, CPI General, Core CPI, Nonfarm Payrolls, Average Hourly Earnings*) se leen desde Silver para el **panel de contexto macro del usuario final**, sin sobrecargar el modelo LightGBM con 8–10 series mensuales colineales.

### 8.4 Nota de Coordinación: Migración de Calendario Macro a Continuas `[-5, +5]` (`NaN` fuera de ventana)

En coordinación con las pruebas en curso del equipo sobre **calendario macro (CPI, FOMC), PIB, Índice de Consumo y Elecciones EE.UU.**, la auditoría empírica sobre nuestro propio panel Gold (`N = 21.132`, `2010–2023`, baseline `77,4 bps` / túnel `2,29 %`) respalda **migrar las booleanas de calendario (`is_cpi_day`, `is_fomc_prev_day` y `days_to_nfp`) a variables continuas centradas en `0`**, pero **acotadas a `[-5, +5]` sesiones NYSE y `NaN` fuera de ventana** (descartando `[-15, +15]`):

| Evento (`2010–2023`) | `-15..-6` | `-5..-2` | `t-1` *(día previo)* | `t=0` *(publicación)* | `t+1` | `+6..+15` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NFP** (`n=167`, 1er viernes `08:30 ET`) | `0.93×` | `0.95×` | **`0.76×`** (`59,1 bps`) | **`1.20×`** (`92,8 bps`) | **`1.22×`** (`94,5 bps`) | `1.03×` |
| **FOMC** (`n=111`, apertura post-Fed) | `1.03×` | `0.90×` | **`0.82×`** (`63,4 bps`) | **`1.11×`** (`85,7 bps`) | **`1.09×`** (`84,2 bps`) | `0.93×` |
| **CPI** (`n=168`, IPC `08:30 ET`) | `1.00×` | `1.02×` | `0.99×` (`76,9 bps`) | `1.01×` (`78,5 bps`) | **`1.06×`** (`81,7 bps`) | `0.92×` |

* **Por qué continua en lugar de `0/1`:** permite al árbol capturar tanto la **compresión de volatilidad en `t-1`** (*calma antes de la tormenta*: `0.76×` en NFP y `0.82×` en FOMC, túnel `1,74 %–1,76 %`) como la **expansión en `t=0` y el arrastre en `t+1`**.
* **Por qué `[-5, +5]` + `NaN` en lugar de `[-15, +15]`:** al ser CPI y NFP mensuales (~21 sesiones hábiles), `[-15, +15]` cubre 31 sesiones (solapando meses entre sí) y en `[-15..-6]` / `[+6..+15]` la volatilidad ya ha regresado al baseline (`~1.00×`). Dejar **`NaN` nativo fuera de `[-5, +5]`** evita que la columna actúe como un reloj del día del mes y aprovecha el manejo nativo de ausentes en LightGBM/XGBoost.
* **Nota sobre Elecciones EE.UU. (en investigación):** el impacto en `t+1` de presidenciales es extremo (**`208,8 bps` / `2.70×`**, túnel **`5,03 %`**; y **`1.60×` / `3,97 %`** incluyendo *midterms*), pero en el *train* inicial (`2010–2018`) solo existen **`2` elecciones presidenciales** (`12` filas en `t+1`, por debajo de `min_child_samples = 30–50`). Si se incorpora al modelo, conviene agrupar **Presidenciales + *Midterms*** (`7` eventos) en ventana corta `[-3, +5]` (`NaN` fuera) y someterla a Boruta; en caso de ser podada por baja muestra, se mantendrá como **alerta de riesgo de calendario en el dashboard de producto (Streamlit)**.

---

> **Siguiente paso (Modelado):** El catálogo completo de familias de modelos, su funcionamiento y los algoritmos seleccionados para explotar esta Capa Gold se encuentra documentado en [`../modelos/README.md`](../modelos/README.md).
