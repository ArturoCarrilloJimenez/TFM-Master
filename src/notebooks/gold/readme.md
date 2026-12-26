# Diseño y Especificación Definitiva de la Capa Gold (`gold/market_sentiment_2010_2023.parquet`)

Este documento recoge la **especificación definitiva** de la Capa Gold del proyecto, la evidencia empírica obtenida sobre las capas Silver (`2010–2023`), las reglas de arquitectura Medallion (*Zero Data & Ticker Leakage*) y las referencias académicas (*peer-reviewed*) que justifican cada bloque de variables.

> **Glosario rápido:**
> * **`bps` (puntos básicos):** unidad de variación porcentual bursátil (**`100 bps = 1 %`**; p. ej., `+196 bps = +1,96 %`).
> * **Túnel $[y_{0.10}, y_{0.90}]$:** intervalo de confianza empírico del **80 %** para el salto de apertura; su ancho (`q90 − q10`) actúa como termómetro directo de volatilidad/incertidumbre.
> * **SEC EDGAR (`8-K`, `10-Q`, `10-K`):** portal regulatorio oficial de EE.UU. El `8-K` notifica hechos relevantes urgentes (resultados, multas, M&A); `10-Q` y `10-K` son los informes trimestral y anual.
> * **Spread direccional (`Positivo − Negativo`):** diferencia media de retorno entre sesiones precedidas por sentimiento positivo frente a negativo.
> * **SEP / *Dot Plot* (FOMC trimestral):** 4 de las 8 reuniones anuales de la Fed (mar, jun, sep, dic — públicas con >1 año de antelación) publican proyecciones futuras de tipos (*Dot Plot*), amplificando la reacción bancaria.
> * **NFP (*Nonfarm Payrolls* / *Employment Situation*):** informe mensual de empleo del BLS publicado el primer viernes de cada mes a las `08:30 AM ET` junto a la tasa de paro U-3 (`UNRATE`).

---

## 1. Arquitectura, Contrato Gold y Presupuesto Anti-Sobreajuste

* **Objetivo predictivo:** Predecir antes de la apertura NYSE (`08:30–09:30 AM ET`) el **salto logarítmico de cierre a apertura** (`target_overnight_gap` = cierre `16:00 ET` de ayer $\rightarrow$ apertura `09:30 AM ET` de hoy) en cuantiles $[y_{0.10}, y_{0.90}]$ mediante Regresión Cuantílica (`LightGBM` / `XGBoost`, *Pinball Loss*).
* **Grano del panel:** `(session_date, ticker)` para los **Big 6** bancos de EE.UU. (`JPM`, `BAC`, `WFC`, `C`, `GS`, `MS`) en `2010–2023` (**`21.132` filas × `55` columnas** = `2` claves + `1` target + **`52` variables candidatas**; `2009` actúa como *warm-up* de ventanas móviles).
* **Contrato Medallion estricto (`raw/` → `processed/` → `gold/`):** `src/gold/etl_gold.py` lee **exclusivamente desde Capa Silver (`processed/`)** en Cloudflare R2:
  * `processed/yfinance/stocks_2009_2023.parquet` y `processed/yfinance/macro_2009_2023.parquet`
  * `processed/alfred/macro_releases_2008_2023.parquet` (`CPIAUCNS`, `CPILFENS`, `GDPC1_QOQ_ANN`, `UNRATE` — *Initial Release Only*)
  * `processed/calendar/macro_calendar_us.json` (fechas oficiales `CPI`, `NFP` y `FOMC` programadas `2009–2027`)
  * `processed/sec/8k-exhibits-sentiment-2010-2023.parquet` y `processed/sec/10k-10q-2010-2023.parquet`
  * `processed/huggingface/multisource_bancos_2010_2023.parquet`
* **Zero Data Leakage:**
  * **Mercado y Macro:** `shift(1)` estricto (valores conocidos al cierre `t-1`).
  * **SEC y Prensa:** mapeo por timestamp real frente al calendario NYSE y `--cutoff-time` (por defecto `09:30` ET): `premarket` hoy + `afterhours` ayer + fines de semana/festivos $\rightarrow$ canal `overnight` (`t+0`); `intraday` y `date_only` $\rightarrow$ primera sesión NYSE siguiente (`t+1`).
  * **Macro BLS (`08:30 AM ET`):** `cpi_core_accel_z_t0` y `unemp_sahm_proxy` respetan `--cutoff-time` y usan exclusivamente la primera publicación (`release_date`, sin revisiones retroactivas).
* **Zero Ticker Leakage:** prohibido incluir `ticker`, precios nominales brutos o volúmenes absolutos. Todo indicador de tamaño/volumen está normalizado por banco.
* **Presupuesto anti-sobreajuste:** dada la correlación entre los 6 bancos ($\rho \approx 0.75\text{–}0.85$), disponemos de `~350–600` eventos extremos independientes por cola. Por ello fijamos **`52` candidatas limpias en Gold** $\rightarrow$ poda con **Boruta congelado en *train* `2010–2018`** $\rightarrow$ **`15–25` variables finales** evaluadas en *Walk-Forward* (`2019–2023`).

### Mapa Global de la Capa Gold (`52` Candidatas + `1` Target)

| Bloque | Nº Vars | Alineación Temporal | Papel Principal en $[y_{0.10}, y_{0.90}]$ |
| :--- | :---: | :--- | :--- |
| **1. SEC EDGAR (`8-K`, `10-Q`, `10-K`)** | `7` | `premarket` $\rightarrow$ `t+0`; resto $\rightarrow$ `t+1` | Choque regulatorio *overnight*, resultados `Item 2.02` y ciclos periódicos `10-Q`/`10-K` |
| **2. Artículos de Prensa (`Claude`)** | `7` | `premarket` $\rightarrow$ `t+0`; `intraday`/`date_only` $\rightarrow$ `t+1` | Sentimiento *overnight*, reversión `intraday`, señal histórica `date_only` (*train-only*) y volumen relativo |
| **3. Cotizaciones (`stocks`)** | `17` | Estricto `shift(1)` (cierre `t-1`) | Volatilidad HAR-RV / Garman-Klass / `overnight_vol_20d`, semivolatilidad bajista, rangos y Amihud |
| **4. Calendario NYSE** | `3` | Sin `shift(1)` (conocido pre-apertura) | Fines de semana/puentes, cierres de trimestre y fechas ex-dividendo |
| **5. Macro, Crédito, Banca (`KRE`) y BLS/FOMC** | `18` | `shift(1)` + calendario/BLS `08:30 ET` | `^VIX`, bonos (`TLT`), crédito (`HYG−LQD`), `KRE`, SPX, Beta 60d, Core CPI, Regla de Sahm, NFP y FOMC/SEP |
| **TOTAL CANDIDATAS GOLD** | **`52`** | **Zero Data & Ticker Leakage** | **Entrada a Boruta (`2010–2018`) $\rightarrow$ `15–25` features finales** |
| **Target ($y_t$)** | **`1`** | Apertura `09:30 AM ET` (sin `shift`) | `target_overnight_gap` = $\ln(\text{adj\_open}_t / \text{adj\_close}_{t-1})$ |

---

## 2. Bloque SEC EDGAR (`7` columnas)

### Evidencia Empírica (`2.908` Form 8-K + `336` Form 10-K/10-Q)

![Impacto Temporal Empírico de Filings SEC EDGAR](../../../img/impacto_temporal_sec.png)

* **Dominio *overnight*:** el `69,4 %` de los `8-K` y el `87,8 %` de los `10-K`/`10-Q` se publican fuera de horario regular, golpeando directamente el salto de apertura (`baseline`: `|overnight_gap| = 77,4 bps`).
* **`Item 2.02` (*Earnings*, `n=360`):** dispara la volatilidad en `t+0` a **`1.81×`** (`|gap| = 192 bps = 2.48×`) con *spread* direccional de **`+77,5 bps`**; en `t+1` conserva `1.17×` y `+26,3 bps` y en `t+2` se normaliza (`0.92×`).
* **`Item 8.01` (*Other Events*):** *spread* de **`+66,2 bps`** en `t+0` (principal fuente de malas noticias para $q_{0.10}$), absorbido en `t+1`.
* **Form `10-Q` y `10-K`:** llegan `18` y `39` días tras el `Item 2.02`. Sin choque en `t+0` del `10-K` (*Lazy Prices*), pero con digestión de riesgo en **`t+1..t+3`** (`1.12×–1.20×` en `10-K`; `1.04×–1.10×` en `t+0..t+2` para `10-Q`). Se modelan con contadores continuos acotados para que los árboles aprendan el corte óptimo sin memorizar meses. *(El análisis textual año-contra-año de `10-K`/`10-Q` queda como Trabajo Futuro por operar en horizontes de 6–18 meses.)*

### Variables Definitivas SEC

| # | Variable Gold | Tipo | Definición (en sesiones hábiles NYSE) | Rol en $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **`sec_8k_sent_t0`** | `float` | Sentimiento medio hoy de todos los `8-K` en `processed/sec/` (agrupado primero por `accession_number`); `NaN` si no hay filing. | Sesgo direccional inmediato (`+77 / +66 bps`); distingue `0.0` (neutro) de `NaN` (sin filing). |
| 2 | **`sec_8k_sent_prev_1_3d`** | `float` | Media de `sec_8k_sent_t0` estrictamente en `[t-3..t-1]` (sin pisar `t0`, ignorando `NaN`). | Inercia/normalización reciente (`+26 bps` en `t+1` de resultados). |
| 3 | **`sec_8k_is_earnings_today`** | `0/1` | `1` en `t+0` si `resolved_8k_items` contiene `2.02` o `linked_item == "Item 2.02"`. | Ensancha el túnel (`1.81×` vol, `2.48×` gap). |
| 4 | **`sec_8k_has_overnight_t0`** | `0/1` | `1` si el `8-K` llegó con bolsa cerrada (`afterhours`, fin de semana/festivo o `premarket`). | Distingue impacto directo sobre `overnight_gap`. |
| 5 | **`days_since_last_8k_llm`** | `int` | Sesiones NYSE desde el último `8-K` evaluado (cap `65`, borde inicial `65`). | Frescura exacta del último evento regulatorio. |
| 6 | **`days_since_last_10q`** | `int` | Sesiones NYSE desde el último Form `10-Q` (cap `10`, borde inicial `10`). | Captura digestión `t+0..t+2` sin memorizar trimestres. |
| 7 | **`days_since_last_10k`** | `int` | Sesiones NYSE desde el último Form `10-K` (cap `15`, borde inicial `15`). | Captura el pico `t+1..t+3` (`1.20×`) sin actuar como calendario anual. |

---

## 3. Bloque Artículos de Prensa (`7` columnas)

### Evidencia Empírica (`27.350` artículos Silver, `51,4 %` de días activos)

![Impacto Temporal Empírico de Artículos de Prensa](../../../img/impacto_temporal_articulos.png)

* **Corrección Point-in-Time `ADR-NEWS-06` (`2026-12-26`):** `207` noticias con marca editorial sintética `00:00:xx` / `00:01:00 ET` en sesiones NYSE pasaron de `premarket` a `date_only` (`has_exact_time`: `True 11.450 → 11.243`, `False 15.900 → 16.107`; `premarket 3.409 → 3.202`). Las `54` de fines de semana/festivos se conservan. Las cifras de abajo son las **vigentes** (Silver `SHA-256 015dcb66…`, Gold `4bbdd7f8…`); entre paréntesis, el valor histórico previo (misma metodología: `merge` por `effective_session`, spread = media de `log_ret_1d` con `sentiment_score > 0,15` menos `< -0,15`).
* **Separación obligatoria por canal horario:**
  * **`premarket` (hoy):** **`+217,0 bps`** en `t+0` (histórico `+196,2`, `Δ = +20,8`; `1.34×` vol, `1.60×` gap) y reversión `-21,5 bps` en `t+1` (histórico `-29,4`).
  * **`afterhours` (ayer $\rightarrow$ hoy):** **`+31,2 bps`** en `t+0` (`1.23×` vol), sin cambios.
  * **`date_only` (ayer $\rightarrow$ hoy, *Zero Leakage*):** **`+17,7 bps`** en `t+0` (histórico `+22,1`, `Δ = -4,4`), absorbido en `t+1`.
  * **`intraday` (ayer $\rightarrow$ hoy):** **`-18,9 bps`** en `t+0` (ya descontado en sesión previa $\rightarrow$ reversión).
  * Separar los 3 canales evita que el impulso `overnight` (`+217 bps`; histórico `+196`) se cancele con la reversión `intraday` (`-19 bps`) y mantiene la paridad *train–serving*: `news_sent_date_only_t0` es **exclusiva de entrenamiento** (cubre el histórico sin hora exacta, clave en `2021–2022`), mientras que en producción YFinance/Benzinga llegan 100 % con marca horaria exacta.
* **Fines de semana y festivos:** todo lo publicado entre viernes `16:00 ET` y lunes `09:30 ET` es 100 % fresco y se acumula en `news_sent_overnight_t0` del lunes.
* **Volumen normalizado por banco:** días con `4+` noticias elevan la volatilidad a `1.18×` (`1.32×` gap). Se usa `news_rel_vol_20d` sobre sesiones NYSE (no `count` bruto, evitando *ticker leakage*).

### Variables Definitivas de Prensa

| # | Variable Gold | Tipo | Definición exacta (*Zero Data & Ticker Leakage*) | Rol en $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **`news_sent_overnight_t0`** | `float` | Sentimiento medio fresco (`premarket` hoy + `afterhours` ayer + fines de semana/festivos); `NaN` si vacío. *(Train + Prod)*. | Impulso puro sin descontar (`+217 / +31 bps`; histórico `+196 / +31`). |
| 2 | **`news_sent_intraday_prev_t0`** | `float` | Sentimiento medio de noticias con hora exacta en sesión regular previa (`<= 16:00 ET`); `NaN` si vacío. *(Train + Prod)*. | Captura la reversión limpia post-`intraday` (`-18,9 bps`). |
| 3 | **`news_sent_date_only_t0`** | `float` | Sentimiento medio de noticias históricas sin hora (`has_exact_time == False`) desplazadas a `t+1`; `NaN` si vacío. *(**Solo train**)*. | Señal histórica (`+17,7 bps`; histórico `+22,1`; clave en `2021–2022`) sin contaminar canales productivos. |
| 4 | **`news_sent_decay_3d`** | `float` | EMA (`halflife = 3` sesiones NYSE) sobre sesiones previas (`<= t-1`, rellenando días silenciosos con `0.0` antes de la EMA para decaimiento real). | Arrastre de los últimos 3 días sin pisar `t0`. |
| 5 | **`news_sent_max_t0`** | `float` | Máximo `sentiment_score` en `t0` (`[-1, +1]`); `NaN` si vacío. | Pico alcista extremo para $q_{0.90}$. |
| 6 | **`news_sent_min_t0`** | `float` | Mínimo `sentiment_score` en `t0` (`[-1, +1]`); `NaN` si vacío. | Pico bajista extremo para $q_{0.10}$ (`max - min` = tensión). |
| 7 | **`news_rel_vol_20d`** | `float` | `count_t0 / (ma20_prev(count) + 1.0)` sobre sesiones NYSE (`0.0` sin noticias). | Anomalía de volumen mediático sin *ticker leakage* (`1.18×` vol). |

> **Compatibilidad fuera de LightGBM/XGBoost:** el Parquet conserva `NaN` nativo en sentimientos ausentes (óptimo para GBDT). En modelos que no admitan `NaN` (p. ej., `QuantileRandomForest` o regresión lineal cuantílica) se aplica `SimpleImputer(constant=0.0)` dentro de su `Pipeline`.

---

## 4. Bloque Cotizaciones (`17`) y Calendario NYSE (`3`)

### Evidencia Empírica (`N = 21.132` sesiones, 2010–2023; `2009` *warm-up* → `0` nulos)

![Evidencia Empírica de Cotizaciones y Calendario NYSE](../../../img/impacto_cotizaciones_mercado.png)

![Validación Empírica de Variables Técnicas de Cotizaciones](../../../img/impacto_variables_tecnicas_cotizaciones.png)

* **Excluidas por *ticker leakage*:** precios brutos (`open..adj_low`, $\eta^2 = 0,737$), `volume` bruto ($\eta^2 = 0,467$) y `ticker`.
* **Estructura HAR-RV (*Corsi, 2009*):** 3 horizontes (`5d`, `20d`, `60d`). En `20d` se descarta `rv_20d` (colineal `0,88` con `gk_vol_20d`) y se mantienen las 3 variantes especializadas: **`gk_vol_20d`** (intradía OHLC, $\rho = +0,340$ vs. `|target_overnight_gap|`, Q5/Q1 = `2,6×` en ancho de túnel), **`downside_vol_20d`** (bajista, $\rho = +0,319$) y **`overnight_vol_20d`** (nocturna, $\rho = +0,302$).
* **Fragilidad del libro de órdenes (`amihud_rel_20_60`):** ortogonal al volumen (`ρ = +0,045`); en el cuartil más ilíquido abre el túnel del *gap* un **`+35 %`** (`2,07 % → 2,79 %`).
* **Efecto calendario (`days_since_prev_session`):** tras fin de semana (`3d`) `|overnight_gap|` sube **`+14 %`** (`85,3 bps`) y tras puente (`4d`) **`+29 %`** (`96,8 bps`).

### Variables Definitivas de Cotizaciones y Calendario NYSE

| # | Variable Gold | `shift(1)` | Fórmula / Definición | Qué aporta al túnel $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **`log_ret_1d_t1`** | Sí | $\ln(\text{adj\_close}_{t-1} / \text{adj\_close}_{t-2})$ | Retorno total de ayer (inercia / reversión 1d). |
| 2 | **`overnight_gap_t1`** | Sí | $\ln(\text{adj\_open}_{t-1} / \text{adj\_close}_{t-2})$ | Salto nocturno de ayer (`33–42 %` de la varianza diaria). |
| 3 | **`clv_t1`** | Sí | $\frac{(C-L)-(H-C)}{(H-L) + \varepsilon} \in [-1, +1]$ | Presión compradora (`+1`) o vendedora (`-1`) al cierre. |
| 4 | **`range_1d_t1`** | Sí | $\ln(\text{adj\_high}_{t-1} / \text{adj\_low}_{t-1})$ | Amplitud máx–mín de ayer ($\rho = +0,307$). |
| 5 | **`rv_5d`** | Sí | `std(log_ret_1d, 5)` | Volatilidad realizada semanal (HAR-RV). |
| 6 | **`rv_60d`** | Sí | `std(log_ret_1d, 60)` | Volatilidad realizada trimestral (HAR-RV). |
| 7 | **`gk_vol_20d`** | Sí | $\sqrt{\frac{1}{20}\sum [0.5\ln(H/L)^2 - (2\ln 2 - 1)\ln(C/O)^2]}$ | Volatilidad intradía *Garman-Klass* 20d ($\rho = +0,340$). |
| 8 | **`overnight_vol_20d`** | Sí | `std(overnight_gap, 20)` | Volatilidad específica del salto nocturno ($\rho = +0,302$). |
| 9 | **`vol_ratio_5_60`** | Sí | `rv_5d / (rv_60d + 1e-6)` | Aceleración (`>1`) o compresión (`<1`) de volatilidad. |
| 10 | **`downside_vol_20d`** | Sí | $\sqrt{\text{mean}_{20d}(\min(r, 0)^2)}$ | Semivolatilidad bajista (*leverage effect* $\rightarrow$ cola $q_{0.10}$). |
| 11 | **`ret_5d`** | Sí | `sum(log_ret_1d, 5)` | Retorno acumulado semanal. |
| 12 | **`ret_20d`** | Sí | `sum(log_ret_1d, 20)` | Retorno acumulado mensual. |
| 13 | **`pos_in_range_20d`** | Sí | $\frac{C_{t-1} - \min_{20d}(L)}{\max_{20d}(H) - \min_{20d}(L) + \varepsilon} \in [0, 1]$ | Posición en rango `20d` (mínimos $\rightarrow$ túnel `+58 %`). |
| 14 | **`drawdown_60d`** | Sí | $C_{t-1} / \max_{60d}(C) - 1 \le 0$ | Caída desde máximo trimestral (`< -15 %` $\rightarrow$ túnel `2,3×`). |
| 15 | **`dist_sma_200`** | Sí | $C_{t-1} / \text{SMA}_{200} - 1$ | Régimen de tendencia anual (sin nulos gracias a `2009`). |
| 16 | **`log_rel_vol_20d`** | Sí | $\ln\big(\frac{\text{vol}_{t-1} + 1}{\text{ma20}(\text{vol})_{t-2} + 1}\big)$ | Actividad relativa normalizada por banco (cero *ticker leakage*). |
| 17 | **`amihud_rel_20_60`** | Sí | $\frac{\text{ma}_{20d}(\lvert r\rvert / (\text{close}\cdot V + \varepsilon))}{\text{ma}_{60d}(\lvert r\rvert / (\text{close}\cdot V + \varepsilon)) + \varepsilon}$ | Iliquidez relativa (Q4 frágil: `+35 %` túnel de *gap*). |
| 18 | **`days_since_prev_session`** | **No** | Días naturales cerrados (`1..5`) | Fines de semana y puentes festivos (`+14 % / +29 %` en *gap*). |
| 19 | **`is_quarter_end`** | **No** | `0/1` última sesión de mar, jun, sep o dic | *Window dressing* institucional y ajustes de balance bancario. |
| 20 | **`is_ex_dividend`** | **No** | `0/1` día de descuento del dividendo | Flujos atípicos de arbitraje en fechas ex-dividendo. |

---

## 5. Bloque Macro, Crédito, Banca (`KRE`) y Calendario BLS/FOMC (`18` columnas)

### 5.1 Mercados Globales, Bonos, Crédito y Banca Regional (`11` columnas)

![Evidencia Empírica Macroeconómica](../../../img/impacto_macro_mercado.png)

* **Volatilidad implícita (`vix_close_t1`, $\rho = +0,352$):** predictor nº 1 absoluto del ancho del túnel (`2,64×` entre Q1 y Q5), complementado por **`vix_ratio_20d`** (`>1,15` $\rightarrow$ `+51 %` ancho). *(Se descarta `^VIX/^VIX3M` por enfoque de corto plazo diario.)*
* **Estrés de bonos (`tlt_rv_20d_t1`, $\rho = +0,190$):** proxy líquido del *MOVE Index* (túnel `1,70 % → 4,05 %`), ortogonal al crédito (`+0,06`).
* **Crédito corporativo (`hyg_lqd_spread_5d_t1`):** diferencial `5d` *High Yield* vs *Investment Grade*, 100 % estacionario y ortogonal al VIX (`-0,09`); en estrés abre el túnel a `3,45 %`.
* **Banca regional externa (`kre_rv_20d_t1` y `kre_vs_spx_1d_t1`):** detecta estrés puramente bancario (como SVB 2023) sin acoplar los 6 bancos entre sí (`kre_rv_20d_t1`: $\rho = +0,252$, túnel `3,1×`).
* **Sensibilidad y movimiento propio (`beta_spx_60d` y `rel_ret_vs_spx_1d_t1`):** diferencian perfil de riesgo (`MS 1,50×` vs `WFC 1,17×`) y separan shocks propios del mercado sin *ticker leakage*.
* **Excluidas:** niveles crudos `spx_close`, `tnx_close`, `irx_close` y `term_spread_10y_3m` (riesgo de memorizar regímenes en *Walk-Forward*), `spx_rv_20d` (colineal `0,85` con VIX) y `peers_ret_1d_t1` (acoplamiento interno).

### 5.2 Anuncios Macro, Sorpresas BLS (ALFRED) y Descarte de Ruido (`7` columnas)

![Impacto Temporal Empírico del IPC EE.UU.](../../../img/impacto_temporal_ipc.png)

![Impacto Temporal Empírico de Anuncios FOMC](../../../img/impacto_temporal_fomc.png)

* **Inflación subyacente (`cpi_core_accel_z_t0`, `08:30 AM ET`):** el flag binario `is_cpi_day` y el IPC general (`CPIAUCNS`) no discriminan (`p = 0,20` / $\rho = +0,009$). En cambio, la **aceleración mensual estandarizada (z-score causal 12m)** del Core CPI **NSA** (`CPILFENS`, sin revisiones retroactivas) logra **`Spearman = -0,206 (p = 0,007**)`** estable en `2010–2020` (`-0,208`) y `2021–2023` (`-0,203`): si la inflación se acelera (`+`), los bancos abren a la baja. Vale `NaN` los días sin anuncio.
* **Deterioro laboral (`unemp_sahm_proxy`, `08:30 AM ET`):** proxy causal de la **Regla de Sahm (*Sahm, 2019*)** sobre la tasa de desempleo U-3 Point-in-Time (`UNRATE`, *Initial Release Only* desde `processed/alfred/`): $\text{ma3}(\text{U3}) - \min_{12m}(\text{ma3}(\text{U3})) \ge 0$. Es 100 % estacionaria (`~0,0` en expansión y `>= 0,3–0,5` al inicio de recesiones, independientemente del nivel base del paro), ortogonal a la inflación y refuerza la cola bajista $q_{0.10}$ con **`0` nulos en `2010–2023`**.
* **Calendario NFP (`days_to_next_nfp` y `days_since_last_nfp`, `cap = 5`):** el informe de Nóminas No Agrícolas (`08:30 AM ET`, 1er viernes de mes) muestra compresión previa en `t-1` (**`59,1 bps = 0.76×`**, túnel `1,76 %`, `days_to_next_nfp = 1`), choque inmediato en apertura `t=0` (**`92,8 bps = 1.20×`**, túnel `2,72 %`, `days_to_next_nfp = 0`) y arrastre en `t+1` (**`94,5 bps = 1.22×`**, `days_since_last_nfp = 1`). El par de contadores acotados a `5` sesiones evita solapar meses y aporta `0` nulos.
* **Calendario FOMC y *Dot Plot* (`days_to_next_fomc`, `days_since_last_fomc`, `is_fomc_sep_window`, `cap = 5`):** captura la compresión y *Pre-FOMC Drift* en `tau = 0` (`63,4 bps = 0,78×`, `+23,1 bps`, antes del anuncio de las `14:00 ET`), la expansión post-FOMC en `tau = +1..+3` (`2,55 %–2,68 %`) y la amplificación en reuniones trimestrales con SEP/*Dot Plot* (`2,85 %` vs `2,35 %` en ordinarias).
* **Descartes empíricos documentados (no entran al árbol Gold):**
  * **PIB Avance (`GDPC1_QOQ_ANN`):** solo `56` anuncios en 14 años, sin impacto (`0,94×`, `p = 0,41`) y `76,8 %` solapados con la semana FOMC.
  * **Elecciones EE.UU. (*Risk Overlay* en inferencia, fuera del árbol):** las *Midterms* no mueven la apertura (`0,78×`); en Presidenciales, `tau = +1` dispara el *gap* a `208,8 bps` (`2,70×`, túnel `5,03 %`), pero con solo `2` eventos en *train* `2010–2018` (`12` filas `< min_child_samples`) el árbol no puede aprenderlo. Se aplica como **capa determinista de alerta/ensanchamiento simétrico** a la salida del servicio en producción para `tau ∈ [+1, +2]` de años presidenciales.

![Impacto Temporal Empírico del PIB Avance EE.UU.](../../../img/impacto_temporal_pib.png)

![Impacto Temporal Empírico de Elecciones EE.UU.](../../../img/impacto_temporal_elecciones.png)

### 5.3 Variables Definitivas Macro y Calendario BLS/FOMC (`18` columnas)

| # | Variable Gold | Origen Silver (`processed/`) | `shift(1)` | Fórmula / Definición | Qué aporta al túnel $[y_{0.10}, y_{0.90}]$ |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | **`vix_close_t1`** | `yfinance/macro` | Sí | Cierre `^VIX` ayer | **Predictor nº 1** del ancho del túnel ($\rho = +0,352$). |
| 2 | **`vix_ratio_20d`** | `yfinance/macro` | Sí | `vix_close / ma_20d(vix_close)` | Repuntes súbitos de pánico (`>1,15` $\rightarrow$ `+51 %` ancho). |
| 3 | **`tlt_rv_20d_t1`** | `yfinance/macro` (`TLT`) | Sí | `std(log_ret(TLT), 20)` | Proxy del *MOVE Index* (estrés bonos soberanos, `2,4×`). |
| 4 | **`hyg_lqd_spread_5d_t1`** | `yfinance/macro` (`HYG/LQD`) | Sí | `ret_5d(HYG) - ret_5d(LQD)` | Estrés de crédito corporativo privado (ortogonal; `3,45 %`). |
| 5 | **`kre_vs_spx_1d_t1`** | `yfinance/macro` (`KRE/SPX`) | Sí | `log_ret_1d(KRE) - spx_log_ret_1d` | Shock bancario regional aislado del S&P 500 (ej. SVB). |
| 6 | **`kre_rv_20d_t1`** | `yfinance/macro` (`KRE`) | Sí | `std(log_ret(KRE), 20)` | Volatilidad sectorial bancaria ($\rho = +0,252$, `3,1×`). |
| 7 | **`spx_log_ret_1d_t1`** | `yfinance/macro` | Sí | Retorno diario `^GSPC` ayer | Pulso direccional de Wall Street. |
| 8 | **`spx_ret_5d_t1`** | `yfinance/macro` | Sí | `sum(spx_log_ret_1d, 5)` | Tendencia semanal del mercado ($\rho = -0,114$). |
| 9 | **`rel_ret_vs_spx_1d_t1`** | `stocks` + `macro` | Sí | `log_ret_1d_t1 - spx_log_ret_1d_t1` | Alpha idiosincrático del banco ayer. |
| 10 | **`beta_spx_60d`** | `stocks` + `macro` | Sí | $\text{Cov}_{60d}(r_{\text{banco}}, r_{\text{SPX}}) / \text{Var}_{60d}(r_{\text{SPX}})$ | Sensibilidad de riesgo continua (cero *ticker leakage*). |
| 11 | **`tnx_chg_1d_t1`** | `yfinance/macro` | Sí | Variación diaria del bono 10 años (`^TNX`) | Reacción inmediata a tipos largos (`+0,30` a `+0,38` con banca). |
| 12 | **`cpi_core_accel_z_t0`** | `alfred` (`CPILFENS`) | **No** (`08:30 ET`) | Z-score causal 12m de la aceleración mensual del Core CPI NSA (`NaN` sin IPC) | Sorpresa de inflación subyacente (`Spearman = -0,206, p = 0,007**`). |
| 13 | **`unemp_sahm_proxy`** | `alfred` (`UNRATE`) | **No** (`08:30 ET`) | `ma3(UNRATE) - min_12m(ma3(UNRATE)) >= 0` (`merge_asof` por `release_date`) | Detector estacionario de deterioro laboral / morosidad bancaria ($q_{0.10}$). |
| 14 | **`days_to_next_nfp`** | `calendar` (BLS *Empsit*) | **No** | `int` (`0..5`, cap `5`): sesiones NYSE hasta el próximo NFP programado | Compresión en `t-1` (`1` $\rightarrow$ `0.76×`) y choque en apertura `t=0` (`0` $\rightarrow$ `1.20×`). |
| 15 | **`days_since_last_nfp`** | `calendar` (BLS *Empsit*) | **No** | `int` (`1..5`, cap `5`): sesiones NYSE desde el último NFP programado | Arrastre post-NFP en `t+1` (`1` $\rightarrow$ `1.22×`) y normalización. |
| 16 | **`days_to_next_fomc`** | `calendar` (Fed) | **No** | `int` (`0..5`, cap `5`): sesiones NYSE hasta el próximo FOMC programado | Compresión pre-FOMC (`0` $\rightarrow$ túnel `1,74 %`) y *Pre-FOMC Drift* (`+23,1 bps`). |
| 17 | **`days_since_last_fomc`** | `calendar` (Fed) | **No** | `int` (`1..5`, cap `5`): sesiones NYSE desde el último FOMC programado | Expansión y digestión post-FOMC en `tau = +1..+3` (`2,55 %–2,68 %`). |
| 18 | **`is_fomc_sep_window`** | `calendar` (Fed) | **No** | `0/1`: `1` solo en `tau ∈ [0, +3]` de reuniones con SEP / *Dot Plot* (mar/jun/sep/dic) | Diferencia reuniones con proyecciones (`2,85 %`) de las ordinarias (`2,35 %`). |

---

## 6. Reglas Técnicas de Calidad y Reproducibilidad (`src/gold/etl_gold.py`)

1. **Paridad *train–serving* (`--cutoff-time`):** parámetro único (por defecto `09:30` ET) que gobierna tanto el mapeo de prensa/SEC como la visibilidad causal de los anuncios BLS de las `08:30 AM ET` (`cpi_core_accel_z_t0` y `unemp_sahm_proxy`).
2. **Validación contractual (`validar_contrato_gold`):** verifica orden exacto de las `55` columnas, unicidad de `(session_date, ticker)`, ausencia total de `NaN` fuera de las columnas explícitamente nulables (sentimientos diarios + `cpi_core_accel_z_t0`), y rangos válidos de todos los contadores (`8k`, `10q`, `10k`, `nfp`, `fomc`, `sahm >= 0`).
3. **Ejecución del pipeline completo (Bronze → Silver → Gold):**
   ```powershell
   $env:PYTHONPATH="src"
   uv run python -m mercado.etl_bronze --dataset all
   uv run python -m mercado.alfred_extractor
   uv run python -m mercado.etl_silver
   uv run python -m gold.etl_gold
   ```

---

## 7. Referencias Académicas (*Peer-Reviewed*)

| Estudio | Hallazgo Principal | Decisión de Diseño en Capa Gold |
| :--- | :--- | :--- |
| **Ben-Rephael et al. (2022).** *Who Pays Attention to SEC Form 8-K?* **The Accounting Review**, 97(5). | `63 %` de los 8-K se absorben el mismo día en *large-caps*. | Ventanas cortas sin solapamiento (`t0` y `prev_1_3d`). |
| **Lerman & Livnat (2010).** *The New Form 8-K Disclosures.* **Rev. of Accounting Studies**, 15(4). | Volatilidad anormal concentrada en `[0, +1]`. | Bloque 8-K (`t0`, `prev_1_3d`) + flag `sec_8k_is_earnings_today`. |
| **Li & Ramesh (2009); Griffin (2003); Loughran & McDonald (2011).** *TAR / RAST / JF*. | Digestión de `10-Q`/`10-K` en `[0, +3]` sesiones, mayor en `10-K`. | Contadores separados `days_since_last_10q` y `days_since_last_10k`. |
| **Cohen, Malloy & Nguyen (2020).** *Lazy Prices.* **The Journal of Finance**, 75(3). | Cero reacción en `t+0` ante cambios textuales en `10-K`/`10-Q` (deriva 6–18 meses). | Análisis textual profundo `10-K`/`10-Q` documentado como Trabajo Futuro. |
| **Heston & Sinha (2017); Tetlock (2007, 2008).** *FAJ / JF*. | Noticias diarias duran 1–2 días con reversión a cortos plazos. | Separación `overnight` vs `intraday` + `news_sent_decay_3d`. |
| **Glasserman & Mamaysky (2019).** *Does Unusual News Forecast Market Stress?* **JFQA**, 54(5). | Volumen inusual de noticias negativas predice volatilidad bancaria. | `news_rel_vol_20d` y `news_sent_min_t0`. |
| **Lopez-Lira & Tang (2023).** *Can ChatGPT Forecast Stock Price Movements?* **SSRN**. | Sentimiento LLM supera a diccionarios/FinBERT en retornos *overnight*. | Motor LLM Claude Haiku en Silver + `news_sent_overnight_t0`. |
| **Corsi (2009); Garman & Klass (1980).** *J. Fin. Econometrics / J. Business*. | HAR-RV (5d/20d/60d) y estimador OHLC `7,4×` más eficiente. | `rv_5d`, `gk_vol_20d`, `rv_60d`, `vol_ratio_5_60`, `range_1d_t1`. |
| **Glosten, Jagannathan & Runkle (1993).** *GJR-GARCH.* **The Journal of Finance**, 48(5). | Efecto apalancamiento asimétrico ante caídas. | `downside_vol_20d` y `drawdown_60d` para $q_{0.10}$. |
| **Lou, Polk & Skouras (2019); French (1980).** *JFE*. | Dinámicas distintas *overnight* vs intradía y efecto fin de semana. | `overnight_gap_t1`, `overnight_vol_20d` y `days_since_prev_session`. |
| **Whaley (2009); Sharpe (1964); Amihud (2002).** *JPM / JF / JFM*. | VIX *forward-looking*, descomposición $\beta/\alpha$ e iliquidez por dólar. | `vix_close_t1`, `vix_ratio_20d`, `beta_spx_60d`, `rel_ret_vs_spx_1d_t1`, `amihud_rel_20_60`. |
| **Lucca & Moench (2015).** *The Pre-FOMC Announcement Drift.* **The Journal of Finance**, 70(1). | Compresión y deriva alcista pre-FOMC distinta a la digestión posterior. | `days_to_next_fomc`, `days_since_last_fomc` e `is_fomc_sep_window`. |
| **Andersen et al. (2003); Savor & Wilson (2013).** *AER / JFQA*. | Reacción de mercado a sorpresas macro estandarizadas y calendario programado. | `cpi_core_accel_z_t0`, `days_to_next_nfp`, `days_since_last_nfp` y descarte del PIB. |
| **Sahm, C. (2019).** *Direct Stimulus Payments to Individuals.* **Brookings Institution**. | Repunte de la media móvil 3m del paro sobre su mínimo 12m anticipa recesiones. | `unemp_sahm_proxy` estacionaria Point-in-Time sobre `UNRATE`. |

---

> **Siguiente paso (Modelado):** El catálogo completo de familias de modelos y los algoritmos seleccionados para explotar esta Capa Gold se encuentran en [`../modelos/README.md`](../modelos/README.md).
