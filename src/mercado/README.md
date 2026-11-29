# Módulo de Mercado (`src/mercado/`) — Arquitectura y Diccionario de Variables Silver

Módulo encargado de la ingesta, higienización y estandarización atómica de las cotizaciones bursátiles de los **US Big 6** (`JPM, BAC, WFC, C, GS, MS`) y de los **benchmarks macroeconómicos** (`^VIX, ^GSPC, ^TNX, ^IRX`) vía `yfinance`.

---

## 1. Arquitectura del módulo y flujo Medallion

```mermaid
flowchart TD
    YF["Yahoo Finance (yfinance, auto_adjust=False)"]
    EXT["yfinance_extractor.py — Extractor puro (panel largo, date32)"]
    BRZ_ETL["etl_bronze.py — Orquestador Bronze (Parquet ZSTD)"]
    BRZ["BRONZE raw/yfinance/ (2009-01-02 a 2023-12-29)<br/>stocks_2009_2023.parquet (22.644 x 8)<br/>macro_2009_2023.parquet (15.092 x 8)"]
    SLV_ETL["etl_silver.py — Schema Enforcement + ajuste dividendos + métricas atómicas"]
    SLV["SILVER processed/yfinance/ (Atómico, 0 NaN en 2010-2023)<br/>stocks_2009_2023.parquet (22.644 x 21)<br/>macro_2009_2023.parquet (3.774 x 9)"]
    GLD["GOLD gold/ (Fase 3)<br/>Ventanas móviles + cruces Noticias/SEC + targets y(t+1)"]

    YF --> EXT --> BRZ_ETL --> BRZ --> SLV_ETL --> SLV --> GLD
```

> **Por qué Silver es atómico (sin ventanas móviles ni targets):** siguiendo el contrato de Arquitectura Medallion, Silver conserva registros diarios 1 a 1 limpios y reutilizables (incluyendo el año `2009` de *warm-up*). De este modo, el mismo Silver sirve para predecir mañana (`t+1`), para horizontes de medio/largo plazo (1 semana, 1 mes, 1 trimestre) o para modelos alternativos (cierre puntual, cuantiles, clasificación) sin recomputar Bronze ni Silver.

### Comandos de ejecución
```powershell
# 1. Ingesta Bronze (bancos + macro 2009-2023 -> Cloudflare R2)
$env:PYTHONPATH="src"; uv run python -m mercado.etl_bronze --dataset all

# 2. Transformación Silver atómica (Bronze R2 -> Silver R2)
$env:PYTHONPATH="src"; uv run python -m mercado.etl_silver

# Opciones útiles en producción / AWS Lambda (sin escritura local):
$env:PYTHONPATH="src"; uv run python -m mercado.etl_silver --no-local-backup --dry-run
```

---

## 2. Diccionario de Variables Silver — Bancos (`processed/yfinance/stocks_2009_2023.parquet`)

* **Granularidad:** 1 fila por `(session_date, ticker)` ordenada estrictamente de forma ascendente (`2009-01-02` → `2023-12-29`, `22.644` filas).
* **Origen:** `raw/yfinance/stocks_2009_2023.parquet` (`auto_adjust=False`).
* **Reglas de calidad aplicadas (*Schema Enforcement*):** `0` nulos en OHLCV, `high >= max(open, close) >= min(open, close) >= low`, precios `> 0`, `volume > 0`, deduplicado por `(session_date, ticker)`.

### A. Claves y precios nominales validados (8 columnas)

| Columna | Tipo | Origen Bronze | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `session_date` | `date32` | `stocks.session_date` | Día calendario NYSE (`YYYY-MM-DD`, sin hora ni TZ). | Fecha oficial de la sesión en Wall Street. | **Clave de enlace** temporal en todos los horizontes. |
| `ticker` | `string` | `stocks.ticker` | Símbolo canónico (`BAC, C, GS, JPM, MS, WFC`). | Identificador del banco. | **Clave de enlace** (no entra al modelo para evitar *ticker leakage*). |
| `open` | `double` | `stocks.open` | Precio nominal de apertura (ajustado por *splits*). | Primer precio oficial a las 09:30 AM ET. | Referencia/auditoría (**no entra en bruto** a ML; $\eta^2 \approx 0,74$). |
| `high` | `double` | `stocks.high` | Precio nominal máximo de la sesión. | Techo intradía alcanzado por el mercado. | Referencia/auditoría (**no entra en bruto** a ML). |
| `low` | `double` | `stocks.low` | Precio nominal mínimo de la sesión. | Suelo intradía alcanzado por el mercado. | Referencia/auditoría (**no entra en bruto** a ML). |
| `close` | `double` | `stocks.close` | Precio nominal real al cierre (16:00 ET). | Precio real visto en pantalla; usado para *Dollar Volume* y gráficos en Streamlit. | Referencia/Dashboard (**no entra en bruto** a ML; $\eta^2 = 0,737$). |
| `adj_close` | `double` | `stocks.adj_close` | Cierre ajustado por *splits* y reinversión de dividendos. | Base exacta del retorno total del accionista. | Materia prima en Gold para retornos y medias en **corto, medio y largo plazo**. |
| `volume` | `int64` | `stocks.volume` | Acciones negociadas en la sesión. | Actividad bruta de negociación. | Materia prima para `log_rel_volume_20d` en Gold (**no entra en bruto**; $\eta^2 = 0,467$). |

### B. Ajuste coherente por dividendos (5 columnas)

| Columna | Tipo | Origen Bronze | Fórmula | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `adj_factor` | `double` | `close`, `adj_close` | $f_t = \frac{\text{adj\_close}_t}{\text{close}_t}$ | Factor acumulado de ajuste por dividendos. | Técnico/estructural: mantiene continuidad histórica en **todos los plazos**. |
| `adj_open` | `double` | `open`, `adj_factor` | $\text{open}_t \cdot f_t$ | Apertura ajustada por dividendos. | **Corto:** crítico para que el *overnight gap* no muestre caídas falsas de `-30/-80 bps` en días ex-dividendo. **Medio/Largo:** base limpia para estimadores OHLC. |
| `adj_high` | `double` | `high`, `adj_factor` | $\text{high}_t \cdot f_t$ | Máximo diario ajustado por dividendos. | **Corto/Medio:** base para volatilidad eficiente (`Parkinson`, `Garman-Klass`, `NATR`) en Gold. |
| `adj_low` | `double` | `low`, `adj_factor` | $\text{low}_t \cdot f_t$ | Mínimo diario ajustado por dividendos. | **Corto/Medio:** base para volatilidad eficiente (`Parkinson`, `Garman-Klass`, `NATR`) en Gold. |
| `is_ex_dividend` | `bool` | `adj_factor` | $\lvert f_t / f_{t-1} - 1 \rvert > 0{,}001$ | `True` el día en que la acción descuenta el dividendo trimestral. | **Corto:** alto valor de control (explica volumen/flujos atípicos ese día). **Medio/Largo:** bajo (evento puntual). |

### C. Métricas atómicas de la sesión (4 columnas)

| Columna | Tipo | Origen | Fórmula | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `log_ret_1d` | `double` | `adj_close` | $\ln\left(\frac{\text{adj\_close}_t}{\text{adj\_close}_{t-1}}\right)$ | Variación logarítmica diaria total (cierre a cierre). Aditivo en el tiempo. | **Corto:** base del *clustering* de volatilidad y leve reversión a 1d. **Medio/Largo:** sumado sobre ventanas da retornos a 5d/20d/60d y volatilidad realizada (`rv_*`). |
| `overnight_gap` | `double` | `adj_open`, `adj_close` | $\ln\left(\frac{\text{adj\_open}_t}{\text{adj\_close}_{t-1}}\right)$ | Salto con la bolsa cerrada (16:00 ayer → 09:30 hoy). Explica **33–42 %** de la varianza diaria. | **Corto:** **muy alto** — absorbe directamente las noticias `afterhours`/`premarket` y Form 8-K. **Medio/Largo:** bajo de forma aislada. |
| `intraday_ret` | `double` | `adj_close`, `adj_open` | $\ln\left(\frac{\text{adj\_close}_t}{\text{adj\_open}_t}\right)$ | Movimiento puro dentro de la sesión regular (09:30 → 16:00 ET). | **Corto:** alto (flujo comprador/vendedor en sesión y target auxiliar `o2c` para backtesting). **Medio/Largo:** se integra dentro de `log_ret_1d`. |
| `clv` | `double` | `adj_open/high/low/close` | $\frac{(C_t - L_t) - (H_t - C_t)}{H_t - L_t} \in [-1, +1]$ | *Close Location Value*: `+1` cerró en máximos del día, `-1` cerró en mínimos. | **Corto:** medio (mide convicción/presión al cierre de hoy hacia la apertura de mañana). **Medio/Largo:** ruido diario (bajo impacto). |

### D. Atributos atómicos de calendario NYSE (4 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `day_of_week` | `int64` | `session_date` | `0` (lunes) … `4` (viernes). | Día de la semana bursátil. | **Corto:** bajo-medio (ligera mayor amplitud lunes/viernes). **Medio/Largo:** nulo. |
| `days_since_prev_session` | `int64` | `session_date` | $\text{session\_date}_t - \text{session\_date}_{t-1}$ (días naturales). | `1` normal, `3` lunes tras fin de semana, `4` tras puente festivo. | **Corto:** **medio-alto** — tras 3–4 días cerrado el salto nocturno absoluto (`overnight_gap`) sube de `75` a `85–97 bps`. **Medio/Largo:** nulo. |
| `is_month_end` | `bool` | `session_date` | `True` si la siguiente sesión hábil cambia de mes. | Última sesión bursátil del mes (168 en 2010–2023). | **Corto:** medio (rebalanceos mensuales de fondos/ETFs). **Medio/Largo:** nulo. |
| `is_quarter_end` | `bool` | `session_date` | `is_month_end` en mar, jun, sep o dic. | Cierre de trimestre fiscal/bancario (56 en 2010–2023). | **Corto:** medio (*window dressing* y ajustes de balance bancario). **Medio/Largo:** coincide con ciclos de resultados trimestrales. |

---

## 3. Diccionario de Variables Silver — Macro (`processed/yfinance/macro_2009_2023.parquet`)

* **Granularidad:** 1 fila por `session_date` (`3.774` sesiones `2009-01-02` → `2023-12-29`), **alineación exacta 1:1** con `stocks_2009_2023.parquet`.
* **Origen:** `raw/yfinance/macro_2009_2023.parquet` (`^VIX`, `^GSPC`, `^TNX`, `^IRX`).
* **Tratamiento de festivos:** *forward-fill* (`ffill`) estrictamente causal sobre los 2 festivos de bonos en `^TNX` y `^IRX` (`0` huecos y `0` fuga de futuro).

| Columna | Tipo | Origen Bronze | Fórmula | Qué significa en negocio bancario | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `session_date` | `date32` | Calendario NYSE | Clave única diaria (`YYYY-MM-DD`). | Fecha oficial para unir con `stocks` en Gold. | **Clave de enlace** en todos los horizontes. |
| `vix_close` | `double` | `macro` (`^VIX`, `close`) | Nivel al cierre del índice VIX. | **"Índice del miedo"** (volatilidad implícita a 30d del S&P 500). Cuando pasa del decil 1 al 10, el túnel real de los bancos se ensancha de `2,65 %` a `8,55 %`. | **Corto:** **MUY ALTO** (Top 4 predictor del ancho del túnel, $\rho = 0{,}318$). **Medio:** alto (define regímenes de estrés). **Largo:** medio (revierte a la media). |
| `spx_close` | `double` | `macro` (`^GSPC`, `close`) | Nivel al cierre del S&P 500. | Referencia general de la bolsa estadounidense. | Referencia/base para calcular en Gold `spx_rv_20d` y `beta_spx_60d` (**no entra en bruto** a ML). |
| `tnx_close` | `double` | `macro` (`^TNX`, `close` + `ffill`) | Rendimiento del bono del Tesoro EE.UU. a 10 años (%). | Referencia de tipos largos (hipotecas y créditos a largo plazo de la banca). | **Corto:** bajo-medio (riesgo de memorizar regímenes si entra el nivel en bruto; se valida en Gold con *Walk-Forward*). **Medio/Largo:** **alto** (condiciona el margen de intereses y valoración bancaria). |
| `irx_close` | `double` | `macro` (`^IRX`, `close` + `ffill`) | Rendimiento de la letra del Tesoro EE.UU. a 3 meses (%). | Proxy del tipo oficial de la Fed y del coste de financiación a corto plazo (depósitos). | **Corto:** bajo. **Medio/Largo:** **alto** (marca el coste del dinero para los bancos y el ciclo de la Fed). |
| `term_spread_10y_3m` | `double` | `tnx_close`, `irx_close` | $\text{tnx\_close}_t - \text{irx\_close}_t$ (en puntos porcentuales). | **Pendiente de la curva de tipos.** Positiva = negocio bancario sano (captan barato a corto, prestan caro a largo). Negativa = **curva invertida** (estrangula márgenes y anticipa miedo a recesión). | **Corto:** bajo-medio (solo 2 inversiones en 2010–2023: 2019 y 2022–2023; Boruta/Walk-Forward filtrarán su uso en `t+1`). **Medio/Largo:** **MUY ALTO** (driver macro estructural nº 1 de la banca). |
| `spx_log_ret_1d` | `double` | `spx_close` | $\ln\left(\frac{\text{spx\_close}_t}{\text{spx\_close}_{t-1}}\right)$ | Retorno logarítmico diario del S&P 500. | **Corto:** alto al cruzarlo en Gold con cada banco (`beta_spx_60d` y `rel_ret_vs_spx_1d` para aislar el movimiento propio del banco). **Medio:** alto (base de `spx_rv_20d`). **Largo:** tendencia de mercado. |
| `vix_log_chg_1d` | `double` | `vix_close` | $\ln\left(\frac{\text{vix\_close}_t}{\text{vix\_close}_{t-1}}\right)$ | Salto diario del miedo en Wall Street (`>0` repunte de pánico, `<0` calma). | **Corto:** **alto** (detecta shocks súbitos de volatilidad el mismo día). **Medio/Largo:** bajo (ruido diario). |
| `tnx_chg_1d` | `double` | `tnx_close` | $\text{tnx\_close}_t - \text{tnx\_close}_{t-1}$ (pp). | Variación diaria del tipo a 10 años (reacción inmediata a datos de inflación/CPI o discursos de la Fed). | **Corto:** **alto** (correlación diaria directa de `+0,40` a `+0,50` con los 6 bancos). **Medio:** medio (`tnx_chg_5d/20d` en Gold). **Largo:** bajo. |

---

## 4. Qué NO vive aquí (reservado para Capa Gold — Fase 3)
* **Ventanas móviles (*rolling windows*):** `rv_5/10/20/60d`, `parkinson_5/20d`, `gk_5/20d`, `natr_14`, `downside/upside_vol_20d`, `dist_sma_20/50/200`, `macd_norm`, `rsi_14`, `bb_zscore_20`, `bb_width_20`, `drawdown_20/60d`, `log_rel_volume_20d`, `vix_ratio_20d`, `spx_rv_20d`, `beta_spx_60d`.
* **Cruces entre tablas y negocio:** pares sectoriales Big 6 (*Leave-One-Out*), `is_investment_bank` (`GS, MS`), fusión *Point-in-Time* (`merge_asof`) con Silver Noticias (`Claude`) y Silver SEC 8-K.
* **Targets del modelo ($y_{t+1}$):** `target_ret_c2c`, `target_ret_o2c` y recorte final a `2010–2023` (descartando el *warm-up* de `2009`).
