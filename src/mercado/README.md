# Módulo de Mercado (`src/mercado/`) — Arquitectura y Diccionario de Variables Silver

Módulo encargado de la ingesta, higienización y estandarización atómica de las cotizaciones bursátiles de los **US Big 6** (`JPM, BAC, WFC, C, GS, MS`), de los **benchmarks y ETFs macroeconómicos** (`^VIX, ^GSPC, ^TNX, ^IRX, HYG, LQD, KRE, TLT`) vía `yfinance`, de las **series macro Point-in-Time de FRED/ALFRED** (`CPIAUCNS`, `CPILFENS`, `GDPC1_QOQ_ANN`, `UNRATE`) y del **calendario macroeconómico oficial EE.UU.** (`CPI`, `NFP` BLS + `FOMC` programadas de la Reserva Federal).

---

## 1. Arquitectura del módulo y flujo Medallion

```mermaid
flowchart TD
    YF["Yahoo Finance (yfinance, auto_adjust=False)"]
    ALF["FRED / ALFRED Point-in-Time (CPIAUCNS, CPILFENS, GDPC1_QOQ_ANN, UNRATE)"]
    CAL["Maestro oficial src/shared/macro_calendar_us.json<br/>(CPI + NFP BLS + FOMC programadas 2009-2027)"]
    EXT["yfinance_extractor.py / alfred_extractor.py"]
    BRZ_ETL["etl_bronze.py + alfred_extractor.py — Orquestadores Bronze"]
    BRZ["BRONZE raw/<br/>raw/yfinance/stocks_2009_2023.parquet (22.644 x 8)<br/>raw/yfinance/macro_2009_2023.parquet (30.188 x 8)<br/>raw/alfred/macro_releases_2008_2023.parquet (640 x 4)<br/>raw/calendar/macro_calendar_us.json (227 CPI, 227 NFP, 151 FOMC)"]
    SLV_ETL["etl_silver.py — Schema Enforcement + adj_close + Silver ALFRED & Calendario"]
    SLV["SILVER processed/ (Atómico, 0 NaN en 2010-2023)<br/>processed/yfinance/stocks_2009_2023.parquet (22.644 x 21)<br/>processed/yfinance/macro_2009_2023.parquet (3.774 x 19)<br/>processed/alfred/macro_releases_2008_2023.parquet (640 x 4)<br/>processed/calendar/macro_calendar_us.json"]
    GLD["GOLD gold/ (Fase 3)<br/>gold/market_sentiment_2010_2023.parquet (21.132 x 55 — 52 features + 1 target)"]

    YF --> EXT --> BRZ_ETL --> BRZ --> SLV_ETL --> SLV --> GLD
    ALF --> EXT
    CAL --> BRZ_ETL
```

> **Por qué Silver es atómico (sin ventanas móviles ni targets):** siguiendo el contrato de Arquitectura Medallion, Silver conserva registros diarios 1 a 1 limpios y reutilizables (incluyendo el año `2009` de *warm-up*). De este modo, el mismo Silver sirve para predecir mañana (`t+1`), para horizontes de medio/largo plazo (1 semana, 1 mes, 1 trimestre) o para modelos alternativos (cierre puntual, cuantiles, clasificación) sin recomputar Bronze ni Silver.

### Comandos de ejecución
```powershell
# 1. Ingesta Bronze (bancos + macro/ETFs + calendario CPI/FOMC -> Cloudflare R2)
$env:PYTHONPATH="src"; uv run python -m mercado.etl_bronze --dataset all
# (o individualmente: --dataset stocks | macro | calendar)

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

* **Granularidad:** 1 fila por `session_date` (`3.774` sesiones `2009-01-02` → `2023-12-29`, `19` columnas), **alineación exacta 1:1** con `stocks_2009_2023.parquet` y **`0` nulos** en `2010–2023`.
* **Origen:** `raw/yfinance/macro_2009_2023.parquet` (4 índices `^VIX, ^GSPC, ^TNX, ^IRX` + 4 ETFs `HYG, LQD, KRE, TLT`) y `raw/calendar/macro_calendar_us.json` (maestro versionado en `src/shared/macro_calendar_us.json`).
* **Tratamiento de dividendos y festivos:**
  * *Forward-fill* (`ffill`) estrictamente causal sobre los festivos puntuales del mercado de bonos (`^TNX`/`^IRX`).
  * Los 4 ETFs (`HYG`, `LQD`, `KRE`, `TLT`) usan **`adj_close`** (con fallback a `close`) para eliminar caídas artificiales en fechas ex-dividendo mensuales/trimestrales.
  * El calendario oficial se mapea sobre `nyse_dates`: `is_cpi_day` vía `bisect_left` (absorbe incluso los CPI de Viernes Santo en la apertura del lunes siguiente) e `is_fomc_prev_day` vía `bisect_right` (primera sesión hábil NYSE tras cada anuncio FOMC programado, excluyendo reuniones de emergencia/canceladas).

| Columna | Tipo | Origen Bronze | Fórmula | Qué significa en negocio bancario | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `session_date` | `date32` | Calendario NYSE | Clave única diaria (`YYYY-MM-DD`). | Fecha oficial para unir con `stocks` en Gold. | **Clave de enlace** en todos los horizontes. |
| `vix_close` | `double` | `macro` (`^VIX`, `close`) | Nivel al cierre del índice VIX. | **"Índice del miedo"** (volatilidad implícita a 30d del S&P 500). | **Corto:** **MUY ALTO** (predictor nº 1 del ancho del túnel, $\rho = +0{,}352$ vs. `\|overnight_gap\|`). **Medio:** alto. |
| `spx_close` | `double` | `macro` (`^GSPC`, `close`) | Nivel al cierre del S&P 500. | Referencia general de la bolsa estadounidense. | Base para retornos/beta en Gold (**no entra en bruto** a ML). |
| `tnx_close` | `double` | `macro` (`^TNX`, `close` + `ffill`) | Rendimiento del bono del Tesoro EE.UU. a 10 años (%). | Referencia de tipos largos (hipotecas y crédito bancario). | **Corto:** no entra en nivel (riesgo de memorizar regímenes). **Medio/Largo:** alto. |
| `irx_close` | `double` | `macro` (`^IRX`, `close` + `ffill`) | Rendimiento de la letra del Tesoro EE.UU. a 3 meses (%). | Proxy del tipo oficial de la Fed y coste de depósitos. | **Corto:** no entra en nivel. **Medio/Largo:** alto. |
| `term_spread_10y_3m` | `double` | `tnx_close`, `irx_close` | $\text{tnx\_close}_t - \text{irx\_close}_t$ (pp). | **Pendiente de la curva de tipos** (positiva = sano, negativa = curva invertida). | **Corto:** solo 2 inversiones en 2010–2023 (excluida en nivel de Gold). **Medio/Largo:** muy alto. |
| `spx_log_ret_1d` | `double` | `spx_close` | $\ln(\text{spx\_close}_t / \text{spx\_close}_{t-1})$ | Retorno logarítmico diario del S&P 500. | **Corto:** alto (`spx_ret_5d`, `beta_spx_60d`, `rel_ret_vs_spx_1d`). **Medio:** alto. |
| `vix_log_chg_1d` | `double` | `vix_close` | $\ln(\text{vix\_close}_t / \text{vix\_close}_{t-1})$ | Salto diario del miedo en Wall Street. | **Corto:** alto (shocks puntuales de volatilidad). |
| `tnx_chg_1d` | `double` | `tnx_close` | $\text{tnx\_close}_t - \text{tnx\_close}_{t-1}$ (pp). | Variación diaria del tipo a 10 años. | **Corto:** alto (correlación directa con banca ante datos macro). |
| `hyg_adj_close` | `double` | `macro` (`HYG`, `adj_close`) | Cierre ajustado por dividendos del ETF *High Yield* (`iShares HYG`). | Precio total de bonos corporativos de alto rendimiento. | Base atómica para `hyg_log_ret_1d` y spreads de crédito en Gold (**no entra en bruto**). |
| `lqd_adj_close` | `double` | `macro` (`LQD`, `adj_close`) | Cierre ajustado por dividendos del ETF *Investment Grade* (`iShares LQD`). | Precio total de bonos corporativos grado de inversión. | Base atómica para `lqd_log_ret_1d` y spreads de crédito en Gold (**no entra en bruto**). |
| `kre_adj_close` | `double` | `macro` (`KRE`, `adj_close`) | Cierre ajustado por dividendos del ETF de Banca Regional (`SPDR KRE`). | Termómetro externo del sector bancario EE.UU. (sin acoplar Big 6). | Base atómica para `kre_log_ret_1d` y volatilidad sectorial en Gold (**no entra en bruto**). |
| `tlt_adj_close` | `double` | `macro` (`TLT`, `adj_close`) | Cierre ajustado por dividendos del ETF de Bonos Tesoro 20+ años (`iShares TLT`). | Proxy líquido de la volatilidad de renta fija soberana (*MOVE Index*). | Base atómica para `tlt_log_ret_1d` y `tlt_rv_20d` en Gold (**no entra en bruto**). |
| `hyg_log_ret_1d` | `double` | `hyg_adj_close` | $\ln(\text{hyg\_adj}_t / \text{hyg\_adj}_{t-1})$ | Retorno diario total de crédito *High Yield* (sin saltos ex-dividendo). | **Corto:** materia prima de `hyg_lqd_spread_5d_t1` en Gold (estrés crediticio privado). |
| `lqd_log_ret_1d` | `double` | `lqd_adj_close` | $\ln(\text{lqd\_adj}_t / \text{lqd\_adj}_{t-1})$ | Retorno diario total de crédito *Investment Grade*. | **Corto:** pata segura del spread `HYG − LQD` en Gold. |
| `kre_log_ret_1d` | `double` | `kre_adj_close` | $\ln(\text{kre\_adj}_t / \text{kre\_adj}_{t-1})$ | Retorno diario total de la banca regional EE.UU. | **Corto:** **alto** (`kre_vs_spx_1d_t1` y `kre_rv_20d_t1`, detecta crisis bancarias como SVB 2023). |
| `tlt_log_ret_1d` | `double` | `tlt_adj_close` | $\ln(\text{tlt\_adj}_t / \text{tlt\_adj}_{t-1})$ | Retorno diario total de bonos soberanos largos. | **Corto:** **alto** (`tlt_rv_20d_t1` en Gold, $\rho = +0{,}190$ vs. `\|overnight_gap\|`). |
| `is_cpi_day` | `bool` | `macro_calendar_us.json` | `session_date` alineado (`bisect_left`) con publicación IPC BLS (`08:30 AM ET`). | Día de publicación oficial de inflación EE.UU. (`168` sesiones en `2010–2023`). | **Corto:** interruptor programado de volatilidad en la apertura de **hoy** (`09:30 AM ET`). |
| `is_fomc_prev_day` | `bool` | `macro_calendar_us.json` | 1ª sesión NYSE posterior (`bisect_right`) a reunión FOMC programada (`14:00 ET`). | Primera apertura tras decisión programada de la Fed (`111` sesiones en `2010–2023`). | **Corto:** captura la digestión *overnight* post-Fed sin *leakage* (excl. emergencias). |

---

## 4. Qué NO vive aquí (reservado para Capa Gold — Fase 3)
* **Ventanas móviles (*rolling windows*):** `rv_5/60d`, `gk_vol_20d`, `overnight_vol_20d`, `downside_vol_20d`, `vol_ratio_5_60`, `ret_5/20d`, `pos_in_range_20d`, `drawdown_60d`, `dist_sma_200`, `log_rel_vol_20d`, `amihud_rel_20_60`, `vix_ratio_20d`, `tlt_rv_20d_t1`, `hyg_lqd_spread_5d_t1`, `kre_vs_spx_1d_t1`, `kre_rv_20d_t1`, `spx_ret_5d_t1`, `beta_spx_60d`, `rel_ret_vs_spx_1d_t1`.
* **Cruces entre tablas y negocio:** fusión temporal estricta (*Zero Data Leakage*) con Silver Noticias (`Claude`) y Silver SEC (`8-K`, `10-Q`, `10-K`).
* **Target del modelo ($y_t$):** `target_overnight_gap` ($\ln(\text{adj\_open}_t / \text{adj\_close}_{t-1})$) y recorte final a `2010–2023` (descartando el *warm-up* de `2009`).
