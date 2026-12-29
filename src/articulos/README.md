# Módulo de Artículos y Sentimiento (`src/articulos/`) — Arquitectura y Diccionario Silver

Módulo encargado de la ingesta histórica de prensa financiera (**US Big 6**), la poda semántica de ruido mediante **Gatekeeper Prototípico Few-Shot** (`all-MiniLM-L6-v2`) y la extracción de sentimiento dirigida al banco objetivo (`AnthropicSentimentEngine` / `claude-haiku-5-5`).

---

## 1. Arquitectura del módulo y flujo Medallion

```mermaid
flowchart TD
    HF["Hugging Face Multisource (21,4 GB Parquets crudos)"]
    MS["etl_multisource.py — DuckDB pushdown + NY ET + record_id"]
    BRZ["BRONZE raw/huggingface/<br/>multisource_bancos_2010_2023.parquet (89.846 x 16)"]
    CAT["etl_categorizador.py — Gatekeeper v2 (all-MiniLM-L6-v2)<br/>Caché inmutable cat_hash | Poda 69,56% ruido"]
    RUIDO["Descartadas: 62.496 artículos (is_ruido=True)"]
    SENT["etl_sentimientos.py — Claude Haiku 5.5 (Batch/Realtime)<br/>Caché inmutable input_hash (24.900 únicos, 1,29 USD)"]
    SLV_ETL["etl_silver.py — Orquestador Silver (poda texto crudo + corrección PIT 00:00:xx/00:01 ET en sesiones NYSE)"]
    SLV["SILVER processed/huggingface/<br/>multisource_bancos_2010_2023.parquet (27.350 x 24, 0 nulos)"]
    GLD["GOLD gold/ (Fase 3)<br/>merge_asof Point-in-Time (regla t+1 date_only) + Sentiment Decay T(1/2)"]

    HF --> MS --> BRZ --> CAT
    CAT -->|Ruido| RUIDO
    CAT -->|27.350 útiles| SENT --> SLV_ETL --> SLV --> GLD
```

> **Compliance-by-Design y fidelidad atómica:** Silver elimina las columnas de texto crudo extenso (`article`, `text`, `publisher`, `url`, `source_dataset`) reduciendo el dataset a **4,16 MB** y preservando exactamente **1 fila = 1 noticia útil** (`27.350` `record_id` únicos). Las agregaciones diarias, el decaimiento exponencial ($T_{1/2}$) y el cruce con mercado se ejecutan estrictamente en **Gold**.

### Comandos de ejecución
```powershell
# 1. Pipeline Silver completo (Categorización + Sentimiento Claude -> R2)
$env:PYTHONPATH="src"; uv run python -m articulos.etl_silver --step all

# 2. Simulación de costes y hashes sin llamar a la API de Anthropic
$env:PYTHONPATH="src"; uv run python -m articulos.etl_silver --dry-run

# 3. Modo producción en tiempo real (detectado automáticamente en AWS Lambda)
$env:PYTHONPATH="src"; uv run python -m articulos.etl_silver --mode realtime
```

---

## 2. Diccionario de Variables Silver (`processed/huggingface/multisource_bancos_2010_2023.parquet`)

* **Granularidad:** 1 fila por artículo relevante y banco objetivo (`record_id` único: `27.350 / 27.350`), `0` nulos en las `24` columnas.
* **Cobertura temporal:** `2010-01-04` → `2023-12-30` (zona horaria oficial `America/New_York`).
* **Rendimiento validado sobre *Ground Truth* manual (`N=143`):** `88,8 %` de exactitud (`F1-Macro 0,884`, solo `1` inversión grave `+1 ↔ -1`), frente al `60,1 %` de FinBERT en prensa multi-entidad.

### A. Identificadores y metadatos de entidad (4 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `record_id` | `string` | Bronze (`etl_multisource`) | `SHA-256(ticker, date_utc, title)[:24]` | Clave primaria determinista e idempotente del artículo. | **Clave de trazabilidad** y auditoría en todos los plazos. |
| `ticker` | `string` | Bronze (`shared.tickets`) | Símbolo canónico (`BAC, C, GS, JPM, MS, WFC`). | Banco objetivo sobre el que se evalúa la noticia. | **Clave de enlace** con `stocks` en Gold (no entra al modelo). |
| `company_name` | `string` | Bronze (`shared.tickets`) | Nombre legal del banco (ej. `JPMorgan Chase & Co.`). | Referencia legible para el dashboard Streamlit. | Informativo / UI (no entra a ML). |
| `cik` | `string` | Bronze (`shared.tickets`) | Código oficial SEC (ej. `CIK0000019617`). | Clave de enlace con los filings de `src/sec/`. | **Clave de enlace** regulatorio. |

### B. Trazabilidad temporal Wall Street — Zero Data Leakage (4 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `date` | `string` | Bronze (`normalizar_fechas_ny`) / Silver (`normalizar_timestamps_silver_noticias`) | `YYYY-MM-DD HH:MM:SS` en hora NY (`00:00:00` en las noticias reclasificadas). | Representación textual de `datetime` para inspección rápida. | Redundante con `datetime` (solo inspección). |
| `datetime` | `timestamp[us, America/New_York]` | Bronze (`normalizar_fechas_ny`) / Silver (`normalizar_timestamps_silver_noticias`) | Conversión UTC → `America/New_York` (sin desplazar fechas `00:00:00`); en Silver, `00:00:xx`/`00:01:00 ET` en sesión NYSE se normaliza a `00:00:00 ET`. | Marca horaria exacta en horario oficial NYSE. | **Crítico en corto plazo (`t+1`):** gobierna el corte `08:30–09:30 AM ET` en `merge_asof`. |
| `has_exact_time` | `bool` | Bronze (`normalizar_fechas_ny`) + corrección Silver `ADR-NEWS-06` | `False` si el origen era `00:00:00` (`15.900`) **o** si la marca era `00:00:xx`/`00:01:00 ET` en una fecha con sesión NYSE (`207` reclasificadas): **`True = 11.243`, `False = 16.107`** (Bronze original: `11.450 / 15.900`). Las `54` marcas equivalentes en fines de semana/festivos se conservan como `True`. | Indica si se conoce la hora exacta de publicación. | **Crítico en corto plazo:** obliga a desplazar a `t+1` los registros `False` para garantizar *Zero Data Leakage*. |
| `market_session` | `string` | Bronze (`normalizar_fechas_ny`) + corrección Silver `ADR-NEWS-06` | `premarket` (`<09:30`; `3.202`), `intraday` (`09:30–16:00`; `5.930`), `afterhours` (`≥16:00`; `2.111`), `date_only` (`16.107`; incluye las `207` reclasificadas desde `premarket`). | Franja operativa NYSE en la que salió la noticia. | **Corto:** **muy alto** (`premarket` entra el día `t`; `intraday`/`afterhours`/`date_only` pasan a `t+1`). **Medio/Largo:** bajo. |

### C. Contexto textual mínimo y cobertura multi-banco (4 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `title` | `string` | Bronze (`extraer_title_y_article`) | Primera línea / titular de la noticia. | Titular limpio usado por el Gatekeeper, Claude y el dashboard. | Informativo / explicabilidad en Streamlit (no entra en texto crudo a LightGBM). |
| `process_text` | `string` | Silver (`etl_categorizador`) | Ventana centrada en el banco objetivo (mediana `170` chars, máx `400`). | Fragmento mínimo legalmente seguro donde se menciona al banco. | Auditoría y trazabilidad de la puntuación NLP. |
| `ticker_count` | `int64` | Bronze (`etl_multisource`) | Número de bancos Big 6 mencionados en la misma noticia (`1..6`). | Distingue noticias exclusivas de un banco (`1`) frente a notas sectoriales (`≥2`). | **Corto:** medio (una noticia exclusiva suele tener mayor impacto idiosincrático que una mención compartida). **Medio/Largo:** bajo. |
| `is_multisubject` | `bool` | Bronze (`etl_multisource`) | `ticker_count > 1` | Bandera de noticia compartida entre varios bancos. | **Corto:** medio (permite ponderar señal específica vs sectorial en Gold). **Medio/Largo:** bajo. |

### D. Gatekeeper Semántico Few-Shot v2 (3 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `category` | `string` | Silver (`CategorizadorArticulos`) | Centroide ganador (`m&a`, `earnings`, `legal`, `macro`, `governance`, `credit`). | Factor fundamental bancario al que pertenece la noticia. | **Corto:** **muy alto** (`earnings`, `legal` y `credit` mueven mucho más el precio que `m&a` rutinario). **Medio:** alto (tendencia de litigios o macro). **Largo:** medio. |
| `confianza` | `double` | Silver (`CategorizadorArticulos`) | Similitud coseno $\mathbf{v}^\top \mathbf{c}_k \in [-1, 1]$ frente al centroide ganador. | Pureza temática de la clasificación (usada para ponderar noticias en Gold). | **Corto:** medio (filtra/pondera señales débiles). **Medio/Largo:** bajo. |
| `is_ruido` | `bool` | Silver (`CategorizadorArticulos`) | Siempre `False` en Silver (`62.496` noticias `True` ya podadas). | Garantía de que solo pasan artículos aprobados por el Gatekeeper v2. | Control de calidad (constante en Silver). |

### E. Sentimiento dirigido al banco objetivo — `AnthropicSentimentEngine` (9 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `input_hash` | `string` | Silver (`etl_sentimientos`) | `SHA-256(ticker, model, prompt_ver, title, process_text)` (64 hex). | Clave de caché inmutable (`24.900` únicos, `-9,0 %` deduplicación gratis). | Idempotencia y ahorro de costes API. |
| `sentiment_label` | `int64` | Silver (`claude-haiku-5-5`) | `-1` (negativo), `0` (neutro), `+1` (positivo) para el `TARGET BANK`. | Polaridad discreta sobre el banco objetivo. | **Corto:** **MUY ALTO** (spread empírico verificado de **`+158,1 bps`** entre `+1` y `-1` frente a `yfinance`). **Medio:** medio (acumulado con *Sentiment Decay*). **Largo:** bajo. |
| `sentiment_score` | `double` | Silver (`claude-haiku-5-5`) | Intensidad semántica continua acotada en `[-1, +1]`. | **Señal numérica principal** para Gold (inclina la asimetría del túnel `[q10, q90]`). | **Corto:** **MUY ALTO** (señal direccional y de riesgo de cola). **Medio:** medio-alto (vía media móvil / *decay*). **Largo:** bajo (el mercado absorbe noticias en días). |
| `p_pos`, `p_neg`, `p_neu` | `double` | Silver (`claude-haiku-5-5`) | Distribución calibrada derivada de la intensidad (`p_pos + p_neg + p_neu = 1`). | Probabilidades auxiliares compatibles con el contrato `BaseSentimentEngine` (FinBERT/LLM). | **Nota Gold:** colineales con `sentiment_score` → en Gold se prioriza `sentiment_score` para no diluir la atribución en Boruta/TreeSHAP. |
| `sentiment_motivo` | `string` | Silver (`claude-haiku-5-5`) | Explicación breve en 1 frase emitida por el LLM. | Justificación auditable del signo asignado (ej. *"Beat EPS expectations"*). | **Explicabilidad directa** en el dashboard Streamlit (no entra a ML). |
| `sentiment_model` | `string` | Silver (`etl_sentimientos`) | `claude-haiku-5-5` | Linaje exacto del modelo que generó el score. | Gobernanza y auditoría MLOps. |
| `sentiment_prompt_ver` | `string` | Silver (`etl_sentimientos`) | `v1_en` | Versión del *System Prompt* institucional usado. | Reproducibilidad y versionado de caché. |

---

### F. Trazabilidad Silver y corrección temporal `ADR-NEWS-06` (`2026-12-26`)

* **Regla (en `etl_silver.py`, no en Bronze):** `normalizar_timestamps_silver_noticias()` convierte a hora `America/New_York` y reclasifica a `date_only` toda noticia con `has_exact_time=True` y hora `00:00:xx` o `00:01:00 ET` **cuya fecha ET es una sesión NYSE** (calendario canónico: `session_date` de `processed/yfinance/stocks_2009_2023.parquet`, cargado por `cargar_sesiones_nyse()` sin rutas locales implícitas ni *fallbacks* silenciosos). Fines de semana y festivos bursátiles conservan su marca (p. ej. `12:01 AM ET` de sábado en MarketWatch/Barron's).
* **Motivo:** esas marcas son sellos editoriales de edición, no horas de publicación; en días hábiles (`207` filas) precedían hasta `>7 h` al `8-K Item 2.02` correspondiente y filtraban información post-resultados al canal `overnight` de `t`.
* **Invariantes:** `record_id` (basado en la fecha UTC original), textos, `input_hash` y `sentiment_*` permanecen idénticos; no se recalcula sentimiento.
* **Reproducibilidad Silver → Gold:** `SHA-256` Silver vigente `015dcb6688a3e64663983c90924e115050c25cd3603427a3a97ebfadadfc4067` (anterior: `5b6ece5bd8b504b3299da57b646a31e70645225409f8a70015f43eb542930cfe`). Las 7 features de noticias de Gold se reproducen con `max_abs_diff = 0.0` desde este Silver mediante `gold.etl_gold.construir_features_articulos`.

---

## 3. Qué NO vive aquí (reservado para Capa Gold — Fase 3)
* **Alineación *Point-in-Time* (`merge_asof`):** asignación de cada noticia a su sesión bursátil válida (`premarket` → día `t`; `intraday`, `afterhours` y `date_only` → día hábil `t+1`).
* **Agregación por sesión y decaimiento temporal:** *Sentiment Decay* exponencial ($T_{1/2}$), media/extremos de `sentiment_score` por `category`, volumen informativo $\ln(1+N)$ y bandera `has_news_today` (con soporte nativo de `NaN` en LightGBM/XGBoost para días sin noticias).
