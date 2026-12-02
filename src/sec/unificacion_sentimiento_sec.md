# Unificación del Servicio de Sentimiento LLM (`Artículos` + `SEC Form 8-K`)

Documento técnico de referencia sobre la unificación del motor de sentimiento financiero (`claude-haiku-5-5`) para procesar tanto noticias de prensa (`src/articulos/`) como anexos regulatorios SEC Form 8-K (`src/sec/`).

---

## 1. Scripts y Módulos del Sistema

| Componente | Archivo | Responsabilidad |
| :--- | :--- | :--- |
| **Motor LLM común** | [`src/articulos/models/sentiment/base_sentiment.py`](../articulos/models/sentiment/base_sentiment.py) | Contrato Pydantic (`SentimientoItem`, `LoteSentimientoLLM`), `EntradaSentimiento`, transporte HTTP seguro y parser común. |
| **Adaptador de Prompts** | [`src/articulos/models/sentiment/system_prompt.py`](../articulos/models/sentiment/system_prompt.py) | Registro `PROMPTS` (`"v1_en"` para prensa, `"sec_v2_rules"` para SEC) y `USER_PROMPT_ADAPTERS` (`domain="news"` vs `domain="sec"`). |
| **Cliente Anthropic** | [`src/articulos/models/sentiment/sentiment_llm.py`](../articulos/models/sentiment/sentiment_llm.py) | `AnthropicSentimentEngine` (Batch API `-50%` y Realtime) parametrizable por `prompt_version` y `domain`. |
| **Preprocesador SEC** | [`src/sec/procesador_exhibits.py`](procesador_exhibits.py) | Cruce `Banco <-> Ítem 8-K <-> Exhibit`, embudo `$0` y compresión `comprimir_anexo_sec()` (~1.200 chars). |
| **Script ETL SEC (CLI)** | [`src/sec/etl_sentimientos_sec.py`](etl_sentimientos_sec.py) | Pipeline productivo independiente que ejecuta el Batch API de SEC y sincroniza Parquet ZSTD en local y Cloudflare R2. |
| **Tests unitarios** | [`src/test/test_sec_exhibits_sentiment.py`](../test/test_sec_exhibits_sentiment.py) | Validación offline del adaptador de prompts, embudo `$0`, salto `WHEREAS` y ETL simulado. |

---

## 2. Arquitectura Unificada (Ejecuciones Independientes)

Artículos y SEC **comparten el mismo motor y esquema de salida**, pero se ejecutan como **pipelines independientes** sobre sus propios datos:

```mermaid
flowchart LR
    subgraph ART ["Pipeline Artículos (Prensa)"]
        A1["BaseProcesadorArticulo<br/>(multi-ticker)"] --> A2["prompt_version='v1_en'<br/>domain='news'"]
    end

    subgraph SEC ["Pipeline SEC 8-K (Anexos)"]
        S1["vincular_items_8k()<br/>+ Embudo $0 (4,557 podados)"] --> S2["comprimir_anexo_sec()<br/>(974 sustantivos)"]
        S2 --> S3["prompt_version='sec_v2_rules'<br/>domain='sec'"]
    end

    A2 --> ENG["AnthropicSentimentEngine<br/>(claude-haiku-5-5 | Batch API -50%)"]
    S3 --> ENG
    ENG --> OUT["Esquema Gold Homogéneo<br/>label, sentiment_score, p_pos, p_neg, p_neu, motivo"]
```

---

## 3. Comandos de Ejecución del Script (`etl_sentimientos_sec.py`)

```powershell
# 1. Simulación previa en seco (sin llamadas a API ni escritura en R2)
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m sec.etl_sentimientos_sec --dry-run

# 2. Ejecución completa en Anthropic Batch API (-50% descuento)
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m sec.etl_sentimientos_sec --step all

# 3. Opcional: envío asíncrono y recogida posterior
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m sec.etl_sentimientos_sec --step submit --no-wait
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m sec.etl_sentimientos_sec --step collect
```

---

## 4. Almacenamiento y Resultados Finales (`2010–2023`)

### Archivos generados (Parquet ZSTD vía `shared.parquet_cache`)
* **Dataset final consolidado (`5,021` filas, `25` columnas):**
  * Local: `data/sec_exhibits_sentiment.parquet` (`207,889` bytes)
  * Cloudflare R2: `processed/sec/8k-exhibits-sentiment-2010-2023.parquet`
* **Caché inmutable por `input_hash` (`974` filas LLM):**
  * Local: `data/sec_sentiment_cache.parquet` (`63,064` bytes)
  * Cloudflare R2: `processed/sec/sentiment_cache.parquet`
* **Estado Batch local:** `data/sec_anthropic_batch_state.json` (`batch_id = msgbatch_01UburpRmAxwjcdD2fb9EEom`)

### Normalización horaria unificada con Silver Artículos
* El ETL reutiliza [`normalizar_fechas_ny()`](../articulos/etl_multisource.py) sobre `acceptance_date_time` (con *fallback* a `filing_date` en medianoche UTC), conservando `filing_date`, `report_date` y `acceptance_date_time` y generando las mismas 4 columnas estándar de Silver Artículos:
  * `date` (`YYYY-MM-DD HH:MM:SS` en `America/New_York`), `datetime` (`America/New_York`, tz-aware), `has_exact_time` y `market_session`.
* **Distribución por sesión NYSE (`974` anexos LLM):** `premarket`: `418` | `afterhours`: `389` | `intraday`: `167`.

### Resumen de producción ejecutada
* **Corpus bruto (`raw/sec/8k-exhibits-2010-2023.parquet`):** `5,531` anexos.
* **Resueltos a coste `$0`:** `4,047` anexos de deuda/legales (`label = 0` determinista) + `510` secundarios `EX-99.2+` deduplicados / vacíos omitidos.
* **Inferencia LLM (`claude-haiku-5-5` + `sec_v2_rules`):** `974` anexos sustantivos (`98/98` lotes OK, `0` errores, coste Batch est. `~$0.0756`).
* **Distribución sobre los `974` anexos LLM:** **`-1` (Negativo):** `177` | **`0` (Neutral):** `500` | **`+1` (Positivo):** `297`.
* **Validación frente a Ground Truth auditado (`N = 100`, salida real de producción):** `Accuracy = 95.0%`, `Macro-F1 = 0.953`, `Rec+1 = 0.974`, `Rec0 = 0.879`, `Rec-1 = 1.000`, `0` inversiones (`+1` <-> `-1`).
* **Notebook de resultados finales:** [`src/notebooks/sec/sec_exhibits_sentiment_resultados_finales.ipynb`](../notebooks/sec/sec_exhibits_sentiment_resultados_finales.ipynb).
