# Módulo Regulatorio SEC EDGAR (`src/sec/`) — Arquitectura y Diccionario Silver

Módulo encargado del descubrimiento histórico y diario de hechos relevantes regulatorios (**Form 8-K**, anexos **`EX-*`** y catálogo **10-Q/10-K**) de los **US Big 6** ante la **SEC EDGAR**, su descarga distribuida vía `WebScrapingDistributed`, el filtrado estructural a coste `$0` y la extracción de sentimiento dirigida al banco emisor (`AnthropicSentimentEngine` / `claude-haiku-5-5`).

---

## 1. Arquitectura del módulo y flujo Medallion

```mermaid
flowchart TD
    EDGAR["SEC EDGAR REST API (Fair Access <= 10 req/s)"]
    DISC["adaptador.py + etl_historico.py<br/>Resolución CIK + follow_links EX-* (excl. XBRL EX-101.*)"]
    WSD["WebScrapingDistributed (SQS + Workers static_css)"]
    PROC8K["etl_proces_raw_data_8k.py<br/>Segmentación ítems 8-K + anexos EX-*"]
    BRZ["BRONZE raw/sec/ (2010-2023)<br/>8k-2010-2023.parquet (5.424 ítems / 2.903 filings)<br/>8k-exhibits-2010-2023.parquet (5.531 anexos / 2.324 filings)<br/>10k-10q-2010-2023.parquet (336 filings)"]
    FUN["procesador_exhibits.py + clasificador_estructural.py<br/>Enlace accession_number + Embudo $0 + Rescate sin anexo"]
    DET["Neutros deterministas ($0): 4.304 filas (76,7%)<br/>4.047 deuda/legal EX-* + 257 carátulas sin anexo"]
    LLM["etl_sentimientos_sec.py — Claude Haiku 5.5 (sec_v2_rules)<br/>Caché inmutable input_hash (1.307 únicos, ~$0,10 USD Batch)<br/>974 anexos sustantivos + 333 cuerpos 8-K rescatados"]
    SLV["SILVER processed/sec/<br/>8k-exhibits-sentiment-2010-2023.parquet (5.611 x 27, 0 nulos)<br/>10k-10q-2010-2023.parquet (336 x 13, 0 nulos, coste $0)<br/>Cobertura 2.908/2.908 8-K + 336/336 10-K/10-Q | 100% has_exact_time=True"]
    GLD["GOLD gold/ (Fase 3)<br/>merge_asof Point-in-Time (NY ET) + agregación por sesión/item + flags 10-K/10-Q"]

    EDGAR --> DISC --> WSD --> PROC8K --> BRZ --> FUN
    BRZ -->|10-K/10-Q coste $0| SLV
    FUN -->|Coste $0| DET --> SLV
    FUN -->|1.307 sustantivos| LLM --> SLV --> GLD
```

> **Embudo determinista `$0`, rescate total y *Compliance-by-Design*:** El 76,7 % de los registros (`4.304 / 5.611`: anexos rutinarios de emisión de deuda/legal como `EX-4`/`EX-5`/`EX-8` y carátulas procedimentales `announcement_only`) se resuelven a neutro de forma determinista sin gastar API. Solo los `1.307` documentos económicamente sustantivos (`974` anexos `EX-99.1`/`EX-10.*`/`EX-2.*` + `333` cuerpos 8-K sin anexo rescatados por `clasificar_item_8k`) pasan por `claude-haiku-5-5` (`~$0,10 USD` en Batch API). Silver elimina el texto crudo extenso (`content`) reduciendo el dataset a **247 KB** y cubriendo los **2.908 Form 8-K únicos** descubiertos.

### Comandos de ejecución
```powershell
# 1. Descubrimiento histórico SEC EDGAR (10-Q/10-K a R2 + despacho 8-K/EX-* al scraper)
$env:PYTHONPATH="src"; uv run python -m sec.etl_historico

# 2. Procesado de zona cruda del scraper -> Bronze R2 (ítems 8-K + anexos EX-*)
$env:PYTHONPATH="src"; uv run python -m sec.etl_proces_raw_data_8k

# 3. Pipeline Silver de sentimiento SEC — simulación de conteos y coste sin llamar a API
$env:PYTHONPATH="src"; uv run python -m sec.etl_sentimientos_sec --dry-run

# 4. Pipeline Silver de sentimiento SEC — ejecución completa en modo Batch (-50% coste) + 10-K/10-Q
$env:PYTHONPATH="src"; uv run python -m sec.etl_sentimientos_sec --step all --include-10kq

# 5. Publicación independiente del catálogo Silver 10-K/10-Q (coste $0, sin ejecutar 8-K)
$env:PYTHONPATH="src"; uv run python -m sec.etl_sentimientos_sec --only-10kq

# 6. Modo producción en tiempo real (AWS Lambda / ingesta diaria)
$env:PYTHONPATH="src"; uv run python -m sec.etl_sentimientos_sec --realtime
```

---

## 2. Diccionario de Variables Silver (`processed/sec/8k-exhibits-sentiment-2010-2023.parquet`)

* **Granularidad:** 1 fila por unidad evaluable de Form 8-K (anexo `EX-*` o cuerpo consolidado `PRIMARY_8K` rescatado cuando el filing carece de anexos útiles): **`5.611` filas** (`record_id` único: `5.611 / 5.611`) cubriendo **`2.908` `accession_number` únicos**, con **`0` nulos** en las **`27` columnas**.
* **Cobertura temporal:** `2010-01-07` → `2023-12-19` (zona horaria oficial `America/New_York`, **100 %** con reloj oficial SEC al segundo).
* **Distribución de polaridad final:** `5.055` neutros (`0`, incluye `4.304` deterministas `$0`), `325` positivos (`+1`) y `231` negativos (`-1`).

### A. Identificadores regulatorios y entidad (5 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `record_id` | `string` | Silver (`shared.ids.generar_record_id`) | `SHA-256(ticker, accession_number, exhibit_url/PRIMARY_8K)[:24]` | Clave primaria determinista e idempotente por fila (simétrica con Silver Artículos; `5.611 / 5.611` únicos). | **Clave de trazabilidad** y auditoría en todos los plazos. |
| `accession_number` | `string` | Bronze SEC (`SECEdgarAdapter`) | Identificador oficial único del filing en SEC EDGAR (`2.908` únicos). | Clave oficial para agrupar múltiples anexos pertenecientes al mismo Form 8-K. | **Clave de trazabilidad** y agregación por filing en todos los plazos. |
| `ticker` | `string` | Bronze (`shared.tickets`) | Símbolo canónico (`BAC, C, GS, JPM, MS, WFC`). | Banco emisor del hecho relevante regulatorio. | **Clave de enlace** con `stocks` en Gold (no entra al modelo). |
| `company_name` | `string` | Silver (`shared.tickets`) | Razón social oficial canónica (`TICKETS[ticker]["name"]`). | Referencia legible para auditoría y dashboard Streamlit. | Informativo / UI (no entra a ML). |
| `cik` | `string` | Silver (`shared.tickets`) | Código oficial SEC canónico (`TICKETS[ticker]["cik"]`, ej. `CIK0000019617`). | Clave de enlace regulatorio homogénea con Silver Artículos. | **Clave de enlace** regulatorio. |

### B. Trazabilidad temporal SEC y Wall Street — Zero Data Leakage (7 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `filing_date` | `string` | Bronze SEC | `YYYY-MM-DD` (fecha oficial de registro en EDGAR). | Día calendario de presentación del Form 8-K. | Auditoría e inspección (no gobierna el corte intradía). |
| `report_date` | `string` | Bronze SEC | `YYYY-MM-DD` (fecha del evento reportado en el 8-K). | Fecha en que ocurrió el hecho material (puede ser anterior al filing). | **Corto:** permite medir retardo de divulgación (`filing_date - report_date`). **Medio/Largo:** bajo. |
| `acceptance_date_time` | `string` | Bronze SEC | Sello ISO-8601 UTC exacto al segundo emitido por los servidores de EDGAR. | Instante legal exacto en el que el mercado tuvo acceso público al documento. | **Crítico en corto plazo (`t+1`):** fuente primaria libre de sesgo de mirada al futuro. |
| `datetime` | `timestamp[us, America/New_York]` | Silver (`normalizar_fechas_ny`) | Conversión `acceptance_date_time` UTC → `America/New_York`. | Marca horaria oficial en horario NYSE para el cruce *Point-in-Time*. | **Crítico en corto plazo (`t+1`):** gobierna el corte `08:30–09:30 AM ET` en `merge_asof`. |
| `date` | `string` | Silver (`normalizar_fechas_ny`) | `YYYY-MM-DD HH:MM:SS` en hora NY. | Representación textual de `datetime` para inspección rápida. | Redundante con `datetime` (solo inspección). |
| `has_exact_time` | `bool` | Silver (`normalizar_fechas_ny`) | Siempre `True` (`5.611 / 5.611`, `0` registros `date_only`). | Confirma que el 100 % de los filings SEC tienen sello horario exacto al segundo. | **Garantía de calidad:** elimina la incertidumbre temporal que sí existe en prensa. |
| `market_session` | `string` | Silver (`normalizar_fechas_ny`) | `premarket` (`562`), `intraday` (`2.137`), `afterhours` (`2.912`). | Franja operativa NYSE en la que EDGAR publicó el 8-K. | **Corto:** **muy alto** (`premarket` entra el día `t`; `intraday`/`afterhours` pasan a `t+1` y explican el `overnight_gap`). **Medio/Largo:** bajo. |

### C. Clasificación estructural 8-K, anexos y embudo `$0` (6 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `linked_item` | `string` | Silver (`vincular_items_8k`) | Ítem sustantivo de mayor prioridad según `PRIORIDAD_ITEMS_8K` (ej. `Item 2.02`, `Item 8.01`, `Item 5.02`, `Item 9.01`). | Naturaleza regulatoria principal del evento (`Item 2.02` resultados, `Item 8.01` litigios/recompras, `Item 5.02` cambios directivos). | **Corto:** **MUY ALTO** (`Item 2.02` y `Item 8.01` disparan picos de volatilidad y ensanchan el túnel `[q10, q90]`). **Medio:** alto. **Largo:** medio. |
| `resolved_8k_items` | `string` | Silver (`vincular_items_8k`) | Lista ordenada de todos los ítems declarados en el filing (ej. `Item 2.02, Item 9.01`). | Contexto completo cuando un 8-K combina múltiples secciones. | **Corto:** medio (permite crear flags binarios por tipo de ítem en Gold). **Medio/Largo:** bajo. |
| `exhibit_type` | `string` | Bronze / Silver | Código oficial del anexo (`EX-99.1`, `EX-4.1`, `EX-5.1`, etc.) o `PRIMARY_8K` si proviene del rescate sin anexo. | Identifica el documento concreto analizado. | **Corto:** alto (`EX-99.1` concentra notas de prensa de resultados y anuncios críticos). **Medio/Largo:** bajo. |
| `exhibit_family` | `string` | Silver (`vincular_items_8k`) | Prefijo normalizado (`EX-99`, `EX-4`, `EX-5`, `EX-10`, `BODY_8K`, etc.). | Agrupación compacta de familias de anexos SEC. | **Corto:** medio (distingue comunicados corporativos `EX-99` de deuda/emisiones `EX-4/5`). **Medio/Largo:** bajo. |
| `exhibit_description` | `string` | Bronze SEC | Descripción del anexo en la tabla índice de EDGAR (o título del ítem en `PRIMARY_8K`). | Contexto legible para auditoría y UI. | Informativo / UI (no entra a ML). |
| `funnel_stage` | `string` | Silver (`procesador_exhibits`) | `deterministic_neutral_legal_debt` (`4.047`), `llm_target` (`974`), `llm_target_body` (`333`), `deterministic_neutral_body` (`257`). | Ruta que siguió el registro en el embudo estructural (`$0` vs LLM). | **Gobernanza y Gold:** permite diferenciar en Gold un neutro procedimental de deuda (`$0`) frente a una evaluación semántica sustantiva del LLM. |

### D. Sentimiento dirigido al banco emisor — `AnthropicSentimentEngine` + Embudo (9 columnas)

| Columna | Tipo | Origen | Fórmula / Regla | Qué significa | Impacto: Corto (1–5d) / Medio (1–3m) / Largo (>6m) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `input_hash` | `string` | Silver (`preparar_entradas_sec`) | `SHA-256(ticker, model, prompt_ver, contexto_1200)` (`1.307` únicos; `""` en deterministas `$0`). | Clave de caché inmutable (`processed/sec/sentiment_cache.parquet`, `82 KB`). | Idempotencia y ahorro de costes API. |
| `sentiment_label` | `int64` | Silver (`claude-haiku-5-5` / Embudo) | `-1` (negativo: `231`), `0` (neutro: `5.055`), `+1` (positivo: `325`) para el banco emisor. | Polaridad discreta del hecho relevante regulatorio. | **Corto:** **MUY ALTO** (sorpresas de resultados `Item 2.02`, multas/litigios y recompras). **Medio:** medio-alto. **Largo:** bajo. |
| `sentiment_score` | `double` | Silver (`claude-haiku-5-5` / Embudo) | Intensidad semántica continua acotada en `[-1, +1]` (`0.0` en deterministas). | **Señal numérica principal** SEC para Gold (homogénea con `articulos`). | **Corto:** **MUY ALTO** (informa tanto la dirección como el riesgo de cola del túnel). **Medio:** medio. **Largo:** bajo. |
| `p_pos`, `p_neg`, `p_neu` | `double` | Silver (`_normalizar_probabilidades`) | Distribución renormalizada (`p_pos + p_neg + p_neu = 1`; `(0, 0, 1)` en deterministas). | Probabilidades auxiliares compatibles con el contrato `BaseSentimentEngine`. | **Nota Gold:** colineales con `sentiment_score` → en Gold se prioriza `sentiment_score` para no diluir Boruta/TreeSHAP. |
| `sentiment_motivo` | `string` | Silver (`claude-haiku-5-5` / Embudo) | Justificación en 1 frase (ej. *"Beat EPS expectations"* o etiqueta del embudo `$0`). | Explicabilidad auditable del signo asignado al filing. | **Explicabilidad directa** en Streamlit (no entra a ML). |
| `sentiment_model` | `string` | Silver (`etl_sentimientos_sec`) | `claude-haiku-5-5` (`1.307`) o `deterministic_funnel` (`4.304`). | Linaje exacto del motor que generó el score. | Gobernanza y auditoría MLOps. |
| `sentiment_prompt_ver` | `string` | Silver (`etl_sentimientos_sec`) | `sec_v2_rules` (`1.307`) o `sec_funnel_v1` (`4.304`). | Versión del *System Prompt* regulatorio o del embudo aplicado. | Reproducibilidad y versionado de caché. |

---

## 3. Catálogo Silver 10-K / 10-Q (`processed/sec/10k-10q-2010-2023.parquet`)

Para cumplir estrictamente con la Arquitectura Medallion (evitando que Gold consulte `raw/` directamente), `etl_sentimientos_sec.py --only-10kq` promociona el catálogo de informes periódicos a Silver a coste **`$0`** (`336` filas × `13` columnas, **`0` nulos**, `56` filings exactos por banco: `84` `10-K` anuales + `252` `10-Q` trimestrales).

| Columna | Tipo | Origen | Descripción y uso en Gold |
| :--- | :--- | :--- | :--- |
| `record_id` | `string` | Silver (`shared.ids.generar_record_id`) | Clave primaria determinista `SHA-256(ticker, accession_number, form)[:24]` (`336 / 336` únicos, simétrica con Silver Artículos y 8-K). |
| `accession_number` | `string` | Bronze SEC | Clave única de deduplicación y trazabilidad SEC (`336` únicos). |
| `ticker` | `string` | Bronze (`shared.tickets`) | Banco emisor (`BAC, C, GS, JPM, MS, WFC`). |
| `company_name` | `string` | Silver (`shared.tickets`) | Razón social oficial canónica (`TICKETS[ticker]["name"]`) para auditoría y UI. |
| `cik` | `string` | Silver (`shared.tickets`) | Código oficial SEC canónico (`TICKETS[ticker]["cik"]`, ej. `CIK0000019617`). |
| `form` | `string` | Bronze SEC | `10-K` (`84`) o `10-Q` (`252`) → genera los flags booleanos `is_10k_day` / `is_10q_day` en Gold. |
| `filing_date` | `string` | Bronze SEC | Fecha calendario de registro ante EDGAR (`YYYY-MM-DD`). |
| `report_date` | `string` | Bronze SEC | Fecha de cierre del periodo fiscal (permite medir retardo de presentación). |
| `acceptance_date_time` | `string` | Bronze SEC | Sello ISO-8601 UTC oficial al segundo (`336/336`). |
| `datetime`, `date`, `has_exact_time`, `market_session` | `timestamp` / `string` / `bool` | Silver (`normalizar_fechas_ny`) | Contrato horario estándar `America/New_York` (`100 %` `has_exact_time=True`) para alinear cada publicación a día `t` (*premarket*) o `t+1` (*intraday*/*afterhours*) sin *data leakage*. |

---

## 4. Qué NO vive aquí (reservado para Capa Gold — Fase 3)
* **Alineación *Point-in-Time* (`merge_asof`):** asignación de cada filing a su sesión bursátil válida (`premarket` → día `t`; `intraday` y `afterhours` → día hábil `t+1`), aprovechando el `100 %` de cobertura horaria exacta de EDGAR.
* **Agregación por `(ticker, session_date)` y por `accession_number`:** consolidación de múltiples anexos de un mismo filing, *Sentiment Decay* exponencial ($T_{1/2}$), intensidad máxima/mínima de `sentiment_score` (calculada exclusivamente sobre `llm_target` / `llm_target_body` para no diluir la señal con deuda/legal `$0`) y banderas de evento regulatorio (`has_sec_8k`, `has_earnings_202`, `has_substantive_8k`, `is_10k_day`, `is_10q_day`).
