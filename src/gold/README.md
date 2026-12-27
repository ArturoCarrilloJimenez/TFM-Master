# Módulo Gold (`src/gold/`)

Orquestador de la **Capa Gold** del TFM (`gold/market_sentiment_2010_2023.parquet`). Unifica las 5 tablas Silver desde Cloudflare R2 en una única matriz tabular lista para modelado cuantílico (`21.132` filas × `55` columnas: `2` claves + `1` target + `52` features candidatas, incluyendo `news_sent_date_only_t0` exclusiva de entrenamiento).

> **Versión vigente (`2026-12-26`, `ADR-NEWS-06`):** `SHA-256` Gold `4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba` (`4.490.633` bytes), reproducible desde Silver de noticias `015dcb6688a3e64663983c90924e115050c25cd3603427a3a97ebfadadfc4067` sin parches manuales. Las huellas canónicas viven en `shared.parquet_cache` (`CANONICAL_GOLD_SHA256`, `CANONICAL_SILVER_ARTICULOS_SHA256`) y los consumidores de modelado las verifican con `cargar_parquet_local_o_r2(..., expected_sha256=...)`. Versiones previas: `gold/backups/market_sentiment_2010_2023_pre_news_pit_20261226.parquet` en R2.

## Fuentes Silver consumidas (R2)

| Fuente | Clave R2 |
| :--- | :--- |
| Cotizaciones NYSE | `processed/yfinance/stocks_2009_2023.parquet` |
| Macro + ETFs + Calendario CPI/FOMC | `processed/yfinance/macro_2009_2023.parquet` |
| Artículos de Prensa (Claude; Silver con corrección temporal `ADR-NEWS-06`) | `processed/huggingface/multisource_bancos_2010_2023.parquet` |
| SEC Form 8-K (Sentimiento LLM) | `processed/sec/8k-exhibits-sentiment-2010-2023.parquet` |
| SEC Form 10-K / 10-Q | `processed/sec/10k-10q-2010-2023.parquet` |

## Ejecución

```bash
# Validación sin escritura (dry-run)
uv run python -m gold.etl_gold --dry-run

# Ejecución completa (copia local en data/ + subida a R2)
uv run python -m gold.etl_gold

# Ejecución con hora de corte personalizada (paridad train-serving)
uv run python -m gold.etl_gold --cutoff-time 09:00
```

## Tests

```bash
uv run pytest src/test/test_etl_gold.py -v
```
