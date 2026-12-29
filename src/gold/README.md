# Módulo Gold (`src/gold/`)

Orquestador de la **Capa Gold** del TFM (`gold/market_sentiment_2010_2023.parquet`). Unifica las 5 tablas Silver desde Cloudflare R2 en una única matriz tabular lista para modelado cuantílico (`21.132` filas × `52` columnas: `2` claves + `1` target + `49` features candidatas, incluyendo `news_sent_date_only_t0` exclusiva de entrenamiento).

## Fuentes Silver consumidas (R2)

| Fuente | Clave R2 |
| :--- | :--- |
| Cotizaciones NYSE | `processed/yfinance/stocks_2009_2023.parquet` |
| Macro + ETFs + Calendario CPI/FOMC | `processed/yfinance/macro_2009_2023.parquet` |
| Artículos de Prensa (Claude) | `processed/huggingface/multisource_bancos_2010_2023.parquet` |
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
