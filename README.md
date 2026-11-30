# Motor Predictivo Híbrido de Mercados Financieros (TFM Data Science)

> **Máster en Data Science e Inteligencia Artificial (EBIS)**  
> **Área:** Quantitative Finance, NLP, Time Series & MLOps  
> **Universo de Estudio:** Big 6 US Banks (`JPM`, `BAC`, `WFC`, `C`, `GS`, `MS`) + Benchmarks Macro (`^VIX`, `^GSPC`, `^TNX`, `^IRX`)

[![Python 3.14](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![Package Manager: uv](https://img.shields.io/badge/package_manager-uv-purple.svg)](https://docs.astral.sh/uv/)
[![Testing: pytest](https://img.shields.io/badge/testing-pytest-green.svg)](https://docs.pytest.org/)
[![Cloud Storage: Cloudflare R2](https://img.shields.io/badge/storage-Cloudflare_R2_(S3_API)-orange.svg)](https://www.cloudflare.com/products/r2/)

---

## 📌 1. Resumen Ejecutivo y Planteamiento del Problema

El objetivo central de este Trabajo de Fin de Máster (TFM) es diseñar y desplegar un **motor predictivo cuantitativo híbrido** capaz de anticipar la distribución de retornos y el riesgo intradiario en las acciones de los 6 gigantes de la banca de inversión estadounidense previa a la campana de apertura de Wall Street (**09:30 AM ET**).

### 💡 Pregunta de Investigación
> *«¿Es posible anticipar cambios de tendencia y picos de volatilidad en las cotizaciones bursátiles de los grandes bancos de EE.UU. fusionando el histórico de precios con el tono de noticias financieras y eventos regulatorios antes de la apertura del mercado?»*

* **Enfoque de Salida:** En lugar de una predicción puntual tradicional (regresión media propensa a error por ruido de mercado), el sistema predice un **túnel de retornos continuos** con un **intervalo de confianza empírico del 80 %** $[y_{0.10}, y_{0.90}]$ mediante **Regresión Cuantílica** (*Pinball Loss*).
* **Termómetro de Volatilidad:** El ancho del túnel predicho actúa como indicador dinámico de incertidumbre y riesgo para mesas de tesorería y carteras institucionales.
* **Rigor Temporal (*Zero Data Leakage*):** Todas las fuentes exógenas se normalizan a horario oficial de Wall Street (`America/New_York`) y se alinean mediante `merge_asof(direction="backward")`, desplazando estrictamente a $t+1$ cualquier noticia sin hora exacta (`has_exact_time=False` / `date_only`).

---

## 🏛️ 2. Arquitectura Medallion y Datasets en Cloudflare R2

El pipeline opera bajo una arquitectura **Medallion Data Lake** sobre almacenamiento compatible S3 en **Cloudflare R2** (compresión columnar **Parquet ZSTD**, coste `0,00 €` de egress):

![diagrama inicial](./img/diagrama-de-tfm-predecir-la-bolsa.png)

### Estado actual del Data Lake

| Capa | Prefijo R2 | Dataset | Granularidad y Volumen | Estado |
| :--- | :--- | :--- | :--- | :---: |
| **Bronze** | `raw/yfinance/` | `stocks_2009_2023.parquet` | `22.644 × 8` (`2009–2023`, 1 año de *warm-up*, `date32`) | ✅ Publicado |
| **Bronze** | `raw/yfinance/` | `macro_2009_2023.parquet` | `15.092 × 8` (`^VIX`, `^GSPC`, `^TNX`, `^IRX`) | ✅ Publicado |
| **Bronze** | `raw/huggingface/` | `multisource_bancos_2010_2023.parquet` | `89.846 × 16` noticias limpias (`America/New_York`, `record_id`) | ✅ Publicado |
| **Bronze** | `raw/sec/` | `8k-2010-2023.parquet` | `5.424` ítems en `2.903` Form 8-K únicos | ✅ Publicado |
| **Bronze** | `raw/sec/` | `8k-exhibits-2010-2023.parquet` | `5.531` anexos `EX-*` (excl. XBRL `EX-101.*`) en `2.324` filings | ✅ Publicado |
| **Bronze** | `raw/sec/` | `10k-10q-2010-2023.parquet` | `336` filings trimestrales y anuales | ✅ Publicado |
| **Silver** | `processed/huggingface/` | `multisource_bancos_2010_2023.parquet` | `27.350 × 24` (`0` nulos; Gatekeeper v2 + `claude-haiku-5-5`, `88,8 %` acc GT) | ✅ Publicado |
| **Silver** | `processed/yfinance/` | `stocks_2009_2023.parquet` | `22.644 × 21` (atómico: ajuste dividendos, gaps, `clv`, calendario NYSE) | ✅ Publicado |
| **Silver** | `processed/yfinance/` | `macro_2009_2023.parquet` | `3.774 × 9` (pivote diario alineado 1:1 a NYSE, `ffill` causal, `term_spread_10y_3m`) | ✅ Publicado |
| **Gold** | `gold/` | Matriz de modelado y predicciones | Fusión Point-in-Time, *rolling windows*, *Sentiment Decay*, Boruta, Cuantiles y TreeSHAP | ⏳ Fase 3 |

---

## 🏦 3. Universo Bancario Analizado (Big 6 US Banks)

Los datos se filtran y normalizan según el catálogo canónico oficial de la SEC definido en [`src/shared/tickets.py`](src/shared/tickets.py):

| Ticker | Entidad Financiera | CIK SEC | Noticias Bronze (2010–2023) | Eventos 8-K (2010–2023) |
| :---: | :--- | :---: | :---: | :---: |
| **`JPM`** | JPMorgan Chase & Co. | `0000019617` | 18.953 noticias | 609 filings |
| **`BAC`** | Bank of America Corp. | `0000070858` | 11.509 noticias | 678 filings |
| **`WFC`** | Wells Fargo & Company | `0000072971` | 16.075 noticias | 487 filings |
| **`C`** | Citigroup Inc. | `0000831001` | 8.647 noticias | 468 filings |
| **`GS`** | Goldman Sachs Group Inc. | `0000886982` | 18.321 noticias | 390 filings |
| **`MS`** | Morgan Stanley | `0000895421` | 16.341 noticias | 276 filings |
| **TOTAL** | — | — | **89.846 Bronze → 27.350 Silver** | **2.908 descubiertos (2.903 procesados)** |

---

## 📂 4. Estructura del Proyecto (Clean Architecture)

El código sigue estrictamente **Clean Architecture** (separación de interfaces, casos de uso e infraestructura) e inyección de dependencias:

```text
TFM-Master/
├── .agents/                          # Reglas operativas y sincronización con Obsidian Vault
├── .github/workflows/                # CI/CD: pytest, cobertura y análisis SonarCloud
├── docs/
│   ├── memoria/                      # Memoria académica modular en LaTeX (XeLaTeX / TikZ)
│   │   ├── main.tex                  # Documento maestro y maquetación editorial
│   │   ├── referencias.bib           # Bibliografía BibLaTeX (IEEE) verificada
│   │   ├── compilar.ps1              # Script de compilación local (MiKTeX + Biber)
│   │   ├── README.md                 # Guía de compilación LaTeX / Overleaf
│   │   ├── chapters/                 # Capítulos modulares (01_introduccion .. anexos)
│   │   └── figures/                  # Figuras vectoriales (.pdf) y alta resolución (.png 300 DPI)
│   └── PropuestaTFM.pdf              # Propuesta formal de Fase 1
├── img/                              # Diagramas arquitectónicos del sistema
├── scripts/
│   └── generar_figuras_memoria.py    # Generador reproducible de figuras editoriales desde R2
├── src/
│   ├── articulos/                    # DOMINIO NOTICIAS (Bronze + Silver NLP/LLM)
│   │   ├── README.md                 # Flujo Medallion y diccionario Silver (24 columnas)
│   │   ├── etl_multisource.py        # ETL Bronze: DuckDB pushdown -> NY ET -> record_id -> R2
│   │   ├── etl_categorizador.py      # ETL Gatekeeper v2 (all-MiniLM-L6-v2 + caché cat_hash)
│   │   ├── etl_sentimientos.py       # ETL Sentimiento (Claude Haiku 5.5 + caché input_hash)
│   │   ├── etl_silver.py             # Orquestador Silver (poda de texto crudo -> R2)
│   │   └── models/                   # base_nlp.py, categorizador/ y sentiment/ (BaseSentimentEngine)
│   ├── config/                       # CONFIGURACIÓN: Pydantic Settings V2 (.env tipado)
│   │   ├── README.md
│   │   └── settings.py
│   ├── dependencies/                 # INYECCIÓN DE DEPENDENCIAS: Singletons (storage, compactor, scraper)
│   │   └── dependencies.py
│   ├── infrastructure/               # INFRAESTRUCTURA: Puertos y Adaptadores desacoplados
│   │   ├── README.md
│   │   ├── compaction/               # ParquetCompactor en RAM con PyArrow ZSTD
│   │   ├── scraper/                  # Cliente HTTP hacia WebScrapingDistributed API
│   │   └── storage/s3/               # S3StorageRepository asíncrono (aioboto3 -> Cloudflare R2)
│   ├── mercado/                      # DOMINIO MERCADO (Bronze + Silver Stocks & Macro)
│   │   ├── README.md                 # Flujo Medallion y diccionario Silver (stocks + macro)
│   │   ├── yfinance_extractor.py     # Extractor puro panel largo (2009-2023, auto_adjust=False)
│   │   ├── etl_bronze.py             # Orquestador Bronze (bancos + macro -> R2)
│   │   └── etl_silver.py             # Orquestador Silver atómico (ajuste dividendos, gaps, ffill macro)
│   ├── notebooks/                    # RESEARCH & EDA (articulos/, finbert/, mercado/, sec/, zero_shot/)
│   ├── sec/                          # DOMINIO REGULATORIO: SEC EDGAR (8-K, anexos EX-*, 10-K/Q)
│   │   ├── adaptador.py              # Descubrimiento dinámico CIK y paginación profunda
│   │   ├── etl_historico.py          # Despacho a WebScrapingDistributed con follow_links (EX-*)
│   │   ├── etl_proces_raw_data_8k.py # Segmentación de ítems 8-K y anexos EX-* en R2
│   │   └── clasificador_estructural.py # Clasificación estructural de ítems y anexos SEC
│   ├── shared/                       # TRANSVERSAL: Utilidades sin dependencias de dominio
│   │   ├── README.md
│   │   ├── ids.py                    # Claves SHA-256 (record_id, cat_hash, input_hash)
│   │   ├── logging.py                # Logger estructurado ANSI/JSON con sanitización CWE-117
│   │   ├── parquet_cache.py          # Caché dual Parquet ZSTD (disco local + R2)
│   │   ├── plot_style.py             # Estándar editorial único Matplotlib/Seaborn (300 DPI)
│   │   └── tickets.py                # Catálogo canónico US Big 6 y constantes semánticas
│   └── test/                         # Suite de tests unitarios y de integración (pytest + Moto)
├── .env.template                     # Plantilla de variables de entorno
├── pyproject.toml                    # Dependencias y configuración (uv + ruff + pytest)
└── README.md                         # Documentación principal del repositorio
```

---

## 📚 Documentación Técnica Interna

Cada módulo cuenta con su propia guía técnica y diccionario de variables:

* 📰 **[Módulo de Artículos y Sentimiento (`src/articulos/README.md`)](src/articulos/README.md)**: Flujo Medallion de prensa financiera, Gatekeeper Few-Shot v2, `AnthropicSentimentEngine` y diccionario completo de las 24 columnas Silver.
* 📈 **[Módulo de Mercado (`src/mercado/README.md`)](src/mercado/README.md)**: Ingesta Bronze `2009–2023`, transformación Silver atómica (`stocks` + `macro`) y diccionario de variables con impacto por horizonte.
* ⚙️ **[Módulo de Configuración (`src/config/README.md`)](src/config/README.md)**: Patrón `Pydantic Settings` frente a `os.getenv` y catálogo completo de variables de entorno.
* 🏗️ **[Capa de Infraestructura (`src/infrastructure/README.md`)](src/infrastructure/README.md)**: Arquitectura hexagonal, `get_storage_repository()`, `get_compactor()` (Parquet ZSTD) y `ScraperProducerAdapter`.
* 🧩 **[Recursos Transversales (`src/shared/README.md`)](src/shared/README.md)**: `Logger` sanitizado (CWE-117), catálogo `TICKETS`, hashes SHA-256 (`ids.py`), caché dual (`parquet_cache.py`) y estilo editorial (`plot_style.py`).
* 📄 **[Memoria Académica LaTeX (`docs/memoria/README.md`)](docs/memoria/README.md)**: Compilación local con MiKTeX (`XeLaTeX` + `Biber`) y guía para Overleaf.

---

## 🛠️ 5. Stack Tecnológico

* **Lenguaje y Gestor:** Python 3.14+ gestionado con [Astral `uv`](https://docs.astral.sh/uv/).
* **Motor Analítico In-Memory:** `duckdb` (*pushdown predicates* sobre Parquets masivos) y `pyarrow` (compactación columnar ZSTD en RAM).
* **Data Processing & Validación:** `pandas`, `pydantic` V2 y `pydantic-settings`.
* **Almacenamiento Cloud:** `boto3` y `aioboto3` (API S3 Signature v4 sobre **Cloudflare R2**).
* **NLP & Sentimiento:** `sentence-transformers` (`all-MiniLM-L6-v2` Prototypical Gatekeeper), **Anthropic Claude** (`claude-haiku-5-5` Batch/Realtime vía `BaseSentimentEngine`) y `transformers` (`ProsusAI/finbert` en SEC).
* **Modelado Cuantitativo (Fase 3):** `lightgbm`, `xgboost` (Regresión Cuantílica $q=0.10, q=0.90$), `boruta`, `shap` (*TreeSHAP*) y `streamlit` (Dashboard Fase 4).
* **Testing, Calidad y Memoria:** `pytest`, `pytest-asyncio`, `pytest-cov`, `moto`, `ruff`, `SonarCloud`, `matplotlib`/`seaborn` y `XeLaTeX` + `TikZ`.

---

## 🚀 6. Guía de Instalación y Ejecución

### 6.1. Clonar el repositorio y sincronizar dependencias
```bash
git clone https://github.com/ArturoCarrilloJimenez/TFM-Master.git
cd TFM-Master
uv sync --dev
```

### 6.2. Configuración del entorno (`.env`)
Copiar `.env.template` a `.env` en la raíz del proyecto y completar las credenciales:

```env
# Cloudflare R2 / S3
DEFAULT_REGION_AWS=auto
AWS_ACCESS_KEY_ID=tu_r2_access_key
AWS_SECRET_ACCESS_KEY=tu_r2_secret_key
S3_ENDPOINT_URL=https://<account_id>.r2.cloudflarestorage.com
S3_BUCKET_NAME=tfm-master-prediccion-bancos-usa
SCRAPER_S3_BUCKET_NAME=scraping-data-lake
S3_REGION=auto

# WebScrapingDistributed API (opcional si se ejecuta scraping SEC)
SCRAPER_API_URL=https://webscraping-distributed.duckdns.org
SCRAPER_BASIC_AUTH_USER=
SCRAPER_BASIC_AUTH_PASSWORD=

# Anthropic Claude (necesario para inferencia de sentimiento Silver)
ANTHROPIC_API_KEY=sk-ant-...
CLAUDE_MODEL_DEFAULT=claude-haiku-5-5
ANTHROPIC_PROMPT_VERSION=v1_en
```

### 6.3. Ejecución de Pipelines Bronze y Silver
```powershell
# --- MERCADO (Yahoo Finance: Big 6 + Macro 2009-2023) ---
$env:PYTHONPATH="src"; uv run python -m mercado.etl_bronze --dataset all
$env:PYTHONPATH="src"; uv run python -m mercado.etl_silver

# --- ARTÍCULOS (Multisource -> Gatekeeper v2 -> Claude Haiku 5.5 -> Silver R2) ---
$env:PYTHONPATH="src"; uv run python -m articulos.etl_multisource
$env:PYTHONPATH="src"; uv run python -m articulos.etl_silver --dry-run
$env:PYTHONPATH="src"; uv run python -m articulos.etl_silver --step all

# --- SEC EDGAR (Descubrimiento histórico 8-K/10-K/10-Q y procesado de anexos EX-*) ---
$env:PYTHONPATH="src"; uv run python -m sec.etl_historico
$env:PYTHONPATH="src"; uv run python -m sec.etl_proces_raw_data_8k
```

### 6.4. Figuras y Compilación de la Memoria LaTeX
```powershell
# Regenerar figuras vectoriales (.pdf y .png 300 DPI) desde Cloudflare R2
$env:PYTHONPATH="src"; uv run python scripts/generar_figuras_memoria.py

# Compilar memoria académica (docs/memoria/main.pdf)
.\docs\memoria\compilar.ps1
```

### 6.5. Tests y Calidad de Código
```powershell
# Suite completa de tests con informe de cobertura
uv run pytest --cov=src --cov-report=term-missing

# Linter Ruff
uv run ruff check .
```
