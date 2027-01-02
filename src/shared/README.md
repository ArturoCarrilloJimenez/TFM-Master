# Módulo de Recursos Transversales (`src/shared/`)

Este paquete agrupa las utilidades compartidas, estándares de observabilidad y la **fuente única de verdad** (*Single Source of Truth*) para los identificadores de entidades financieras y constantes semánticas en el proyecto **TFM-Master**.

---

## 🏛️ Arquitectura del Módulo

`src/shared/` está diseñado para ser completamente agnóstico al dominio, sirviendo como soporte transversal para todos los módulos del sistema (ETLs, adaptadores de infraestructura, clasificadores y notebooks):

```mermaid
flowchart TD
    subgraph Consumers ["Módulos Consumidores"]
        A1["src/articulos/ (Bronze, Categorizador, Sentimiento & Silver)"]
        A2["src/mercado/ (Bronze & Silver Stocks + Macro)"]
        A3["src/sec/ (SEC EDGAR Adapter, ETL 8-K & Clasificador)"]
        A4["src/infrastructure/ (Storage, Compaction & Scraper)"]
        A5["scripts/ & src/notebooks/ (Figuras Memoria, EDA & Modelos)"]
    end

    subgraph Shared ["src/shared/ (Recursos Transversales)"]
        L["logging.py<br/><b>Logger Estructurado</b><br/>(ANSI + JSON + CWE-117)"]
        T["tickets.py<br/><b>Catálogo Canónico US Big 6</b><br/>(Ticker, CIK, Razón Social, Aliases)"]
        I["ids.py<br/><b>IDs & Hashes SHA-256</b><br/>(record_id, cat_hash, input_hash)"]
        C["parquet_cache.py<br/><b>Caché Dual Parquet ZSTD</b><br/>(Disco Local + Cloudflare R2)"]
        P["plot_style.py<br/><b>Estilo Editorial Memoria</b><br/>(Paleta, Tipografía, PDF/PNG 300 DPI)"]
        QE["quantile_eval.py<br/><b>Evaluación Cuantílica & PIT</b><br/>(Winkler, Pinball, WF, Bootstrap)"]
        QP["quantile_pipeline.py<br/><b>Escaladores, Calibración & Ensembles</b><br/>(S00-S10, CQR Causal, Export OOF)"]
    end

    A1 --> L & T & I & C
    A2 --> L & T
    A3 --> L & T
    A4 --> L
    A5 --> T & P & QE & QP

    classDef consumer fill:#1E293B,stroke:#38BDF8,stroke-width:2px,color:#F8FAFC;
    classDef shared fill:#064E3B,stroke:#10B981,stroke-width:2px,color:#F8FAFC;
    class A1,A2,A3,A4,A5 consumer;
    class L,T,I,C,P,QE,QP shared;
```

---

## 📦 Componentes y Guía de Uso

### 1. Observabilidad y Logging Estructurado (`logging.py`)

Proporciona la clase `Logger`, que reemplaza el uso de `print()` por logs enriquecidos con niveles de severidad (`INFO`, `WARNING`, `ERROR`, `DEBUG`), marcas de tiempo exactas, colores ANSI en terminal, **sanitización CRLF contra inyección de logs (CWE-117)** y soporte para **contexto JSON estructurado**.

#### 🎯 ¿Por qué usar `Logger` en lugar de `print()`?
* **Nivel de severidad configurable**: Permite filtrar trazas sin modificar el código.
* **Trazabilidad y contexto**: Admite serializar diccionarios, fechas, UUIDs y modelos Pydantic (`model_dump()`) dentro del log sin romper el proceso.
* **Sin colisiones en stdout**: Deshabilita la propagación indeseada (`propagate = False`) y cuenta con formateador estilizado `StyleFormatter`.

#### 🚀 Ejemplo de uso:

```python
from shared.logging import Logger

logger = Logger("MiModulo")

# 1. Log informativo simple
logger.info("Iniciando procesamiento de datos bursátiles...")

# 2. Log con contexto estructurado (ideal para métricas y trazabilidad)
metricas = {
    "ticker": "JPM",
    "filas_procesadas": 1250,
    "tiempo_segundos": 1.45,
}
logger.info("Descarga completada con éxito", context=metricas)

# 3. Advertencias y Errores
logger.warning("Conexión lenta detectada, aplicando reintento...")
logger.error("Fallo al conectar con el endpoint", context={"error_code": 503})
```

---

### 2. Fuente Única de Verdad Bancaria y Constantes Semánticas (`tickets.py`)

Centraliza el universo canónico de los 6 gigantes de la banca estadounidense (**US Big 6 Banks**) con sus claves bursátiles oficiales, códigos **CIK** ante la SEC, razones sociales y alias corporativos. Además, almacena vocabulario transversal de saliencia semántica (`MACRO_KEYWORDS`, `BOILERPLATE_SECTOR_PATTERNS`, `ANALYST_ROLE_TERMS`).

#### 📋 Datos Maestros de Entidades (`TICKETS`):

| Ticker | CIK SEC | Razón Social Oficial Registrada | Aliases Principales |
| :---: | :---: | :--- | :--- |
| **`JPM`** | `CIK0000019617` | JPMorgan Chase & Co. | `jpmorgan`, `chase`, `jamie dimon`, `jpm` |
| **`BAC`** | `CIK0000070858` | Bank of America Corp /DE/ | `bank of america`, `bofa`, `merrill lynch`, `bac` |
| **`WFC`** | `CIK0000072971` | Wells Fargo & Company/MN | `wells fargo`, `charlie scharf`, `wfc` |
| **`C`** | `CIK0000831001` | Citigroup Inc. | `citigroup`, `citi`, `jane fraser` |
| **`GS`** | `CIK0000886982` | Goldman Sachs Group Inc. | `goldman sachs`, `goldman`, `david solomon`, `gs` |
| **`MS`** | `CIK0000895421` | Morgan Stanley | `morgan stanley`, `ted pick`, `james gorman`, `ms` |

#### 🚀 Ejemplos de uso:

```python
from shared.tickets import TICKETS, ALIAS_BANCOS, MACRO_KEYWORDS

# 1. Obtener la lista completa de tickers objetivo:
tickers = list(TICKETS.keys())
# ['JPM', 'BAC', 'WFC', 'C', 'GS', 'MS']

# 2. Obtener el CIK o Razón Social de un banco:
cik = TICKETS["JPM"]["cik"]
razon_social = TICKETS["JPM"]["name"]
aliases = TICKETS["JPM"]["aliases"]

# 3. Mapear nombres en un DataFrame de Pandas:
import pandas as pd
df = pd.DataFrame({"ticker": ["JPM", "BAC", "GS"]})
df["company_name"] = df["ticker"].map(lambda t: TICKETS.get(t, {}).get("name", ""))
```

---

### 3. Identificadores Deterministas y Hashes de Caché (`ids.py`)

Centraliza la generación de claves SHA-256 inmutables para trazabilidad e idempotencia entre Bronze, Silver y los motores NLP/LLM:

* `generar_record_id(ticker, date, title)`: clave primaria determinista de 24 hex (96 bits) para registros Bronze/Silver.
* `generar_categorizer_hash(ticker, title, article, ...)`: clave SHA-256 de caché para el Gatekeeper semántico (`cat_hash`), evitando recomputar embeddings CPU sobre artículos ya clasificados.
* `generar_input_hash(ticker, model, prompt_version, contexto)`: clave SHA-256 de caché para inferencia de sentimiento LLM (`input_hash`), reduciendo costes de API mediante deduplicación exacta.

---

### 4. Caché Dual Parquet ZSTD Local + R2 (`parquet_cache.py`)

Orquesta la lectura/escritura resiliente con *fallback* automático entre disco local y Cloudflare R2 reutilizando exclusivamente `get_compactor()` y `get_storage_repository()`:

* `cargar_parquet_local_o_r2(local_path, s3_key)` / `guardar_parquet_local_y_r2(rows, local_path, s3_key)`
* `cargar_parquet_cache(key_col, local_path, s3_key)` / `guardar_parquet_cache(cache_map, local_path, s3_key)`

---

### 5. Estilo Editorial Unificado para Figuras (`plot_style.py`)

Alinea todas las gráficas de Matplotlib/Seaborn generadas para la memoria LaTeX (`docs/memoria/main.tex`) con una única paleta cromática institucional (`COLORES_TEMA`, `PALETA_BANCOS`), tipografía `Segoe UI`, dimensiones estándar (`FIGSIZE_SINGLE`, `FIGSIZE_DOUBLE`) y exportación vectorial `.pdf` + `.png` a `300 DPI` (`aplicar_estilo_memoria()`).

---

### 6. Evaluación Cuantílica, Validación PIT y Bootstrap Temporal (`quantile_eval.py`)

Proporciona el motor agnóstico al modelo para validar contratos `Gold` / PIT, generar particiones Walk-Forward y evaluar predicciones cuantílicas OOF con reproducibilidad exacta entre notebooks (`01_exp_lightgbm.ipynb`, `02_exp_catboost.ipynb` y futuros algoritmos):

* **Contrato PIT y Walk-Forward:** `validar_contrato_gold_pit()`, `generar_splits_walk_forward()`.
* **Métricas de intervalos:** `pinball_loss()`, `winkler_score()`, `metricas_bloque()`, `evaluar_oof()` (global, por banco, por año y por régimen mediante `event_mask()` y `unir_contexto_oof()`).
* **Integridad y fingerprints OOF:** `validar_oof()`, `sorted_oof()`, `validar_oof_compatibles()`, `fingerprint_oof()`, `oof_fingerprints()`.
* **Diagnósticos de cobertura y significancia estadística:** `diagnosticos_calibracion_por_banco()` (Kupiec y Christoffersen), `bootstrap_bloques_pareados()`, `evaluar_significancia_panel()`, `obtener_o_calcular_bootstrap_pareado()`.

---

### 7. Escaladores Adaptativos, Calibración Causal y Esquema de Ensembles (`quantile_pipeline.py`)

Centraliza las transformaciones del target y el almacenamiento estandarizado de predicciones OOF de forma independiente del algoritmo predictivo:

* **Escaladores adaptativos (`S00–S10`):** `vix_diario()`, `vix_banco()`, `parkinson_diario()`, `calcular_factor_escala()`, `aplicar_escala_target()`, `revertir_escala_cuantiles()`.
* **Calibración causal de intervalos:** `aplicar_calibracion_causal()` (variantes simétrica, asimétrica y condicionada a régimen, con warm-up explícito y registro de cruces/ensanchamientos).
* **Persistencia común para ensembles:** `exportar_oof_ensemble()` y `cargar_oof_ensemble()` bajo `data/experiments/ensemble/` con esquema unificado de metadatos PIT, cuantiles originales/calibrados, escalador, estado de warm-up e indicadores de régimen.

> Las pruebas de regresión de `quantile_eval.py` y `quantile_pipeline.py` residen en `src/test/test_quantile_modules.py`.

---

## ⚠️ Reglas y Buenas Prácticas

1. **Nunca escribir `print()` en producción**: Utiliza siempre `Logger("NombreDelModulo")`.
2. **Nunca duplicar listas de tickers hardcodeadas**: Si un script o notebook necesita saber cuáles son los bancos analizados, debe importar `TICKETS` desde `src/shared/tickets.py`.
3. **No introducir lógica de negocio en `shared`**: Este paquete solo debe contener contratos maestros y utilidades sin dependencias de dominio.
