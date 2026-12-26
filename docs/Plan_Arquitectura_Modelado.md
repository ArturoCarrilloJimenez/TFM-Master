# Plan y Arquitectura de Modelado — Copiloto Pre-Mercado (US Big 6 Banks)

Documento de referencia para compartir y alinear el diseño técnico, la estructura de código, los entornos de ejecución y las capas de visualización antes de iniciar la **Fase 3 (Modelado Cuantílico)** del TFM.

---

## 1. Problema de Negocio y Contrato Predictivo

> **Problema de negocio:** Anticipar antes de la apertura de Wall Street (**09:00–09:30 AM ET**) el rango de salto esperado y el riesgo de apertura (*overnight gap*) de los 6 grandes bancos de EE.UU. (`JPM`, `BAC`, `WFC`, `C`, `GS`, `MS`), explicando qué catalizadores (**Mercado, Macro, Prensa o Filings SEC**) impulsan la incertidumbre del día, para apoyar decisiones de gestión de riesgo, dimensionamiento de posición y alertas pre-mercado.

* **Producto final:** **Copiloto Pre-Mercado** (panel de riesgo diario + explicabilidad por catalizador).
* **Target único (ya implementado en Gold):** `target_overnight_gap` $= \ln(\text{adj\_open}_t / \text{adj\_close}_{t-1})$, cierre de ayer (`16:00 ET`) $\rightarrow$ apertura de hoy (`09:30 ET`).
* **Salida del modelo:** Banda cuantílica **`[q10, q50, q90]`** (túnel de confianza empírica del **80 %** + mediana central):
  * `q10`: cota bajista (proxy de *Value-at-Risk* de apertura al 90 %).
  * `q50`: tendencia central robusta.
  * `q90`: cota alcista.
  * `ancho = q90 - q10`: termómetro dinámico de incertidumbre/volatilidad.
* **Catálogo de modelos a evaluar:** Las **6 familias + 2 benchmarks econométricos** definidos en [`src/notebooks/modelos/README.md`](../src/notebooks/modelos/README.md).

---

## 2. Qué Reciclamos de lo Ya Construido (DRY)

No se reescribe nada de infraestructura ni de ingesta. El módulo de modelado se apoya directamente en:

| Componente existente | Ruta | Uso en la Fase de Modelado |
| :--- | :--- | :--- |
| **Matriz Gold** (`21.132 × 55`: 2 claves + target + 52 features) | `src/gold/etl_gold.py` | Dataset único (`gold/market_sentiment_2010_2023.parquet`), versión vigente `SHA-256 4bbdd7f8…` (`ADR-NEWS-06`, `2026-12-26`); verificable con `expected_sha256` en `src/shared/parquet_cache.py`. |
| **Caché Parquet local / R2** | `src/shared/parquet_cache.py` | Lectura transparente de Gold y de predicciones *out-of-sample* (`oof_*.parquet`). |
| **Storage S3/R2 + Compactador** | `src/dependencies/dependencies.py` | `get_storage_repository()` y `get_compactor()` para subir/descargar artefactos sin `boto3` suelto. |
| **Estilo visual de publicación** | `src/shared/plot_style.py` | Gráficas homogéneas listas para la memoria LaTeX (`docs/memoria/figures/`). |
| **Logging y catálogo bancario** | `src/shared/logging.py`, `src/shared/tickets.py` | Trazabilidad estructurada y desglose por banco (`JPM`, `BAC`, `WFC`, `C`, `GS`, `MS`). |
| **Patrón de interfaz `ABC`** | `src/articulos/models/base_nlp.py` | Mismo estándar Clean Architecture para enchufar cualquier familia de modelos. |

---

## 3. ¿Por Qué Separar en Varios `.py`? (Justificación Técnica + Criterio KISS)

Cuando se comparan **~13 algoritmos de 6 familias distintas** entre dos personas y en dos entornos (Local + Colab), meter todo en notebooks o en un único script monolítico genera 4 problemas concretos:

1. **Cero duplicación e inconsistencia en evaluación:** Si el *Walk-Forward*, la *Pinball Loss* o el *Winkler Score* se copian en 5 notebooks, cualquier cambio en una métrica obliga a editar 5 sitios y rompe la comparabilidad justa entre modelos.
2. **Aislamiento de dependencias pesadas (Local vs. Colab):** `lightgbm`, `catboost`, `lightgbmlss`, `arch` y `torch` tienen dependencias distintas. Si todos viven en un mismo `.py`, importar el archivo falla en un entorno que no tenga todo instalado. Separar `adapters/` permite importar solo la familia que se va a entrenar.
3. **Trabajo en paralelo sin conflictos de Git:** Cada miembro del equipo puede implementar o ajustar su familia en `adapters/<familia>.py` sin tocar los archivos del otro ni el motor común.
4. **Paridad *train–serving* limpia:** La futura App del Copiloto Pre-Mercado importará solo inferencia y post-procesado (`base.py`, `postprocess.py` y el adaptador ganador), sin arrastrar código de *backtesting* o *splits*.

> **Criterio KISS aplicado:** En lugar de atomizar el núcleo en micro-archivos, compactamos todo el motor común en **solo 5 archivos `.py`** en `src/modelos/`, cada uno con una única responsabilidad clara, más los adaptadores por familia en `src/modelos/adapters/`.

```mermaid
flowchart LR
    G["Gold Parquet (R2 / local)"] --> D["dataset.py<br/>(Splits + Bloques + Boruta)"]
    D --> R["runner.py<br/>(Orquestador Walk-Forward)"]
    A["adapters/*.py<br/>(6 Familias + Econometría)"] -->|"BaseQuantileModel"| R
    R --> M["metrics.py<br/>(Pinball, Cobertura, Winkler, Slices)"]
    R --> O["R2: models/oof/*.parquet<br/>+ models/metrics/*.json"]
    O --> N["04_comparativa_y_copiloto.ipynb<br/>(Ranking + Figuras LaTeX)"]
    O --> P["postprocess.py<br/>(CQR + TreeSHAP + Risk Overlay)"]
    P --> APP["App Copiloto Pre-Mercado<br/>(FastAPI + Dashboard)"]
```

---

## 4. Qué Habrá en Cada Archivo `.py`

### 4.1 Núcleo Común (`src/modelos/` — 5 archivos)

| Archivo | Responsabilidad única | Contenido concreto (clases / funciones clave) |
| :--- | :--- | :--- |
| **`base.py`** | **Contrato único de modelos** | • `QUANTILES = (0.10, 0.50, 0.90)` (configurable).<br>• Clase abstracta `BaseQuantileModel(ABC)` con `name`, `family`, `fit(X_train, y_train, meta_train=None)` y `predict_quantiles(X, meta=None) -> pd.DataFrame` (columnas `q10`, `q50`, `q90`).<br>• Validación de salida (sin `NaN`, verificación de cruces `q10 <= q50 <= q90`). |
| **`dataset.py`** | **Datos, bloques de ablación, *splits* y Boruta** | • `cargar_gold()`: envuelve `cargar_parquet_local_o_r2` y separa claves (`session_date`, `ticker`), target (`target_overnight_gap`) y features.<br>• **Constantes de bloques de ablación:** `FEATURES_SOLO_PRECIO`, `FEATURES_MERCADO_MACRO` (sin NLP), `FEATURES_HIBRIDO_PRODUCCION` (sin `news_sent_date_only_t0`) y `FEATURES_HIBRIDO_FULL`.<br>• `generar_splits_walk_forward(df)`: ventana expansiva fija (`2010–2018` $\rightarrow$ `2019`, ..., `2010–2022` $\rightarrow$ `2023`; 5 folds anuales OOS).<br>• `ejecutar_boruta_train_inicial(df)`: ejecuta Boruta **congelado únicamente en `2010–2018`** y guarda la lista fija de `15–25` features en JSON (cero *selection leakage*). |
| **`metrics.py`** | **Evaluación cuantílica y estratificada** | • `pinball_loss(y, y_hat, alpha)` por cuantil y media.<br>• `winkler_score(y, q10, q90, alpha=0.20)` (premia túneles estrechos bien calibrados).<br>• `empirical_coverage(y, q10, q90)` (objetivo `80 %`) y `crossing_rate(q10, q90)`.<br>• `evaluar_estratificado(df_oof)`: calcula métricas en **Global**, **Días con Evento** (`earnings`, `8-K`, `CPI`, `FOMC`, `VIX > 25`), **por Banco** (auditoría de sesgo) y **por Año/Régimen** (`2019–2023`).<br>• `bootstrap_ci_diferencia(oof_a, oof_b)`: intervalo de confianza 95 % para probar si un modelo mejora significativamente a otro. |
| **`runner.py`** | **Orquestador de experimentos y persistencia** | • `ejecutar_walk_forward(model_factory, df_gold, feature_cols, experiment_id)`: recorre los 5 folds, entrena, predice, cronometra tiempos de *fit/predict* y consolida el DataFrame OOS (`session_date, ticker, fold, y_true, q10, q50, q90`).<br>• Guarda automáticamente `models/oof/<experiment_id>.parquet` y `models/metrics/<experiment_id>.json` en local y Cloudflare R2 reutilizando `get_compactor()` y `get_storage_repository()`.<br>• `cargar_tabla_comparativa()`: lee todos los `metrics/*.json` y devuelve el ranking global unificado. |
| **`postprocess.py`** | **Capa de producto del Copiloto Pre-Mercado** | • **Calibración CQR opcional** (*Conformalized Quantile Regression*): ajuste post-hoc ligero si el modelo campeón se desvía del 80 % empírico.<br>• **TreeSHAP agrupado por pilar:** suma las contribuciones SHAP en los 4 bloques comprensibles para el usuario (**Mercado**, **Macro**, **Prensa**, **SEC**) + Top-3 factores del día.<br>• **Risk Overlay electoral (ADR-MACRO-03):** regla determinista para `tau ∈ [+1, +2]` de elecciones presidenciales (`2024, 2028...`) que emite alerta de riesgo extremo y ensancha simétricamente `[q10, q90]` sin alterar `q50`. |

### 4.2 Adaptadores por Familia (`src/modelos/adapters/` — 1 archivo por familia)

Cada adaptador implementa `BaseQuantileModel` (~40–80 líneas por archivo) encapsulando su propio preprocesado dentro de un `Pipeline` para garantizar cero *leakage* entre folds:

| Archivo | Algoritmos que envuelve | Preprocesado interno del adaptador | Entorno |
| :--- | :--- | :--- | :---: |
| `econometria.py` | `GJR-GARCH(1,1) Student-t`, `HAR-RV Cuantílico` | Serie de retornos por banco (`arch`) / 4 escalas HAR (`QuantileRegressor`). | Local CPU |
| `lineales.py` | `QuantileRegressor (L1)`, `Quantile GAM (Splines)` | `SimpleImputer(0.0)` + `RobustScaler` (+ `SplineTransformer`) dentro del `Pipeline`. | Local CPU |
| `gbdt.py` | `LightGBM`, `XGBoost Multi-Quantile`, `CatBoost MultiQuantile` | Ninguno (`NaN` nativos, sin escalado). | Local CPU |
| `probabilisticos.py` | `LightGBM-LSS (Student-t / Skew-t)`, `NGBoost (Student-t)` | Nativo en `LightGBM-LSS`; `SimpleImputer(0.0)` en `NGBoost`. | Local CPU |
| `bosques.py` | `Quantile Random Forest (QRF)`, `Extra-Trees Quantile` | `SimpleImputer(0.0)` dentro del `Pipeline`. | Local CPU |
| `deep_learning.py` | `Tabular ResNet / MLP`, `FT-Transformer`, `GRU/LSTM híbrida` | `SimpleImputer(0.0)` + indicadores `is_na` + `RobustScaler`; en GRU, secuencia atómica $L=20$ + vector $t_0$. | Colab GPU T4 |

### 4.3 Notebooks Finos (`src/notebooks/modelos/` — 5 notebooks)

Los notebooks **no contienen lógica de entrenamiento ni fórmulas de métricas**: importan `src/modelos/` y se dedican a lanzar experimentos, interpretar resultados y exportar figuras.

1. `00_boruta_y_baselines.ipynb`: Ejecuta Boruta (`2010–2018`), congela las features y corre **Econometría** + **Lineales/GAM**.
2. `01_gbdt_cuantilico.ipynb`: Corre **LightGBM, XGBoost y CatBoost** + **Estudio de Ablación** (`Solo Precio` $\rightarrow$ `+ Macro` $\rightarrow$ `+ SEC + Prensa`) + prueba con/sin `news_sent_date_only_t0`.
3. `02_probabilisticos_y_bosques.ipynb`: Corre **LightGBM-LSS, NGBoost, QRF y Extra-Trees**.
4. `03_deep_learning.ipynb`: Diseñado para ejecutarse en **Google Colab GPU T4** descargando Gold desde R2 y subiendo los `oof_*.parquet` de vuelta a R2.
5. `04_comparativa_y_copiloto.ipynb`: Consolida todos los `oof_*.parquet` de R2, construye la tabla final con IC 95 %, genera las figuras de la memoria y simula el **Copiloto Pre-Mercado** (túnel + TreeSHAP por pilar + *Risk Overlay*).

---

## 5. Dónde Correrán los Modelos y Dónde Se Guardan los Resultados

| Entorno | Qué corre aquí | Por qué |
| :--- | :--- | :--- |
| **Local (CPU + `uv`)** | Núcleo `src/modelos/`, tests (`pytest`), Boruta, Econometría, Lineales/GAM, **GBDT** (`LightGBM`, `XGBoost`, `CatBoost`), Probabilísticos y Bosques. | El panel Gold tiene `21.132` filas × `52` features: un *Walk-Forward* de 5 folds en GBDT tarda **segundos** en CPU local, con depuración inmediata y cero fricción. |
| **Google Colab (GPU T4)** | Familia 5 (`Tabular ResNet`, `FT-Transformer`) y Familia 6 (`GRU/LSTM híbrida`). | Acelera el entrenamiento PyTorch en GPU gratuita sin saturar el equipo local. Lee `gold/market_sentiment_2010_2023.parquet` de R2 y sube sus `oof_*.parquet` y `metrics_*.json` al mismo bucket. |
| **Cloudflare R2 (Data Lake)** | Almacenamiento único de artefactos entre Local, Colab y Producción. | Evita pasar archivos a mano entre Felipe, Arturo y Colab:<br>• `models/config/boruta_features.json`<br>• `models/oof/<experiment_id>.parquet`<br>• `models/metrics/<experiment_id>.json`<br>• `models/artifacts/<campeon>/` (modelo entrenado + metadatos) |

> **Tracking de experimentos (enfoque KISS):** Para ~13 modelos con contrato tabular homogéneo, guardar `metrics/<experiment_id>.json` + `oof/<experiment_id>.parquet` en R2 ofrece 100 % trazabilidad, reproducibilidad y coste cero sin tener que mantener un servidor MLflow adicional.

---

## 6. Dónde y Cómo Visualizaremos los Resultados (3 Capas)

```text
CAPA 1: Experimentación (Notebooks 00–04)
  ├── Ranking comparativo automático (Pinball Loss, Winkler Score, Cobertura 80 %, Tiempo)
  ├── Curvas de calibración por régimen (2019 calma, 2020 COVID, 2022 inflación, 2023 SVB)
  ├── Gráficos de ablación (Precio vs. +Macro vs. +NLP/SEC) en Global vs. Días con Evento
  └── Fan charts de túnel [q10, q50, q90] vs. salto real por banco

CAPA 2: Memoria del TFM (docs/memoria/figures/)
  ├── Exportación directa en .pdf y .png desde 04_comparativa_y_copiloto.ipynb
  ├── Estilo visual unificado con src/shared/plot_style.py
  └── Alimenta directamente 05_modelado.tex y 06_resultados.tex

CAPA 3: Producto Final — App Copiloto Pre-Mercado (Fase 4)
  ├── Backend FastAPI: carga el modelo campeón + postprocess.py y expone /predict/premarket
  └── Dashboard interactivo (Streamlit o frontend web ligero):
       • Semáforo diario de riesgo de los 6 bancos a las 09:00 ET
       • Banda esperada [q10, q50, q90] y ancho del túnel frente a la media histórica
       • Barras de explicación SHAP agrupadas por pilar (Mercado / Macro / Prensa / SEC)
       • Alerta explícita de Risk Overlay cuando aplica (ej. post-elecciones presidenciales)
```

---

## 7. Hoja de Ruta y Reparto Sugerido de Trabajo

| Fase | Entregable concreto | Criterio de cierre (*Definition of Done*) |
| :---: | :--- | :--- |
| **A. Cimientos** | `src/modelos/` (`base`, `dataset`, `metrics`, `runner`, `postprocess`) + `src/test/test_modelos_core.py` | Tests en verde con `pytest`, contrato `oof_*.parquet` validado con modelo *dummy*. |
| **B. Suelo científico** | `00_boruta_y_baselines.ipynb` + `adapters/econometria.py` + `adapters/lineales.py` | `boruta_features.json` congelado en `2010–2018`; métricas OOS de `GJR-GARCH`, `HAR-RV`, `QuantileRegressor` y `GAM` en R2. |
| **C. Núcleo GBDT + Ablación** | `01_gbdt_cuantilico.ipynb` + `adapters/gbdt.py` | `LightGBM`, `XGBoost` y `CatBoost` evaluados; escalera de ablación medida (Global vs. Días con Evento). |
| **D. Retadores** *(en paralelo)* | • `02_probabilisticos_y_bosques.ipynb` (Local)<br>• `03_deep_learning.ipynb` (Colab T4) | Todos los `oof_*.parquet` y `metrics_*.json` publicados en R2 bajo el mismo esquema. |
| **E. Campeón y Copiloto** | `04_comparativa_y_copiloto.ipynb` + figuras en `docs/memoria/figures/` + artefacto campeón en R2 | Modelo ganador seleccionado con IC 95 %, calibración verificada (~80 %), SHAP por pilar validado y listo para Fase 4 (API + App). |
