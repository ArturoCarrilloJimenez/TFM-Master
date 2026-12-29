# Validación Temporal, Restricciones PIT y Zero Leakage

## 1. Propósito y principio rector

En series temporales financieras, una partición aleatoria (*k-fold* estándar) destruye el orden cronológico, mezcla episodios de volatilidad compartida entre entrenamiento y evaluación y produce estimaciones artificialmente optimistas. Este documento establece el protocolo único de validación temporal del proyecto para predecir intervalos del retorno *overnight* (`target_overnight_gap`) de los seis grandes bancos estadounidenses (`BAC`, `C`, `GS`, `JPM`, `MS`, `WFC`), garantizando coherencia metodológica entre todas las familias de modelos.

---

## 2. Contrato de datos y restricciones Point-in-Time (PIT)

- **Target:** retorno *overnight* desde el cierre ajustado de la sesión $t-1$ (`16:00 ET`) hasta la apertura ajustada de la sesión $t$ (`09:30 ET`), definido en `src/gold/etl_gold.py` como `target_overnight_gap`.
- **Cutoff estricto:** `09:30 ET` del día de sesión $t$. Toda variable explicativa debe haberse generado y publicado **estrictamente antes** de ese instante.
- **Gold52 y 51 predictoras efectivas:** el archivo Parquet canónico (`data/gold_market_sentiment_2010_2023.parquet`, verificado mediante `CANONICAL_GOLD_SHA256` en `src/shared/parquet_cache.py`) contiene `21.132` filas (`3.522` sesiones × `6` bancos, `2010-01-04` a `2023-12-29`) y `55` columnas (`session_date`, `ticker`, `target_overnight_gap` y `52` features). El conjunto productivo estándar (`FEATURES_HIBRIDO_PROD`, `51` variables) excluye deliberadamente `news_sent_date_only_t0` para evitar ambigüedad de marca horaria en prensa sin hora exacta.
- **Cero doble desplazamiento:** las variables que ya incorporan desplazamiento previo al corte en la capa Gold (`vix_close_t1`, `range_1d_t1`, `kre_rv_20d_t1`, `sec_8k_is_earnings_today` mapeado con `cutoff_time="09:30"`, sorpresas macro ALFRED con *vintage* PIT) no se vuelven a desplazar en los notebooks de modelado.
- **Agrupación transversal obligatoria:** los seis bancos de una misma sesión $t$ comparten shocks macroeconómicos y sectoriales ($\rho \approx 0{,}75\text{–}0{,}85$). Por tanto, todas las particiones operan por **fecha de sesión completa** (los seis bancos siempre permanecen juntos en *train*, *validation* o *test*).

---

## 3. Esquema Walk-Forward expansivo externo (2019–2023)

Se emplea validación **Walk-Forward expansiva** por año calendario (`generar_splits_walk_forward(..., mode="expanding")` en [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py)):

| Fold externo | Ventana de entrenamiento | Ventana de evaluación OOF | $N_{\text{train}}$ | $N_{\text{test}}$ |
|---:|---|---|---:|---:|
| 2019 | `2010-01-04` a `2018-12-31` | `2019-01-02` a `2019-12-31` | 13.584 | 1.512 |
| 2020 | `2010-01-04` a `2019-12-31` | `2020-01-02` a `2020-12-31` | 15.096 | 1.518 |
| 2021 | `2010-01-04` a `2020-12-31` | `2021-01-04` a `2021-12-31` | 16.614 | 1.512 |
| 2022 | `2010-01-04` a `2021-12-31` | `2022-01-03` a `2022-12-30` | 18.126 | 1.506 |
| 2023 | `2010-01-04` a `2022-12-30` | `2023-01-03` a `2023-12-29` | 19.632 | 1.500 |

- **Total OOF consolidado:** `7.548` observaciones (`1.258` sesiones × `6` bancos), con clave única `(session_date, ticker)`.
- **Ausencia de solapamiento en frontera anual:** el target del último día hábil del año $Y-1$ se realiza a las `09:30 ET` de esa sesión, mientras que el primer día del año $Y$ mide el salto desde el cierre de fin de año hasta la primera apertura de $Y$. No existe ventana de horizonte superpuesta que exija *embargo* adicional para retornos de 1 sesión.
- **Modo rolling opcional:** `generar_splits_walk_forward` soporta también `mode="rolling"` con `window_years` validado en caché, aunque el estándar del proyecto es `expanding` para maximizar el número de episodios extremos observados en colas ($q_{10}, q_{90}$).

---

## 4. Validación temporal anidada (Train / Validation / Test)

Cuando un experimento requiere seleccionar decisiones con datos —como hiperparámetros (ver [Optimizacion_Hiperparametros.md](./Optimizacion_Hiperparametros.md)), pesos de un escalador o *early stopping*— **nunca se utilizan las ventanas externas (2019–2023) para decidir**. En su lugar se aplica **validación temporal anidada**:

1. Para cada fold externo $Y \in \{2019, 2020, 2021, 2022, 2023\}$, se construyen **dos folds internos expansivos** con los dos años inmediatamente anteriores $\{Y-2, Y-1\}$:
   - Fold interno 1: entrena con $\text{year} < Y-2$ y valida en $Y-2$.
   - Fold interno 2: entrena con $\text{year} < Y-1$ y valida en $Y-1$.
2. La función objetivo se agrega sobre los dos años internos combinados (`~3.012`–`3.030` filas, `~502`–`505` sesiones), mitigando la sensibilidad a un único régimen anual.
3. Una vez seleccionada la configuración óptima interna para el fold $Y$, se reentrena el modelo con **todo el pasado permitido** ($\text{year} < Y$) y se emite la predicción fuera de muestra sobre el año externo $Y$.

| Fold externo | Nivel interno 1 (train → val) | Nivel interno 2 (train → val) | $N_{\text{train}}$ mínimo interno |
|---:|---|---|---:|
| 2019 | `2010–2016` → `2017` | `2010–2017` → `2018` | 10.572 |
| 2020 | `2010–2017` → `2018` | `2010–2018` → `2019` | 12.078 |
| 2021 | `2010–2018` → `2019` | `2010–2019` → `2020` | 13.584 |
| 2022 | `2010–2019` → `2020` | `2010–2020` → `2021` | 15.096 |
| 2023 | `2010–2020` → `2021` | `2010–2021` → `2022` | 16.614 |

---

## 5. Reglas anti-fuga en preprocesamiento, ponderación y calibración

- **Transformaciones y estadísticos:** cualquier imputación, escalado, mediana de fold, selección de variables o ponderación de muestras (`sample_weight`) se estima exclusivamente sobre `train` dentro de cada fold.
- **Calibración post-hoc:** los scores de no conformidad se construyen solo con predicciones OOF de sesiones pasadas $t' < t$ cuyo target ya fue observado antes del cutoff de $t$ (ver [Calibracion_Causal.md](./Calibracion_Causal.md)).
- **Integridad de artefactos:** cada OOF se valida mediante `validar_oof` y tres huellas SHA-256 (`oof_alignment_sha256`, `oof_predictions_sha256`, `crossing_keys_sha256`) en [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py).

---

## 6. Carácter provisional de los OOF 2019–2023

> **Advertencia metodológica:** dado que los OOF `2019–2023` se utilizan de forma iterativa para comparar familias de modelos, escaladores, hiperparámetros y calibradores durante el desarrollo del TFM, **constituyen evidencia experimental de desarrollo y no un conjunto de test final independiente**. Cualquier selección definitiva del sistema candidato deberá evaluarse posteriormente sobre una ventana temporal futura no observada.

---

## 7. Referencias

- **Implementación:** [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py) (`validar_contrato_gold_pit`, `generar_splits_walk_forward`, `validar_oof`, `oof_fingerprints`), [`src/gold/etl_gold.py`](../../src/gold/etl_gold.py).
- **Bibliografía:**
  - Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213.
  - López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
  - Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
