# Métricas de Evaluación, Inferencia Estadística y Protocolo de Ensembles

## 1. Propósito

Este documento centraliza las definiciones matemáticas, unidades, reglas de interpretación, pruebas estadísticas y criterios de comparación aplicables a todos los modelos y futuros *ensembles* del proyecto. Todos los cálculos se ejecutan en el **espacio original del target** (`target_overnight_gap`, retorno decimal) sin redondeo interno; el redondeo se aplica únicamente en la presentación tabular.

---

## 2. Calidad predictiva: Pinball Loss, Winkler Score y Skill Score

### 2.1 Pinball Loss (pérdida cuantílica)

Para una observación $i$ con retorno realizado $y_i$ y predicción $q_{\tau,i}$ al nivel cuantílico $\tau \in (0, 1)$:

$$\rho_{\tau}(y_i - q_{\tau,i}) = \begin{cases} \tau\,(y_i - q_{\tau,i}), & y_i \ge q_{\tau,i}, \\ (1 - \tau)\,(q_{\tau,i} - y_i), & y_i < q_{\tau,i}. \end{cases}$$

Se reporta la media muestral multiplicada por $10.000$ en **puntos básicos (bps)** para $\tau = 0{,}10$, $\tau = 0{,}90$ y su media aritmética $\overline{\text{PB}} = \tfrac{1}{2}(\text{PB}_{0{,}10} + \text{PB}_{0{,}90})$. Menor es mejor.

### 2.2 Winkler Interval Score

Para el intervalo predictivo $[L_i, U_i] = [q_{10,i}, q_{90,i}]$ con cobertura nominal $1 - \alpha = 0{,}80$ ($\alpha = 0{,}20$, penalización $2/\alpha = 10$):

$$W_i = (U_i - L_i) + \frac{2}{\alpha}\max(L_i - y_i,\, 0) + \frac{2}{\alpha}\max(y_i - U_i,\, 0).$$

- Dentro del intervalo solo se paga la anchura $(U_i - L_i)$; fuera se añade 10 veces el exceso.
- Se reporta la media muestral $\overline{W}$ en **bps** (menor es mejor).
- **Identidad exacta sin cruces:** cuando $L_i \le U_i$ en todas las filas, se cumple matemáticamente $\overline{W}_{80} = 20 \cdot \overline{\text{PB}}(q_{10}, q_{90})$.

### 2.3 Winkler Skill Score

Mide la reducción porcentual relativa de Winkler respecto a una referencia (habitualmente `E00`, `E03` o el campeón de la fase anterior) evaluada sobre **exactamente las mismas filas**:

$$\text{Skill}_W = 100 \left(1 - \frac{\overline{W}_{\text{modelo}}}{\overline{W}_{\text{referencia}}}\right).$$

Positivo indica mejora; cero empate; negativo deterioro.

---

## 3. Calibración, colas, anchura, severidad y cruces

| Métrica | Definición matemática | Unidad | Objetivo / Lectura |
|---|---|---|---|
| **Coverage 80 %** | $100 \cdot \frac{1}{N}\sum_{i=1}^N \mathbb{I}(L_i \le y_i \le U_i)$ | % | Objetivo nominal `80 %` (franja orientativa `78–82 %`). |
| **Calibration Error** | $\text{Coverage} - 80$ | pp | Ideal `0 pp`; negativo = subcobertura, positivo = sobrecobertura. |
| **Tail Low / Tail High** | $100 \cdot \frac{1}{N}\sum \mathbb{I}(y_i < L_i)$ y $100 \cdot \frac{1}{N}\sum \mathbb{I}(y_i > U_i)$ | % (y conteo $n$) | Desigualdad estricta; objetivo nominal `10 %` en cada cola. |
| **Width Mean / Median / P90** | Media, mediana y percentil 90 de $(U_i - L_i)\cdot 100$ | % de retorno | *Sharpness*: menor es deseable solo con calibración comparable. |
| **Mean Lower / Upper Exceedance** | Promedio de $(L_i - y_i)$ dado $y_i < L_i$, y de $(y_i - U_i)$ dado $y_i > U_i$ (×10.000) | bps | Severidad condicional de los fallos (no es *Expected Shortfall*). `N/D` si no hay fallos. |
| **Quantile Crossing** | $100 \cdot \frac{1}{N}\sum \mathbb{I}(L_i > U_i)$ y conteo `crossing_n` | % (y $n$) | Objetivo `0 %`. Nunca se corrige silenciosamente. |

**Contrato ante cruces:** si un grupo contiene al menos un cruce ($L_i > U_i$), `winkler_bps` y las anchuras principales (`width_mean_%`, `width_median_%`, `width_p90_%`) devuelven `NaN` (`N/D`), y las comparaciones inferenciales quedan excluidas del ranking. Las columnas diagnósticas `winkler_valid_bps` y `width_*_valid_%` informan el subconjunto válido por separado.

---

## 4. Pruebas estadísticas e inferencia

### 4.1 Bootstrap temporal pareado por bloques móviles

Para contrastar la diferencia de Winkler entre dos modelos $m$ y $b$ respetando tanto la **correlación contemporánea entre los seis bancos** como la **autocorrelación temporal** (agrupamiento de volatilidad):

1. Para cada sesión $t \in \{1, \dots, T\}$, se promedia el Winkler de los seis bancos: $W_{m,t}$ y $W_{b,t}$, con diferencia pareada $d_t = W_{m,t} - W_{b,t}$ (en bps). Se exige que el panel tenga exactamente los mismos seis bancos en cada sesión.
2. Se remuestrean **bloques contiguos de $L$ sesiones** (Moving Block Bootstrap, *Künsch, 1989*), manteniendo juntos los seis bancos de cada fecha, durante $B = 2.000$ réplicas con semilla fija `42`.
3. Longitud principal **`L = 10` sesiones**, con análisis de sensibilidad obligatorio en **`L = 5` y `L = 20` sesiones**.
4. Se reportan el intervalo de confianza percentil al 95 % de $\bar{d}$ (`[P2.5, P97.5]`) y del `Skill (%)`. Solo existe evidencia estadística de mejora cuando el extremo superior del IC 95 % de $\bar{d}$ es estrictamente menor que `0` (o el inferior de Skill es mayor que `0`). Si el IC cruza cero, la diferencia se interpreta estrictamente como descriptiva, no significativa.

### 4.2 Pruebas de calibración por banco: Kupiec y Christoffersen

Se evalúan **por banco** (nunca agrupando los seis bancos como si fueran independientes, pues comparten shocks):

- **Kupiec (cobertura incondicional, 1995):** contrasta $H_0: p = p_0 = 0{,}20$ con $x$ fallos en $T$ sesiones ($\hat{p} = x/T$):
  $$LR_{uc} = -2 \ln\!\left(\frac{(1 - p_0)^{T-x}\,p_0^x}{(1 - \hat{p})^{T-x}\,\hat{p}^x}\right) \sim \chi^2_1.$$
- **Christoffersen Independence (1998):** contrasta independencia serial de la secuencia binaria de violaciones $v_t \in \{0, 1\}$ mediante conteos de transición $n_{ij}$ ($\pi_0 = n_{01}/(n_{00}+n_{01})$, $\pi_1 = n_{11}/(n_{10}+n_{11})$, $\hat{\pi} = (n_{01}+n_{11})/N_t$):
  $$LR_{ind} = -2 \ln\!\left(\frac{(1 - \hat{\pi})^{n_{00}+n_{10}}\,\hat{\pi}^{n_{01}+n_{11}}}{(1 - \pi_0)^{n_{00}}\,\pi_0^{n_{01}}\,(1 - \pi_1)^{n_{10}}\,\pi_1^{n_{11}}}\right) \sim \chi^2_1.$$
- **Christoffersen Conditional Coverage:** combina ambas propiedades en $LR_{cc} = LR_{uc} + LR_{ind} \sim \chi^2_2$. Se calculan p-values con `scipy.stats.chi2.sf` y se muestran en notación científica cuando $p < 10^{-3}$; si faltan observaciones ($T < 20$) o transiciones, el resultado es `N/D`.

---

## 5. Segmentación diagnóstica obligatoria

Todo modelo se desglosa con conteo $N$ explícito por:
- **Global (`2019–2023`)**, **por año (`2019`–`2023`)** y **por banco (`BAC`, `C`, `GS`, `JPM`, `MS`, `WFC`)**.
- **Días con Evento** (al menos una condición: `sec_8k_is_earnings_today == 1`, `sec_8k_sent_t0` no nulo, `cpi_core_accel_z_t0` no nulo, `days_to_next_nfp == 0`, `days_since_last_fomc == 1` o `vix_close_t1 > 25`) frente a **Días sin Evento** (condiciones normales).
- **Earnings (`Item 2.02`)** y **Alta Volatilidad (`VIX > 25`)** (regímenes solapados, no aditivos).

---

## 6. Protocolo de evaluación de futuros ensembles

Para garantizar que la futura combinación de familias de modelos (GBDT, probabilísticos, bosques, econometría) sea reproducible y libre de fuga:

1. **Esquema común de persistencia:** cada modelo exporta sus predicciones a `data/experiments/ensemble/ensemble_oof_<experiment_id>.parquet` mediante `exportar_oof_ensemble` ([`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py)), con columnas estándar `session_date`, `ticker`, `fold`, `model_family`, `experiment_id`, `y_true`, `q10_raw`, `q90_raw`, `q10_cal`, `q90_cal`, `scale_factor`, `scaler_code`, `is_warmup`, `is_event`, `is_earnings`, `is_vix_gt25` y metadata JSON con fingerprints y cutoff PIT.
2. **Alineación obligatoria:** todos los componentes del *ensemble* deben compartir claves `(session_date, ticker)`, folds y `y_true` idénticos (`validar_oof_compatibles`).
3. **Selección causal de pesos:** cualquier ponderación de modelos deberá estimarse exclusivamente sobre ventanas de validación internas pasadas, nunca sobre el periodo OOF evaluado.
4. **Diagnóstico previo de complementariedad:** antes de combinar dos familias, se auditan la correlación de pérdidas Winkler (por observación y fecha), correlación de errores de cuantiles, índice de Jaccard de incumplimientos y complementariedad por banco y régimen.
5. **Comparación justa:** se separan siempre las comparaciones entre modelos **sin calibrar** de las que incluyen calibración causal, y se exige mejora verificada mediante bootstrap pareado (`L = 5, 10, 20`) frente al mejor modelo individual.

---

## 7. Referencias

- **Implementación:** [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py), [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py).
- **Bibliografía:**
  - Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
  - Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.
  - Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50.
  - Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
  - Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
  - Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *JASA*, 67(337), 187–191.
