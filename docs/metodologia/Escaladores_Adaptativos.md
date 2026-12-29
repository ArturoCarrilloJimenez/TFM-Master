# Escaladores Adaptativos del Target

## 1. Fundamento matemático y motivación econométrica

Los retornos *overnight* bancarios exhiben **heterocedasticidad condicional marcada**: la dispersión diaria puede multiplicarse por cinco o más entre regímenes de calma y episodios de crisis (p. ej., repuntes del VIX o tensión bancaria). Cuando un modelo basado en árboles estima directamente los cuantiles condicionales $(q_{10}, q_{90})$ sobre el retorno bruto $y_{i,t}$, enfrenta dos limitaciones estructurales:

1. Debe dedicar capacidad de partición simultáneamente a modelar el **nivel de volatilidad** y la **forma/asimetría de las colas**.
2. Los árboles de decisión **no extrapolan** fuera del rango de valores vistos en entrenamiento; ante un shock más severo que el historial de *train*, los intervalos tienden a saturarse y subcubrir.

El **escalado adaptativo multiplicativo** descompone el retorno en un factor de escala causal $s_{i,t} > 0$ (volatilidad diaria estimada antes de las `09:30 ET`) y un residuo estandarizado adimensional $z_{i,t}$:

$$y_{i,t} = s_{i,t} \cdot z_{i,t}, \qquad z_{i,t} = \frac{y_{i,t}}{s_{i,t}}.$$

Si $s_{i,t}$ captura adecuadamente la escala condicional de volatilidad, la distribución de $z_{i,t}$ resulta mucho más estacionaria entre regímenes, permitiendo que el estimador cuantílico aprenda la forma relativa de las colas y las señales no lineales de calendario, macro, prensa y SEC con menor varianza.

---

## 2. Transformación directa e inversa

Sea $\tilde{s}_{i,t}$ el estimador causal de volatilidad diaria en unidades decimales y $\epsilon = 10^{-4}$ un suelo numérico positivo (`SCALE_FLOOR = 1e-4`):

$$s_{i,t} = \max(\tilde{s}_{i,t},\; 10^{-4}).$$

1. **Entrenamiento (transformación directa):** sobre el fold de entrenamiento `tr`, el modelo ajusta los cuantiles $\tau \in \{0{,}10,\, 0{,}90\}$ usando como objetivo $z_{i,t} = y_{i,t} / s_{i,t}$ (`aplicar_escala_target`).
2. **Inferencia (transformación inversa):** dadas las predicciones normalizadas $\hat{q}^{(z)}_{10,i,t}$ y $\hat{q}^{(z)}_{90,i,t}$ sobre el fold de validación/test, se recuperan los intervalos en la escala original del retorno decimal mediante:

$$\hat{q}_{10,i,t} = s_{i,t} \cdot \hat{q}^{(z)}_{10,i,t}, \qquad \hat{q}_{90,i,t} = s_{i,t} \cdot \hat{q}^{(z)}_{90,i,t}$$

(`revertir_escala_cuantiles`). Por equivariancia escalar positiva de los cuantiles ($Q_\tau(s \cdot Z \mid X) = s \cdot Q_\tau(Z \mid X)$ para todo $s > 0$ medible respecto a $\mathcal{F}_{t-1}$), la transformación preserva el orden de los cuantiles y mantiene exacta la interpretación probabilística en el espacio original.

### Distinción entre factor de escala y features del modelo

El factor $s_{i,t}$ actúa **únicamente como normalizador del target y reescalador inverso de las predicciones**. Las variables predictoras $X$ no se eliminan ni alteran, de modo que el algoritmo sigue disponiendo del conjunto completo de features para capturar interacciones y asimetrías en el espacio estandarizado.

---

## 3. Catálogo de escaladores definidos (S00–S10)

Todas las componentes deben expresarse en **volatilidad diaria decimal** (mismo orden de magnitud que $|y_{i,t}|$, típicamente $0{,}008\text{–}0{,}025$ en días normales):

- **VIX diario:** $\sigma^{\text{VIX}}_t = \dfrac{\text{vix\_close\_t1}_t}{100 \cdot \sqrt{252}}$ (convierte volatilidad implícita anualizada en porcentaje a volatilidad diaria decimal).
- **VIX banco:** $\sigma^{\text{VIX-banco}}_{i,t} = \sigma^{\text{VIX}}_t \cdot \text{clip}(\text{beta\_spx\_60d}_{i,t},\; 0{,}7,\; 2{,}5)$.
- **Parkinson diario:** $\sigma^{\text{Park}}_{i,t} = \dfrac{\text{range\_1d\_t1}_{i,t}}{\sqrt{4 \ln 2}}$ (estimador de volatilidad diaria basado en rango intradía previo).

| ID | Nombre / tipo | Fórmula de $\tilde{s}_{i,t}$ | Columnas Gold52 requeridas | Naturaleza de la señal |
|---|---|---|---|---|
| **S00** | Sin escalado | $1$ | Ninguna | Referencia en escala bruta |
| **S01** | Realizada corta | $\text{rv\_5d}$ | `rv_5d` | Individual, alta sensibilidad reciente |
| **S02** | Volatilidad overnight | $\text{overnight\_vol\_20d}$ | `overnight_vol_20d` | Individual, específica del tramo cierre-apertura |
| **S03** | Garman-Klass 20d | $\text{gk\_vol\_20d}$ | `gk_vol_20d` | Individual, OHLC 20 sesiones |
| **S04** | VIX diario | $\sigma^{\text{VIX}}_t$ | `vix_close_t1` | Sistémica, *forward-looking* |
| **S05** | Mezcla histórica | $0{,}5\,\text{rv\_5d} + 0{,}5\,\text{gk\_vol\_20d}$ | `rv_5d`, `gk_vol_20d` | Individual rápida + lenta |
| **S06** | Implícita + realizada | $0{,}5\,\sigma^{\text{VIX}}_t + 0{,}5\,\text{rv\_5d}$ | `vix_close_t1`, `rv_5d` | Sistémica + individual |
| **S07** | VIX ajustado por beta | $\sigma^{\text{VIX-banco}}_{i,t}$ | `vix_close_t1`, `beta_spx_60d` | Sistémica modulada por beta 60d |
| **S08** | Mezcla VIX banco + rango | $0{,}5\,\sigma^{\text{VIX-banco}} + 0{,}3\,\sigma^{\text{Park}} + 0{,}2\,\text{rv\_5d}$ | `vix_close_t1`, `beta_spx_60d`, `range_1d_t1`, `rv_5d` | Híbrida con rango diario |
| **S09** | Envolvente máximo | $\max(\sigma^{\text{VIX-banco}}_{i,t},\; \sigma^{\text{Park}}_{i,t})$ | `vix_close_t1`, `beta_spx_60d`, `range_1d_t1` | Envolvente conservadora |
| **S10** | Tres capas equiponderado | $\dfrac{\sigma^{\text{VIX}}_t + \text{kre\_rv\_20d\_t1}_t + \text{rv\_5d}_{i,t}}{3}$ | `vix_close_t1`, `kre_rv_20d_t1`, `rv_5d` | Sistémica (S&P 500) + sectorial (KRE) + individual |

---

## 4. Requisitos de reutilización y garantías PIT

Para reutilizar cualquier escalador en nuevas arquitecturas (CatBoost, XGBoost, LightGBM-LSS, NGBoost, QRF, GAM o redes):

1. **Verificación previa estricta:** antes de entrenar cada fold se comprueba presencia de columnas, ausencia total de `NaN`, finitud y positividad tras aplicar `SCALE_FLOOR = 1e-4`. Nunca se imputa silenciosamente ni se descartan observaciones.
2. **Evaluación obligatoria en escala original:** las métricas de comparación ([Metricas_Evaluacion.md](./Metricas_Evaluacion.md)) se calculan siempre tras revertir el escalado (`q_pred = q_norm * scale_test`), garantizando comparabilidad exacta frente a modelos sin escalar.
3. **Trazabilidad en metadata:** fórmula, columnas, unidades (`daily_decimal_volatility`) y suelo quedan registrados en el JSON de cada experimento para que el caché local nunca confunda configuraciones distintas.
4. **Cero fuga:** todas las columnas de `S01–S10` existen en `Gold52` con corte anterior a `09:30 ET` y sin valores ausentes en `2010–2023`.

---

## 5. Referencias

- **Implementación:** [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) (`SCALER_SPECS`, `calcular_factor_escala`, `aplicar_escala_target`, `revertir_escala_cuantiles`).
- **Bibliografía:**
  - Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1), 67–78.
  - Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50.
  - Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
