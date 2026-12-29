# Calibración Causal de Intervalos Predictivos

## 1. Fundamento matemático y relación con CQR

Incluso con modelos cuantílicos bien regularizados y escalados, la cobertura empírica fuera de muestra puede desviarse del objetivo nominal $(1 - \alpha) = 80\,\%$ debido a cambios de régimen, deriva de volatilidad o sesgo residual en colas. La **calibración causal post-hoc** adapta los principios de *Conformalized Quantile Regression* (**CQR**, *Romano, Patterson & Candès, 2019*) a un contexto estrictamente secuencial de series temporales financieras.

Sea $[q_{10,i,t},\, q_{90,i,t}]$ el intervalo emitido por el modelo base para el banco $i$ en la sesión $t$, y sea $s_{i,t} > 0$ un factor de escala causal (por defecto `S10`, o $s_{i,t} = 1$ en el espacio original). Trabajando en el espacio transformado:

$$z_{i,t} = \frac{y_{i,t}}{s_{i,t}}, \qquad \tilde{q}_{10,i,t} = \frac{q_{10,i,t}}{s_{i,t}}, \qquad \tilde{q}_{90,i,t} = \frac{q_{90,i,t}}{s_{i,t}},$$

el calibrador estima correcciones $\hat{\delta}^{\text{low}}_t, \hat{\delta}^{\text{high}}_t \in \mathbb{R}$ (pudiendo ser **positivas para ensanchar** o **negativas para estrechar**) a partir de los scores de no conformidad estrictamente pasados, y emite el intervalo calibrado en escala original:

$$q^{\text{cal}}_{10,i,t} = \left(\tilde{q}_{10,i,t} - \hat{\delta}^{\text{low}}_t\right) \cdot s_{i,t}, \qquad q^{\text{cal}}_{90,i,t} = \left(\tilde{q}_{90,i,t} + \hat{\delta}^{\text{high}}_t\right) \cdot s_{i,t}.$$

> **Advertencia teórica:** la garantía clásica de cobertura finita de CQR requiere intercambiabilidad (*exchangeability*) de las observaciones. En un panel bancario con **dependencia serial** (agrupamiento de volatilidad) y **dependencia transversal** (shocks comunes entre los seis bancos), dicha garantía finita no puede asumirse automáticamente; estas variantes son **adaptaciones causales** cuya eficacia debe validarse empíricamente.

---

## 2. Variantes metodológicas

### 2.1 Calibración móvil simétrica (C01)

Define un único score de no conformidad por observación en el historial móvil $\mathcal{H}_t(W)$ de las últimas $W$ sesiones pasadas ($t' < t$):

$$e_{i,t'} = \max\!\left(\tilde{q}_{10,i,t'} - z_{i,t'},\; z_{i,t'} - \tilde{q}_{90,i,t'}\right).$$

- $e_{i,t'} > 0$ cuando el retorno cae fuera del intervalo (distancia de incumplimiento).
- $e_{i,t'} \le 0$ cuando el retorno cae dentro (margen sobrante hasta el borde más cercano).

La corrección única es el cuantil empírico al nivel $1 - \alpha = 0{,}80$ sobre todos los pares banco-sesión de $\mathcal{H}_t(W)$:

$$\hat{\delta}_t = \text{Quantile}_{0{,}80}\!\left(\{e_{i,t'} : t' \in \mathcal{H}_t(W)\}\right), \qquad \hat{\delta}^{\text{low}}_t = \hat{\delta}^{\text{high}}_t = \hat{\delta}_t.$$

### 2.2 Calibración móvil asimétrica (C02)

Separa los scores de la cola inferior y la cola superior para controlar independientemente cada tasa nominal del 10 %:

$$e^{\text{low}}_{i,t'} = \tilde{q}_{10,i,t'} - z_{i,t'}, \qquad e^{\text{high}}_{i,t'} = z_{i,t'} - \tilde{q}_{90,i,t'},$$

$$\hat{\delta}^{\text{low}}_t = \text{Quantile}_{0{,}90}\!\left(\{e^{\text{low}}_{i,t'}\}\right), \qquad \hat{\delta}^{\text{high}}_t = \text{Quantile}_{0{,}90}\!\left(\{e^{\text{high}}_{i,t'}\}\right).$$

### 2.3 Calibración asimétrica condicionada al régimen (C03)

Clasifica cada sesión según una variable disponible antes del cutoff (`vix_close_t1`): régimen normal ($\text{VIX} \le 25$) frente a régimen de estrés ($\text{VIX} > 25$). Sea $n_{r,t}$ el número de sesiones pasadas en $\mathcal{H}_t(W)$ que pertenecen al mismo régimen $r_t$ que la sesión $t$:

- **Regla de fallback:** si $n_{r,t} < n_{\min}$ (fijado en $n_{\min} = 30$ sesiones), se aplica la corrección global $\hat{\delta}^{\text{global}}_t$ ($\lambda_t = 0$).
- **Shrinkage conservador prefijado:** si $n_{r,t} \ge n_{\min}$, se combina la corrección específica del régimen $\hat{\delta}^{\text{reg}}_t$ con la global mediante peso lineal estabilizador ($K = 60$ sesiones):

$$\lambda_t = \frac{n_{r,t}}{n_{r,t} + K}, \qquad \hat{\delta}_t = \lambda_t\,\hat{\delta}^{\text{reg}}_t + (1 - \lambda_t)\,\hat{\delta}^{\text{global}}_t.$$

---

## 3. Espacio de calibración: normalizado vs. original

- **Espacio normalizado (`s10_normalized`, enfoque principal):** al aplicar $\hat{\delta}_t$ en unidades de volatilidad estandarizada y multiplicar luego por $s_{i,t}$, la corrección se adapta automáticamente a la volatilidad vigente del día $t$ (mayor ajuste en bps durante estrés, menor en calma).
- **Espacio original (`original`, contraste):** aplica una corrección aditiva constante en unidades de retorno bruto, útil como referencia para comprobar si la normalización aporta ventaja real.

---

## 4. Protocolo causal obligatorio, warm-up y cruces

Para cada sesión $t$ en orden cronológico estricto:

1. Recuperar las predicciones OOF originales del modelo base para los 6 bancos en la fecha $t$.
2. Construir el historial $\mathcal{H}_t(W)$ exclusivamente con sesiones $t' < t$ cuyos retornos ya fueron observados antes de las `09:30 ET` de $t$.
3. Si $|\mathcal{H}_t| < W$ (**periodo de warm-up explícito**), emitir las predicciones originales sin modificar (`is_warmup = True`). Nunca se rellena el warm-up con residuos *in-sample* ni con información futura.
4. Emitir los intervalos calibrados de los 6 bancos simultáneamente (ningún resultado de un banco en fecha $t$ se usa para calibrar otro banco en la misma fecha $t$).
5. Solo después de emitir las predicciones de $t$, incorporar los scores observados de $t$ al historial móvil.

- **Evaluación dual obligatoria:** reportar métricas tanto sobre el **periodo completo** como sobre el **periodo común post-warm-up** (donde todas las ventanas $W$ operan con historial completo sobre las mismas fechas).
- **Continuidad entre folds anuales:** el historial móvil atraviesa el reentrenamiento anual del modelo base, por lo que deben monitorizarse la evolución temporal de las correcciones y las frecuencias de ensanchamiento, estrechamiento y *fallback*.
- **Política de cruces:** si una corrección negativa provoca $q^{\text{cal}}_{10} > q^{\text{cal}}_{90}$, el cruce **nunca se corrige silenciosamente**; se registra y penaliza según el contrato de [Metricas_Evaluacion.md](./Metricas_Evaluacion.md).

---

## 5. Referencias

- **Implementación:** [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) (`aplicar_calibracion_causal`).
- **Tests de cero fuga:** [`src/test/test_quantile_modules.py`](../../src/test/test_quantile_modules.py) (`test_causal_calibration_has_zero_same_day_or_future_leakage`).
- **Bibliografía:**
  - Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 1660–1672.
  - Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 3543–3553.
