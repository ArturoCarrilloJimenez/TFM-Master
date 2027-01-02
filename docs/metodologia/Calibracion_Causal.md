# Calibración Causal de Intervalos Predictivos

> **Cómo leer este documento:** Aquí explicamos qué significa que un intervalo predictivo esté mal calibrado, cómo funciona la calibración causal inspirada en *Conformalized Quantile Regression* (CQR) y cómo se calculan a mano las correcciones simétricas y asimétricas sin cometer fugas temporales.

---

## 1. Intuición: ajustar una báscula con el historial reciente

Imagina que un meteorólogo promete que «el 80 % de los días la temperatura máxima caerá dentro del rango que doy». Si al cabo de varios meses comprobamos que solo acierta el **71 %** de los días, su pronóstico está **mal calibrado** (es demasiado optimista: da rangos demasiado estrechos). Si acierta el **90 %** de los días, también está mal calibrado (es demasiado conservador: da rangos excesivamente anchos que pierden utilidad).

- **Cobertura nominal:** el porcentaje que *prometemos* cubrir. En nuestro TFM es siempre **80 %** (dejando un 10 % fuera por abajo y un 10 % fuera por arriba; en notación matemática, $1 - \alpha = 0{,}80$ con $\alpha = 0{,}20$).
- **Cobertura observada (empírica):** el porcentaje de días en los que el retorno real cayó efectivamente dentro de nuestro intervalo $[q_{10}, q_{90}]$.
- **Subcobertura:** cobertura observada $< 80\,\%$ (demasiados sustos fuera del intervalo).
- **Sobrecobertura:** cobertura observada $> 80\,\%$ (intervalos innecesariamente anchos).

---

## 2. El problema que queremos resolver

Incluso después de aplicar el escalador `S10` y optimizar hiperparámetros con Optuna, el mercado cambia de régimen a lo largo de los años. Un modelo entrenado hasta 2019 puede empezar 2020 con ligera subcobertura y terminar 2023 con ligera sobrecobertura.

La **calibración causal post-hoc** añade una capa ligera y rápida **después** de que el modelo base emita su intervalo $[q_{10}, q_{90}]$, ajustando ligeramente sus bordes hacia fuera (**ensanchar**) o hacia dentro (**estrechar**) según cómo se haya comportado el modelo en las sesiones recientes.

---

## 3. Fundamento teórico: ¿qué es un *score de no conformidad*?

Nos inspiramos en **CQR (*Conformalized Quantile Regression*, Romano, Patterson & Candès, 2019)**. La idea central es medir, para cada día pasado ya ocurrido, **cuánto se equivocó el intervalo**. A esa medida la llamamos ***score de no conformidad*** ($e$):

- Si el retorno real cayó **fuera** del intervalo, el score es **positivo** ($e > 0$): nos indica **cuánto nos faltó ensanchar** el intervalo para haberlo cubierto.
- Si el retorno real cayó **dentro** del intervalo, el score es **negativo o cero** ($e \le 0$): nos indica **cuánto margen nos sobró** hasta el borde más cercano (cuánto podríamos haberlo estrechado sin fallar).

### Por qué calibramos en el espacio normalizado `S10`

Si aplicáramos una corrección fija de, por ejemplo, $+0{,}30\,\%$ en espacio original, sería enorme en un verano tranquilo (donde el intervalo mide $1{,}5\,\%$) e insignificante en un crash (donde el intervalo mide $8\,\%$).

Al calcular el score y la corrección en el **espacio normalizado por `S10`** ($z = y / s$, $\tilde{q} = q / s$) y multiplicar después por la volatilidad de hoy $s_{i,t}$, una corrección de $+0{,}10$ unidades de volatilidad añade automáticamente **+0,10 %** en un día tranquilo ($s=1\,\%$) y **+0,50 %** en un día de crisis ($s=5\,\%$).

---

## 4. Formulación matemática y ejemplos numéricos paso a paso

### 4.1. Transformación al espacio normalizado y aplicación de la corrección

**1. Problema que resuelve:** pasar las predicciones del modelo base a unidades de volatilidad, aplicar el ajuste estimado $\hat{\delta}$ y devolver el intervalo calibrado a unidades originales de retorno.

**2. Fórmula:**

$$z_{i,t} = \frac{y_{i,t}}{s_{i,t}}, \qquad \tilde{q}_{10,i,t} = \frac{q_{10,i,t}}{s_{i,t}}, \qquad \tilde{q}_{90,i,t} = \frac{q_{90,i,t}}{s_{i,t}}$$

$$q^{\text{cal}}_{10,i,t} = \left(\tilde{q}_{10,i,t} - \hat{\delta}^{\text{low}}_t\right) \cdot s_{i,t}, \qquad q^{\text{cal}}_{90,i,t} = \left(\tilde{q}_{90,i,t} + \hat{\delta}^{\text{high}}_t\right) \cdot s_{i,t}$$

**3. Definición de símbolos:**
- $q_{10,i,t}, q_{90,i,t}$: cuantiles originales (sin calibrar) predichos por el modelo base para el banco $i$ el día $t$ (en retorno decimal).
- $s_{i,t} > 0$: factor de escala causal (`S10`, o $s_{i,t} = 1$ en el contraste en espacio original).
- $\tilde{q}_{10,i,t}, \tilde{q}_{90,i,t}$: cuantiles normalizados (adimensionales).
- $\hat{\delta}^{\text{low}}_t, \hat{\delta}^{\text{high}}_t \in \mathbb{R}$: correcciones calculadas con el historial pasado hasta el día $t-1$.
  - Si $\hat{\delta} > 0$: **ensancha** el intervalo (baja $q_{10}$ y sube $q_{90}$).
  - Si $\hat{\delta} < 0$: **estrecha** el intervalo (sube $q_{10}$ y baja $q_{90}$).
- $q^{\text{cal}}_{10,i,t}, q^{\text{cal}}_{90,i,t}$: intervalo calibrado final en **retorno decimal original**.

### 4.2. Variante 1 — Calibración móvil simétrica (`C01`)

**1. Problema que resuelve:** ajustar ambos extremos con la misma corrección $\hat{\delta}_t$ usando todos los datos recientes de forma conjunta (menor varianza estadística).

**2. Fórmula:**

$$e_{i,t'} = \max\!\left(\tilde{q}_{10,i,t'} - z_{i,t'},\; z_{i,t'} - \tilde{q}_{90,i,t'}\right)$$

$$\hat{\delta}_t = \text{Quantile}_{0{,}80}\!\left(\{e_{i,t'} : t' \in \mathcal{H}_t(W)\}\right), \qquad \hat{\delta}^{\text{low}}_t = \hat{\delta}^{\text{high}}_t = \hat{\delta}_t$$

**3. Definición de símbolos:**
- $t' \in \mathcal{H}_t(W)$: cada sesión pasada $t' < t$ perteneciente a la **ventana móvil** de las últimas $W$ sesiones (por ejemplo, $W = 120$ sesiones ≈ 6 meses bursátiles, o $W = 250$ ≈ 1 año).
- $\max(a, b)$: devuelve el mayor de los dos valores (la distancia firmada al borde más cercano o al borde violado).
- $\text{Quantile}_{0{,}80}(\cdot)$: el percentil 80 de todos los scores acumulados en la ventana (con 6 bancos y $W = 120$, hay $120 \times 6 = 720$ scores).

**4. Ejemplo numérico ilustrativo completo (antes y después de calibrar):**
> *Nota: ejemplo ficticio con fines didácticos.*

Supongamos que en un día pasado $t'$ con volatilidad $s = 0{,}020$ ($2\,\%$), el modelo predijo $[-2{,}0\,\%, +2{,}0\,\%]$, es decir, $\tilde{q}_{10} = -1{,}0$ y $\tilde{q}_{90} = +1{,}0$:
- **Caso A (el retorno se sale por abajo):** $y = -2{,}6\,\% \Rightarrow z = -1{,}30$.
  $$e = \max(-1{,}0 - (-1{,}30),\; -1{,}30 - 1{,}0) = \max(+0{,}30,\; -2{,}30) = +0{,}30$$
  (Score positivo: faltó ensanchar $0{,}30$ unidades de volatilidad).
- **Caso B (el retorno cae dentro):** $y = +1{,}4\,\% \Rightarrow z = +0{,}70$.
  $$e = \max(-1{,}0 - 0{,}70,\; 0{,}70 - 1{,}0) = \max(-1{,}70,\; -0{,}30) = -0{,}30$$
  (Score negativo: sobró un margen de $0{,}30$ unidades hasta el borde superior).

Ahora imaginemos que llega el día de hoy $t$. Calculamos el percentil 80 de los últimos $720$ scores pasados y obtenemos $\hat{\delta}_t = +0{,}15$ (porque recientemente hubo ligera subcobertura).
- Predicción original del modelo hoy para JPMorgan ($s_t = 0{,}020$): $[-2{,}00\,\%, +2{,}00\,\%]$ ($\tilde{q} = [-1{,}00, +1{,}00]$).
- **Intervalo calibrado:**
  $$q^{\text{cal}}_{10} = (-1{,}00 - 0{,}15) \times 0{,}020 = -0{,}0230 \text{ (}-2{,}30\,\%\text{)}$$
  $$q^{\text{cal}}_{90} = (+1{,}00 + 0{,}15) \times 0{,}020 = +0{,}0230 \text{ (}+2{,}30\,\%\text{)}$$
- Si en cambio el modelo hubiera venido **sobrecubriendo** (demasiados scores negativos), el percentil 80 habría salido negativo, por ejemplo $\hat{\delta}_t = -0{,}10$, y el intervalo se habría **estrechado** a $[-1{,}80\,\%, +1{,}80\,\%]$.

### 4.3. Variante 2 — Calibración móvil asimétrica (`C02`)

**1. Problema que resuelve:** si el modelo falla el 14 % de las veces por abajo y solo el 6 % por arriba, la simétrica ensancharía ambos lados por igual. La asimétrica calcula una corrección independiente para cada cola buscando exactamente un 10 % de fallos en cada extremo.

**2. Fórmula:**

$$e^{\text{low}}_{i,t'} = \tilde{q}_{10,i,t'} - z_{i,t'}, \qquad e^{\text{high}}_{i,t'} = z_{i,t'} - \tilde{q}_{90,i,t'}$$

$$\hat{\delta}^{\text{low}}_t = \text{Quantile}_{0{,}90}\!\left(\{e^{\text{low}}_{i,t'}\}\right), \qquad \hat{\delta}^{\text{high}}_t = \text{Quantile}_{0{,}90}\!\left(\{e^{\text{high}}_{i,t'}\}\right)$$

- **Compromiso (*trade-off*):** estima cuantiles más extremos (percentil 90 en lugar de 80), por lo que tiene mayor varianza cuando la ventana $W$ es corta (120 sesiones).

### 4.4. Variante 3 — Calibración condicionada al régimen (`C03`)

**1. Problema que resuelve:** separa los scores recientes en dos cubos usando únicamente `vix_close_t1` (disponible antes de las 09:30 ET): **régimen normal** ($\text{VIX} \le 25$) y **régimen de estrés** ($\text{VIX} > 25$).

**2. Fórmula con *fallback* y *shrinkage* conservador:**
Sea $n_{r,t}$ el número de sesiones pasadas dentro de la ventana $W$ que coinciden con el régimen de hoy $r_t$:
- Si $n_{r,t} < 30$ (muy pocos días de ese régimen), se usa la corrección global (*fallback*, $\lambda_t = 0$).
- Si $n_{r,t} \ge 30$, se mezclan la corrección del régimen ($\hat{\delta}^{\text{reg}}_t$) y la global ($\hat{\delta}^{\text{global}}_t$) mediante un peso estabilizador ($K = 60$):

$$\lambda_t = \frac{n_{r,t}}{n_{r,t} + 60}, \qquad \hat{\delta}_t = \lambda_t\,\hat{\delta}^{\text{reg}}_t + (1 - \lambda_t)\,\hat{\delta}^{\text{global}}_t$$

- **Ejemplo ilustrativo:** si llevamos $n_{r,t} = 40$ días de estrés en la ventana, $\lambda_t = 40 / (40 + 60) = 0{,}40$: damos un 40 % de peso al régimen de estrés y un 60 % al historial global para evitar correcciones bruscas por muestra pequeña.

---

## 5. Por qué la calibración debe ser causal, por qué ventanas móviles y qué es el *warm-up*

1. **Por qué ventanas móviles ($W = 120$ o $250$ sesiones):** el mercado cambia con el tiempo. Una ventana móvil olvida errores de hace 4 años y se adapta a la dinámica de los últimos 6–12 meses.
2. **Por qué estrictamente causal (día a día, los 6 bancos a la vez):** para calibrar hoy ($t$), solo podemos usar resultados de días anteriores ($t' < t$). Además, como los 6 bancos abren simultáneamente a las 09:30 ET, el resultado de JPMorgan hoy **no puede usarse** para calibrar a Citigroup hoy.

```mermaid
flowchart LR
    A["Día t (09:30 ET): leer q10, q90 de los 6 bancos"] --> B["Historial H(t): solo días pasados t' < t"]
    B --> C{"¿Hay al menos W días en H(t)?"}
    C -- "No (Warm-up)" --> D["Emitir predicción original sin tocar"]
    C -- "Sí" --> E["Calcular δ(t) y calibrar los 6 bancos a la vez"]
    D & E --> F["Solo después de conocer y(t), añadir los scores de t al historial"]
```

3. **¿Qué es el periodo de *warm-up* (calentamiento)?** Al principio de 2019 no tenemos predicciones OOF previas a 2019 en el historial. Durante las primeras $W$ sesiones (mientras se llena la memoria del calibrador), **no hacemos trampa** rellenándolo con datos futuros ni *in-sample*: simplemente emitimos las predicciones del modelo base sin modificar (`is_warmup = True`).
4. **Evaluación dual obligatoria:** siempre reportamos los resultados en dos tablas separadas:
   - **Periodo completo (2019–2023, N = 7.548):** incluye el tramo inicial sin calibrar.
   - **Periodo común post-warm-up (desde `2019-12-30`, N = 6.048):** compara todas las variantes sobre **exactamente las mismas fechas** una vez que incluso la ventana larga ($W=250$) está llena.
5. **Política ante cruces:** si una corrección negativa llegara a provocar $q^{\text{cal}}_{10} > q^{\text{cal}}_{90}$, el cruce **nunca se oculta ni se corrige en silencio**; queda registrado en los logs (`calib_log_*.parquet`) y penalizado en las métricas.

---

## 6. Limitaciones honestas

- **Sin garantía teórica automática de cobertura finita:** el teorema clásico de CQR asume que las observaciones son *intercambiables* (como sacar bolas de una urna). En bolsa existen rachas de volatilidad (dependencia temporal) y movimientos simultáneos de los 6 bancos (dependencia transversal). Por eso definimos este método como una **adaptación causal** validada empíricamente, no como una garantía matemática exacta.
- **Reacción con retardo ante shocks súbitos:** un calibrador móvil tarda varios días en notar un cambio brusco de régimen (como el inicio de una crisis).

---

## 7. Referencias

- **Implementación:** [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) (`aplicar_calibracion_causal`).
- **Verificación de cero fuga:** [`src/test/test_quantile_modules.py`](../../src/test/test_quantile_modules.py) (`test_causal_calibration_has_zero_same_day_or_future_leakage`).
- **Bibliografía:**
  - Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 1660–1672.
  - Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 3543–3553.
