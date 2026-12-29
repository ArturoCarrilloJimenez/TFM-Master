# Escaladores Adaptativos del Target

> **Cómo leer este documento:** Aquí explicamos por qué un movimiento del 2 % en bolsa significa cosas completamente distintas en un día tranquilo y en una crisis, cómo «normalizar el objetivo ($y$)» resuelve ese problema para los modelos basados en árboles y cómo se construyen paso a paso nuestros escaladores `S00–S10`.

---

## 1. Intuición: medir olas con una regla flexible

Imagina que quieres predecir cuánto subirá o bajará la marea esta noche. En verano, con mar en calma, una ola de **1 metro** es un evento rarísimo. En medio de un temporal de invierno, una ola de **1 metro** es lo más normal del mundo, mientras que una ola excepcional mide **5 metros**.

En los mercados financieros ocurre exactamente lo mismo. A este fenómeno se le llama **heterocedasticidad condicional**: la «amplitud normal» de los movimientos del mercado (su **volatilidad**) cambia drásticamente según el momento:
- En un verano tranquilo (como 2019), un salto *overnight* de **−2,0 %** en Citigroup es un susto importante.
- En marzo de 2020 (pánico COVID-19), un salto *overnight* de **−2,0 %** era un día corriente y los sustos reales llegaban al **−8 % o −10 %**.

---

## 2. El problema que queremos resolver

Si entrenamos un modelo de árboles de decisión (como LightGBM o CatBoost) directamente sobre el retorno bruto $y$, aparecen dos problemas graves:

1. **Los árboles no saben extrapolar:** un árbol de decisión divide los datos en «cajones» (hojas) y predice un número basado en los valores que vio durante el entrenamiento. Si en 2010–2019 el banco casi nunca se movió más de un 3 %, cuando llega marzo de 2020 el árbol es incapaz de emitir un intervalo de ±8 %: se queda «corto» (subcobertura).
2. **Doble trabajo innecesario:** el modelo malgasta gran parte de sus divisiones intentando adivinar primero «cuán nervioso está el mercado hoy» en lugar de centrarse en la forma fina del riesgo (calendario, macroeconomía, prensa, documentos SEC).

### Diferencia crucial: escalar $X$ vs. escalar $y$

| Concepto | ¿Qué transforma? | ¿Para qué sirve? | ¿Se usa aquí? |
|---|---|---|---|
| **Escalar las features ($X$)** (ej. `StandardScaler`) | Las columnas de entrada. | Ayuda a algoritmos sensibles a magnitudes (redes neuronales, regresiones con $L_2$). A los árboles de decisión **no les afecta** porque solo miran el orden de los valores. | No es necesario para árboles. |
| **Escalar el target ($y$)** (escalado adaptativo) | La variable objetivo que queremos predecir, dividiéndola por la volatilidad esperada hoy ($s_{i,t}$). | Convierte retornos de días tranquilos y días de crisis en **múltiplos comparables de volatilidad** («cuántas veces su tamaño habitual se movió hoy la acción»). | **Sí — núcleo de esta metodología.** |

---

## 3. Fundamento teórico y transformación matemática

### 3.1. Normalización directa del target (para entrenar)

**1. Problema que resuelve:** expresar todos los retornos históricos en una misma escala relativa a la volatilidad vigente en cada día.

**2. Fórmula:**

$$s_{i,t} = \max(\tilde{s}_{i,t},\; \epsilon), \qquad z_{i,t} = \frac{y_{i,t}}{s_{i,t}}$$

**3. Definición de símbolos y operadores:**
- $i$: banco (uno de los 6 grandes bancos estadounidenses).
- $t$: fecha de sesión bursátil.
- $y_{i,t}$: retorno *overnight* real del banco $i$ el día $t$ (en formato decimal; por ejemplo, $-0{,}02$ equivale a $-2\,\%$).
- $\tilde{s}_{i,t}$: estimación causal de la volatilidad diaria del banco $i$ calculada **antes de las 09:30 ET** del día $t$.
- $\epsilon = 10^{-4}$ (`SCALE_FLOOR = 0.0001`, equivalente a 0,01 % o 1 punto básico): suelo numérico de seguridad.
- $\max(a, b)$: operador que devuelve el mayor de los dos números; evita dividir por cero o por números diminutos si algún indicador se acercase a cero.
- $s_{i,t}$: factor de escala final, siempre estrictamente positivo ($s_{i,t} \ge 0{,}0001$).
- $z_{i,t}$: **target normalizado** (cuántas «unidades de volatilidad» se movió el banco esa noche).

**4. Unidades:**
- $y_{i,t}$ y $s_{i,t}$ están ambos en **retorno diario decimal** (p. ej., `0.015` = 1,5 %).
- Al dividir dos cantidades con la misma unidad, $z_{i,t}$ es **adimensional** (un número puro, como $-1{,}2$ o $+0{,}8$).

**5. Cómo se interpreta $z_{i,t}$:**
- $z_{i,t} = +1{,}0$ significa «el banco subió exactamente una vez su volatilidad diaria esperada».
- $z_{i,t} = -2{,}0$ significa «el banco cayó el doble de lo habitual para el nivel de nerviosismo de hoy».
Ahora un $z = -1{,}5$ significa el mismo grado de sorpresa tanto en agosto de 2019 como en marzo de 2020.

### 3.2. Transformación inversa (para recuperar la predicción real)

**1. Problema que resuelve:** el modelo entrenado sobre $z$ nos devuelve predicciones adimensionales $(\hat{q}^{(z)}_{10}, \hat{q}^{(z)}_{90})$. Necesitamos devolverlas a retornos reales (porcentajes / puntos básicos) para tomar decisiones y evaluar el error.

**2. Fórmula:**

$$\hat{q}_{10,i,t} = s_{i,t} \cdot \hat{q}^{(z)}_{10,i,t}, \qquad \hat{q}_{90,i,t} = s_{i,t} \cdot \hat{q}^{(z)}_{90,i,t}$$

**3. Definición de símbolos:**
- $\hat{q}^{(z)}_{10,i,t}$ y $\hat{q}^{(z)}_{90,i,t}$: cuantiles del 10 % y del 90 % predichos por el modelo en el espacio normalizado $z$ (el acento circunflejo $\hat{\cdot}$ indica «valor predicho»).
- $\hat{q}_{10,i,t}$ y $\hat{q}_{90,i,t}$: predicciones finales en **retorno decimal original**.

**4. Base matemática (equivariancia escalar):** multiplicar una variable aleatoria por un número positivo conocido $s > 0$ multiplica exactamente sus cuantiles por $s$: $Q_\tau(s \cdot Z \mid X) = s \cdot Q_\tau(Z \mid X)$. Por tanto, esta transformación **no distorsiona la probabilidad** del 10 % / 90 % ni invierte el orden de los cuantiles.

**5. Ejemplo numérico ilustrativo (día tranquilo vs. día de crisis):**
> *Nota: ejemplo ficticio con fines didácticos.*

Supongamos que nuestro modelo aprende que, en condiciones habituales, el intervalo normalizado del 80 % es siempre $[\hat{q}^{(z)}_{10}, \hat{q}^{(z)}_{90}] = [-1{,}20,\; +1{,}20]$.

- **Escenario A — Día tranquilo (verano de 2019):** la volatilidad esperada hoy es $s = 0{,}010$ ($1{,}0\,\%$ diario).
  $$\hat{q}_{10} = 0{,}010 \times (-1{,}20) = -0{,}012 \text{ (}-1{,}2\,\%\text{)}, \qquad \hat{q}_{90} = 0{,}010 \times (+1{,}20) = +0{,}012 \text{ (}+1{,}2\,\%\text{)}$$
  El intervalo predicho es **$[-1{,}2\,\%,\; +1{,}2\,\%]$**.

- **Escenario B — Día de crisis (marzo de 2020):** la volatilidad esperada se dispara a $s = 0{,}050$ ($5{,}0\,\%$ diario).
  $$\hat{q}_{10} = 0{,}050 \times (-1{,}20) = -0{,}060 \text{ (}-6{,}0\,\%\text{)}, \qquad \hat{q}_{90} = 0{,}050 \times (+1{,}20) = +0{,}060 \text{ (}+6{,}0\,\%\text{)}$$
  El intervalo se ensancha automáticamente a **$[-6{,}0\,\%,\; +6{,}0\,\%]$**, ¡incluso si el árbol nunca vio un 6 % durante el entrenamiento!

**6. Aclaración clave sobre las features ($X$):** usar $s_{i,t}$ para escalar $y$ **no elimina ninguna columna de $X$**. El modelo sigue viendo las 51 variables predictoras completas (incluido el VIX, la volatilidad realizada, noticias y SEC) para afinar si hoy el intervalo normalizado debe ser $[-1{,}2, +1{,}2]$ o, por ejemplo, $[-1{,}8, +1{,}5]$ por un evento concreto.

---

## 4. ¿Qué significan los indicadores financieros que usamos?

Antes de ver el catálogo `S00–S10`, traduzcamos los tres ingredientes financieros fundamentales a lenguaje cotidiano:

1. **VIX (`vix_close_t1`) — El «termómetro del miedo» del mercado general:**
   - Es un índice calculado a partir de opciones sobre el S&P 500 (las 500 mayores empresas de EE. UU.). Refleja **cuánta volatilidad espera el mercado para los próximos 30 días** (*forward-looking*).
   - **¡Ojo con las unidades!** El VIX se publica en **porcentaje anualizado** (por ejemplo, `VIX = 20` significa 20 % al año). Para convertirlo a **volatilidad diaria decimal** (compatible con nuestro target de 1 día), dividimos entre $100$ (para pasar de % a decimal) y entre $\sqrt{252}$ (porque un año bursátil tiene ~252 días y la volatilidad crece con la raíz cuadrada del tiempo):
     $$\sigma^{\text{VIX}}_t = \frac{\text{vix\_close\_t1}_t}{100 \cdot \sqrt{252}}$$
   - *Ejemplo ilustrativo:* si ayer el VIX cerró en `20`, entonces $\sigma^{\text{VIX}} = 20 / (100 \times 15{,}8745) \approx 0{,}0126$ (**1,26 % diario**). Si el VIX sube a `60` en una crisis, $\sigma^{\text{VIX}} \approx 0{,}0378$ (**3,78 % diario**).

2. **KRE (`kre_rv_20d_t1`) — El pulso específico del sector bancario:**
   - `KRE` es un fondo cotizado (ETF) que agrupa bancos regionales de EE. UU. `kre_rv_20d_t1` es su **volatilidad realizada de los últimos 20 días** (desviación típica de sus retornos diarios recientes), ya expresada en volatilidad diaria decimal.
   - ¿Por qué importa? En crisis bancarias localizadas (como el colapso de Silicon Valley Bank en marzo de 2023), el mercado general (VIX) puede estar moderado mientras el sector bancario (KRE) se agita violentamente.

3. **Volatilidad Realizada del banco (`rv_5d`, `overnight_vol_20d`, `gk_vol_20d`, `Parkinson`) — El pulso propio de cada acción:**
   - **`rv_5d`:** cuánto se ha movido *este banco concreto* en los últimos 5 días (muy reactiva a noticias propias recientes).
   - **`overnight_vol_20d`:** volatilidad de los últimos 20 retornos *overnight* de ese banco.
   - **`gk_vol_20d` (Garman-Klass):** estimador de 20 días que aprovecha apertura, máximo, mínimo y cierre (OHLC) para medir volatilidad con menos ruido.
   - **Parkinson diario ($\sigma^{\text{Park}}_{i,t}$):** estima la volatilidad diaria a partir del rango máximo-mínimo de ayer (`range_1d_t1`):
     $$\sigma^{\text{Park}}_{i,t} = \frac{\text{range\_1d\_t1}_{i,t}}{\sqrt{4 \ln 2}}$$
     donde $\ln 2 \approx 0{,}6931$, así que $\sqrt{4 \ln 2} \approx 1{,}6651$. *Ejemplo ilustrativo:* si ayer JPMorgan tuvo un rango intradía del $3{,}33\,\%$ (`0.0333`), su volatilidad de Parkinson es $0{,}0333 / 1{,}6651 = 0{,}0200$ (**2,0 % diario**).
   - **VIX ajustado por Beta ($\sigma^{\text{VIX-banco}}_{i,t}$):** la **beta** (`beta_spx_60d`) mide cuánto suele moverse un banco cuando el S&P 500 se mueve un 1 % (una beta de 1,3 significa que el banco amplifica los movimientos del índice un 30 %). La acotamos con $\text{clip}(\cdot, 0{,}7, 2{,}5)$ para evitar multiplicadores extremos:
     $$\sigma^{\text{VIX-banco}}_{i,t} = \sigma^{\text{VIX}}_t \cdot \text{clip}(\text{beta\_spx\_60d}_{i,t},\; 0{,}7,\; 2{,}5)$$

---

## 5. Catálogo completo de escaladores (`S00–S10`)

Todos los escaladores combinan señales estrictamente PIT (disponibles antes de las 09:30 ET) en **volatilidad diaria decimal**:

| ID | Nombre | Fórmula de $\tilde{s}_{i,t}$ | Columnas `Gold52` | Qué intenta capturar |
|---|---|---|---|---|
| **S00** | Sin escalado | $1$ | Ninguna | Referencia en escala original (sin normalizar). |
| **S01** | Realizada corta | $\text{rv\_5d}$ | `rv_5d` | Reacción rápida del propio banco (5 días). |
| **S02** | Volatilidad *overnight* | $\text{overnight\_vol\_20d}$ | `overnight_vol_20d` | Dispersión histórica específica de la noche (20 días). |
| **S03** | Garman-Klass 20d | $\text{gk\_vol\_20d}$ | `gk_vol_20d` | Volatilidad intradía suavizada (20 días). |
| **S04** | VIX diario | $\sigma^{\text{VIX}}_t$ | `vix_close_t1` | Miedo anticipado del mercado global (*forward-looking*). |
| **S05** | Mezcla histórica | $0{,}5\,\text{rv\_5d} + 0{,}5\,\text{gk\_vol\_20d}$ | `rv_5d`, `gk_vol_20d` | Equilibrio entre reacción rápida y tendencia de 20 días. |
| **S06** | Implícita + realizada | $0{,}5\,\sigma^{\text{VIX}}_t + 0{,}5\,\text{rv\_5d}$ | `vix_close_t1`, `rv_5d` | Combina mercado global + banco individual. |
| **S07** | VIX por beta | $\sigma^{\text{VIX-banco}}_{i,t}$ | `vix_close_t1`, `beta_spx_60d` | Miedo global escalado a la sensibilidad de cada banco. |
| **S08** | Mezcla VIXb + rango | $0{,}5\,\sigma^{\text{VIX-banco}} + 0{,}3\,\sigma^{\text{Park}} + 0{,}2\,\text{rv\_5d}$ | `vix_close_t1`, `beta_spx_60d`, `range_1d_t1`, `rv_5d` | Híbrido con énfasis en rango del día anterior. |
| **S09** | Envolvente máximo | $\max(\sigma^{\text{VIX-banco}}_{i,t},\; \sigma^{\text{Park}}_{i,t})$ | `vix_close_t1`, `beta_spx_60d`, `range_1d_t1` | Regla defensiva: toma la mayor de las dos alarmas. |
| **S10** | **Tres capas (Sistémico + Sector + Banco)** | $\dfrac{\sigma^{\text{VIX}}_t + \text{kre\_rv\_20d\_t1}_t + \text{rv\_5d}_{i,t}}{3}$ | `vix_close_t1`, `kre_rv_20d_t1`, `rv_5d` | **Promedio equiponderado de riesgo global (VIX), bancario (KRE) e individual (rv\_5d).** |

### Cómo se construye `S10` con un ejemplo numérico ilustrativo

> *Nota: ejemplo ficticio con fines didácticos.*

Supongamos un día de tensión bancaria para Wells Fargo (`WFC`) justo antes de las 09:30 ET:
- El VIX cerró ayer en `28` → $\sigma^{\text{VIX}} = 28 / (100 \sqrt{252}) = 0{,}0176$ (**1,76 %**).
- La volatilidad del ETF bancario KRE (`kre_rv_20d_t1`) es `0.0250` (**2,50 %**).
- La volatilidad reciente de WFC (`rv_5d`) es `0.0324` (**3,24 %**).

Entonces el escalador `S10` vale:

$$s^{\text{S10}}_{\text{WFC},t} = \frac{0{,}0176 + 0{,}0250 + 0{,}0324}{3} = \frac{0{,}0750}{3} = 0{,}0250 \quad (2{,}50\,\% \text{ diario})$$

Si esa noche WFC cae un $-3{,}75\,\%$ ($y = -0{,}0375$), el target normalizado que ve el modelo es $z = -0{,}0375 / 0{,}0250 = -1{,}50$.

---

## 6. Aplicación y requisitos de reutilización en el TFM

1. **Verificación automática antes de entrenar:** [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) (`calcular_factor_escala`, `aplicar_escala_target`, `revertir_escala_cuantiles`) comprueba que no haya `NaN`, infinitos ni valores no positivos tras aplicar `SCALE_FLOOR = 1e-4`. Nunca imputa silenciosamente.
2. **Evaluación siempre en escala original:** las métricas finales (Winkler, Pinball, Cobertura) se calculan **siempre después de revertir el escalado**, para que un modelo con `S10` sea 100 % comparable con un modelo sin escalar (`S00`).
3. **Agnóstico al algoritmo:** funciona igual con LightGBM, CatBoost, XGBoost, Random Forest o modelos lineales/GAM. Los resultados experimentales concretos de cada algoritmo se documentan en `docs/modelos/`.

---

## 7. Limitaciones

- **Eventos discretos inesperados (*earnings*):** la volatilidad previa (`VIX`, `KRE`, `rv_5d`) refleja cómo estuvo el mercado hasta ayer, pero no sabe de antemano si hoy a las 07:00 ET un banco va a sorprender con un beneficio récord o una pérdida inesperada. Por eso el escalador por sí solo no resuelve completamente los días de *earnings*.
- **Sensibilidad a ruido en estimadores rápidos:** escaladores basados en una sola sesión (como `Parkinson` en `S09`) pueden reaccionar de forma exagerada a un único día anómalo.

---

## 8. Referencias

- **Implementación:** [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py) (`SCALER_SPECS`, `calcular_factor_escala`, `aplicar_escala_target`, `revertir_escala_cuantiles`).
- **Bibliografía:**
  - Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1), 67–78.
  - Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50.
  - Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
