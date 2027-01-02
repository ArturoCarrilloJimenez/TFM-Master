# Métricas de Evaluación, Inferencia Estadística y Protocolo de Ensembles

> **Cómo leer este documento:** Aquí definimos, en lenguaje claro y con ejemplos calculables a mano, **todas** las métricas que utilizamos para juzgar nuestros modelos de intervalos predictivos, así como las pruebas estadísticas que nos dicen si una mejora es real o simple azar.

> **Nota rápida sobre unidades financieras:**
> - **Retorno decimal:** `0.01` equivale a un **1 %**.
> - **Puntos básicos (bps):** 1 punto básico es la centésima parte de un 1 % ($0{,}01\,\% = 0{,}0001$ en decimal). Por tanto, para pasar de retorno decimal a **bps** multiplicamos por **10.000** (ej.: `0.015` = `1,5 %` = `150 bps`).

---

## 1. Métricas de calidad predictiva

### 1.1. Pinball Loss (pérdida cuantílica)

- **¿Qué mide?** Lo bien que acierta un cuantil individual ($q_{10}$ o $q_{90}$). A diferencia del error absoluto (MAE), penaliza de forma **asimétrica** según si el valor real queda por encima o por debajo del cuantil predicho.
- **Fórmula matemática:**

$$\rho_{\tau}(y_i - q_{\tau,i}) = \begin{cases} \tau\,(y_i - q_{\tau,i}), & \text{si } y_i \ge q_{\tau,i}, \\ (1 - \tau)\,(q_{\tau,i} - y_i), & \text{si } y_i < q_{\tau,i}. \end{cases}$$

- **Definición de símbolos:**
  - $i$: índice de observación (un banco en un día).
  - $y_i$: retorno *overnight* real observado (decimal).
  - $q_{\tau,i}$: predicción del modelo para el cuantil $\tau$ ($\tau = 0{,}10$ para $q_{10}$; $\tau = 0{,}90$ para $q_{90}$).
  - $\rho_\tau(\cdot)$: función de pérdida *pinball* (siempre $\ge 0$).
- **Unidades y dirección:** promedio muestral multiplicado por $10.000$ → **bps** (reportamos `pinball_q10_bps`, `pinball_q90_bps` y su media $\overline{\text{PB}}$). **Cuanto más bajo, mejor.**
- **Ejemplo numérico ilustrativo (a mano):**
  > *Ejemplo ficticio.* Supongamos $q_{10} = -2{,}0\,\%$ (`-0.020`) para Bank of America:
  - Si el retorno real es $y = -3{,}0\,\%$ (`-0.030`, **cae por debajo** de $q_{10}$, o sea $y < q_{10}$):
    $$\rho_{0{,}10} = (1 - 0{,}10) \times (-0{,}020 - (-0{,}030)) = 0{,}90 \times 0{,}010 = 0{,}0090 = \mathbf{90\text{ bps}}$$
    *(Penalización fuerte: 9 veces mayor por romper el límite inferior).*
  - Si el retorno real es $y = -1{,}0\,\%$ (`-0.010`, **queda por encima** de $q_{10}$, o sea $y \ge q_{10}$):
    $$\rho_{0{,}10} = 0{,}10 \times (-0{,}010 - (-0{,}020)) = 0{,}10 \times 0{,}010 = 0{,}0010 = \mathbf{10\text{ bps}}$$
- **Por qué la usamos y limitaciones:** es exactamente la pérdida que minimizan LightGBM y CatBoost al entrenar cada cola por separado. Limitación: evalúa cada cola aislada y no muestra directamente la anchura del intervalo.

---

### 1.2. Winkler Interval Score (nuestra métrica principal)

- **¿Qué mide?** Combina en un **único número** las dos cualidades que queremos de un buen intervalo $[L_i, U_i] = [q_{10,i}, q_{90,i}]$:
  1. Que sea lo más **estrecho** posible (*sharpness*).
  2. Que **cubra** el retorno real el 80 % de las veces, castigando duramente cuando se queda fuera.
- **Fórmula matemática (para cobertura nominal $1 - \alpha = 0{,}80$, es decir $\alpha = 0{,}20$ y $2/\alpha = 10$):**

$$W_i = (U_i - L_i) + \frac{2}{\alpha}\max(L_i - y_i,\, 0) + \frac{2}{\alpha}\max(y_i - U_i,\, 0)$$

- **Definición de símbolos:**
  - $L_i = q_{10,i}$: límite inferior (*Lower*).
  - $U_i = q_{90,i}$: límite superior (*Upper*).
  - $(U_i - L_i)$: anchura del intervalo.
  - $\max(L_i - y_i, 0)$: cuánto se salió el retorno por **abajo** (vale 0 si no se salió).
  - $\max(y_i - U_i, 0)$: cuánto se salió el retorno por **arriba** (vale 0 si no se salió).
  - $2/\alpha = 2 / 0{,}20 = 10$: factor de castigo por cada unidad que el retorno se sale del intervalo.
- **Unidades y dirección:** media muestral $\overline{W} = \frac{1}{N}\sum_{i=1}^N W_i$ multiplicada por $10.000$ → **bps**. **Cuanto más bajo, mejor.**
- **Identidad matemática clave:** cuando no existen cruces ($L_i \le U_i$ en todas las filas), se cumple exactamente $\overline{W}_{80} = 20 \cdot \overline{\text{PB}}(q_{10}, q_{90})$.
- **Ejemplo numérico ilustrativo (a mano):**
  > *Ejemplo ficticio.* Intervalo predicho para JPMorgan: $[-1{,}5\,\%, +1{,}5\,\%]$ (anchura = $3{,}0\,\% = 300\text{ bps}$).
  - **Caso 1 (acierto dentro):** $y = +0{,}8\,\%$. No hay exceso. $W_i = 300 + 0 + 0 = \mathbf{300\text{ bps}}$.
  - **Caso 2 (fallo fuera):** $y = -2{,}2\,\%$ (se sale $0{,}7\,\% = 70\text{ bps}$ por debajo de $-1{,}5\,\%$).
    $$W_i = 300 + 10 \times 70 + 0 = 300 + 700 = \mathbf{1.000\text{ bps}}$$
- **Por qué la usamos y limitaciones:** es una *regla de puntuación estrictamente propia* (no se puede engañar ensanchando ni estrechando artificialmente). Limitación: al promediar anchura y castigo, dos modelos pueden tener un Winkler parecido pero distinta cobertura; por eso **siempre** se lee junto con Coverage y Anchura.

---

### 1.3. Winkler Skill Score

- **¿Qué mide?** El porcentaje de mejora de un modelo frente a una referencia (normalmente el baseline empírico `E00`) evaluados sobre **exactamente las mismas filas**.
- **Fórmula matemática:**

$$\text{Skill}_W = 100 \cdot \left(1 - \frac{\overline{W}_{\text{modelo}}}{\overline{W}_{\text{referencia}}}\right)$$

- **Unidades y dirección:** porcentaje (**%**). **Positivo = mejora** (más alto, mejor); `0 %` = empate; negativo = empeora respecto a la referencia.
- **Ejemplo con cifras reales del TFM:** `E00` tiene $\overline{W} = 508{,}24\text{ bps}$ y nuestro LightGBM `H01` tiene $\overline{W} = 431{,}59\text{ bps}$:
  $$\text{Skill}_W = 100 \times \left(1 - \frac{431{,}59}{508{,}24}\right) = 100 \times (1 - 0{,}84919) = \mathbf{+15{,}08\,\%}$$
- **Limitación:** depende totalmente de lo buena o mala que sea la referencia elegida; por eso en el TFM reportamos Skill tanto frente a `E00` como frente a `E03` y `S10`.

---

## 2. Calibración, colas, anchura, severidad y cruces

Antes de la tabla, una nota sobre el **operador indicador** $\mathbb{I}(\text{condición})$: simplemente vale **`1`** si la condición se cumple y **`0`** si no se cumple. Por tanto, $\frac{1}{N}\sum_{i=1}^N \mathbb{I}(\dots)$ es exactamente la **proporción de veces** que ocurre la condición.

| Métrica | ¿Qué mide? | Fórmula | Unidades | ¿Mejor alto o bajo? | Limitación principal |
|---|---|---|---|---|---|
| **Coverage 80 %** | % de observaciones donde el retorno real cae dentro del intervalo (bordes incluidos). | $100 \cdot \frac{1}{N}\sum_{i=1}^N \mathbb{I}(L_i \le y_i \le U_i)$ | % | **Cercano a 80 %** (franja orientativa 78–82 %). | Un intervalo gigantesco logra 100 % pero es inútil. |
| **Calibration Error** | Desviación con signo respecto al objetivo del 80 %. | $\text{Coverage} - 80$ | pp (puntos porcentuales) | **Cercano a 0 pp** (`−` = subcobertura, `+` = sobrecobertura). | Puede promediar a 0 compensando subcobertura en crisis con sobrecobertura en calma. |
| **Tail Low / Tail High** | % de veces que el retorno se escapa estrictamente por abajo ($y < L$) o por arriba ($y > U$). | $100 \cdot \frac{1}{N}\sum \mathbb{I}(y_i < L_i)$ y $\mathbb{I}(y_i > U_i)$ | % (y conteo $n$) | **Cercano a 10 % en cada cola** (equilibrio simétrico). | No mide cuán grave fue cada escape. |
| **Width Median / Mean** | Anchura típica (mediana o media) del intervalo. | $\text{Mediana}\big((U_i - L_i)\cdot 100\big)$ | % de retorno | **Más bajo es mejor**, *solo si* la cobertura está bien calibrada. | Un modelo muy estrecho suele tener subcobertura grave. |
| **Width P90** | Anchura en el 10 % de los días más tensos (percentil 90 de las anchuras). | $P_{90}\big((U_i - L_i)\cdot 100\big)$ | % de retorno | Informativo: debe crecer en crisis respecto a la mediana. | No dice por sí solo si ese ensanchamiento bastó. |
| **Mean Lower / Upper Exceedance** | Gravedad media de los fallos **solo cuando ocurren** (cuánto se salió el retorno). | $\text{Media}(L_i - y_i \mid y_i < L_i) \times 10.000$ | bps | **Más bajo es mejor** (`N/D` si no hay fallos). | No es *Expected Shortfall*; al bajar el número de fallos puede subir la media de los pocos extremos restantes. |
| **Quantile Crossing** | % y número de filas donde el límite inferior supera al superior ($L_i > U_i$). | $100 \cdot \frac{1}{N}\sum \mathbb{I}(L_i > U_i)$ | % (y $n$) | **Debe ser 0 %** (intervalo inválido). | — |

**Ejemplo ilustrativo de *Mean Exceedance*:** si un modelo falla solo en 2 sesiones y se sale $40\text{ bps}$ en una y $80\text{ bps}$ en otra, su excedencia media es $(40 + 80)/2 = \mathbf{60\text{ bps}}$.

**Regla estricta ante cruces en nuestro código (`src/shared/quantile_eval.py`):** si algún grupo presenta al menos un cruce ($L_i > U_i$), `winkler_bps` y las anchuras principales devuelven `N/D` (`NaN`) y el modelo queda excluido del ranking hasta investigar la causa. Jamás ordenamos $(L_i, U_i)$ en silencio.

---

## 3. Inferencia estadística: ¿mejora real o simple suerte?

### 3.1. Bootstrap temporal pareado por bloques móviles

- **Intuición:** si un modelo saca `435 bps` y otro `439 bps` en 5 años, ¿es el primero realmente mejor o tuvo suerte en un par de semanas? No podemos usar un *t-test* clásico porque (1) los 6 bancos se mueven juntos el mismo día y (2) los días de crisis vienen agrupados en rachas.
- **Cómo funciona paso a paso (*Moving Block Bootstrap*, Künsch, 1989):**
  1. Para cada fecha $t \in \{1, \dots, T\}$, promediamos el Winkler de los 6 bancos en ambos modelos ($W_{m,t}$ y $W_{b,t}$) y calculamos la diferencia diaria pareada $d_t = W_{m,t} - W_{b,t}$ (en bps). Así **los 6 bancos viajan siempre juntos** en cada fecha.
  2. En lugar de sortear días sueltos, sorteamos con reemplazo **bloques de $L$ días consecutivos** (preservando las rachas de volatilidad) hasta reconstruir una serie de longitud $T$.
  3. Repetimos este sorteo **$B = 2.000$ veces** con semilla fija `42`, obteniendo 2.000 diferencias medias simuladas $\bar{d}^{(1)}, \dots, \bar{d}^{(2000)}$.
  4. Usamos $L = 10$ sesiones (~2 semanas bursátiles) como longitud principal y comprobamos sensibilidad con **$L = 5$** (1 semana) y **$L = 20$** (~1 mes).
- **Intervalo de confianza (IC 95 %) y significancia estadística:**
  Tomamos el percentil 2,5 % y el percentil 97,5 % de esas 2.000 réplicas: $[P_{2{,}5}, P_{97{,}5}]$.
  - **Mejora estadísticamente significativa al 95 %:** todo el intervalo está por debajo de cero (ej.: $[-13{,}2,\; -1{,}7]$ bps → el cero queda fuera).
  - **Diferencia descriptiva (NO significativa):** el intervalo cruza el cero (ej.: $[-12{,}4,\; +5{,}9]$ bps → no podemos descartar que la diferencia sea azar).
  - **Empeoramiento significativo:** todo el intervalo está por encima de cero (ej.: $[+1{,}6,\; +11{,}6]$ bps).

### 3.2. Pruebas de calibración por banco: Kupiec y Christoffersen

Se calculan **por separado para cada banco** (nunca mezclando los 6 bancos como si fueran independientes). Sea $v_t \in \{0, 1\}$ la secuencia diaria que vale `1` si el banco rompió el intervalo el día $t$ y `0` si quedó dentro:

1. **Test de Kupiec (1995) — Cobertura incondicional:** comprueba si la tasa observada de fallos $\hat{p} = x / T$ es estadísticamente compatible con el objetivo nominal $p_0 = 0{,}20$ ($20\,\%$ de fallos = $80\,\%$ de cobertura):
   $$LR_{uc} = -2 \ln\!\left(\frac{(1 - p_0)^{T-x}\,p_0^x}{(1 - \hat{p})^{T-x}\,\hat{p}^x}\right) \sim \chi^2_1$$
   *(Un p-value $> 0{,}05$ indica que no hay evidencia para rechazar que la cobertura real sea del 80 %).*
2. **Test de Christoffersen (1998) — Independencia serial:** comprueba si los fallos ocurren de forma aislada o si se **agrupan en rachas** (si fallar hoy aumenta la probabilidad de fallar mañana). Usa la tabla de transiciones $n_{ij}$ (veces que al estado $i \in \{0,1\}$ le sigue el estado $j \in \{0,1\}$), con $\pi_0 = n_{01}/(n_{00}+n_{01})$, $\pi_1 = n_{11}/(n_{10}+n_{11})$ y $\hat{\pi} = (n_{01}+n_{11})/N_t$:
   $$LR_{ind} = -2 \ln\!\left(\frac{(1 - \hat{\pi})^{n_{00}+n_{10}}\,\hat{\pi}^{n_{01}+n_{11}}}{(1 - \pi_0)^{n_{00}}\,\pi_0^{n_{01}}\,(1 - \pi_1)^{n_{10}}\,\pi_1^{n_{11}}}\right) \sim \chi^2_1$$
3. **Christoffersen Conditional Coverage:** suma ambos estadísticos $LR_{cc} = LR_{uc} + LR_{ind} \sim \chi^2_2$ para exigir simultáneamente cobertura correcta **y** ausencia de rachas de fallos. Los p-values muy pequeños ($< 10^{-3}$) se muestran en notación científica.

---

## 4. Segmentación diagnóstica obligatoria

Un buen promedio global puede ocultar fallos graves en días críticos. Por eso todo modelo se desglosa con su recuento $N$ explícito por:
- **Global (`2019–2023`)**, **por año (`2019`–`2023`)** y **por banco (`BAC`, `C`, `GS`, `JPM`, `MS`, `WFC`)**.
- **Días con Evento** (al menos una alerta: *earnings* hoy `sec_8k_is_earnings_today == 1`, sentimiento 8-K no nulo, sorpresa IPC `cpi_core_accel_z_t0` no nula, empleo `days_to_next_nfp == 0`, reunión Fed `days_since_last_fomc == 1` o estrés `vix_close_t1 > 25`) frente a **Días normales** (sin evento).
- **Earnings (`Item 2.02`)** y **Alta Volatilidad (`VIX > 25`)**. *(Recordatorio: estos regímenes se solapan y no son aditivos).*

---

## 5. Protocolo común para futuros *Ensembles*

Cuando combinemos varias familias de modelos (LightGBM, CatBoost, XGBoost, probabilísticos, econometría), aplicaremos cinco reglas estrictas:
1. **Esquema único de guardado:** `exportar_oof_ensemble` ([`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py)) guarda cada modelo en `data/experiments/ensemble/ensemble_oof_<id>.parquet` con fecha, ticker, fold, familia, `y_true`, cuantiles originales (`q10_raw`, `q90_raw`), calibrados (`q10_cal`, `q90_cal`), factor de escala, `is_warmup` y banderas de régimen.
2. **Alineación exacta:** verificación automática de claves, folds y `y_true` idénticos (`validar_oof_compatibles`).
3. **Pesos estrictamente causales:** los pesos del *ensemble* se elegirán solo con validación interna pasada, nunca mirando el OOF evaluado.
4. **Diagnóstico previo de complementariedad:** correlación de Winkler (por observación y fecha), correlación de errores de cuantiles, índice de Jaccard de incumplimientos y victorias por banco/régimen.
5. **Comparación justa:** separar siempre modelos sin calibrar de calibrados y exigir evidencia en el bootstrap pareado ($L = 5, 10, 20$).

---

## 6. Referencias

- **Implementación:** [`src/shared/quantile_eval.py`](../../src/shared/quantile_eval.py), [`src/shared/quantile_pipeline.py`](../../src/shared/quantile_pipeline.py).
- **Bibliografía:**
  - Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
  - Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378.
  - Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50.
  - Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241.
  - Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
  - Winkler, R. L. (1972). A decision-theoretic approach to interval estimation. *JASA*, 67(337), 187–191.
