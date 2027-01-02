# 00 — Baselines Empíricos (`E00`)

> **Cómo leer este documento:** Antes de entrenar algoritmos complejos de Machine Learning, todo proyecto riguroso necesita un **punto de partida sencillo** (*baseline*). Aquí explicamos qué es nuestro baseline empírico `E00`, cómo se calcula a mano y qué nos enseñan sus resultados reales sobre la dificultad del problema financiero.

---

## 1. Intuición: ¿por qué necesitamos un *baseline*?

Imagina que construyes un modelo de Machine Learning y obtienes un Winkler Score de `458 bps`. ¿Eso es bueno o es malo? Por sí solo, ese número no dice nada. Necesitamos compararlo con la estrategia más simple, barata y honesta posible que **no usa Machine Learning ni variables explicativas**: mirar simplemente cómo se movieron las acciones en el pasado y repetir ese mismo rango para el futuro.

Ese es nuestro baseline **`E00`**. Sirve para dos cosas fundamentales:
1. **Prueba de cordura:** cualquier modelo de Machine Learning que no supere de forma estadísticamente significativa a `E00` no justifica su existencia.
2. **Denominador del *Skill Score*:** todas las mejoras porcentuales del TFM se miden respecto a `E00 = 508,24 bps` (ver [`Metricas_Evaluacion.md`](../metodologia/Metricas_Evaluacion.md)).

---

## 2. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Identificador de experimento** | `00_baseline_empirico_q10_q90_gold52` (`E00`) |
| **Notebook origen** | [`src/notebooks/modelos/01_exp_lightgbm.ipynb`](../../src/notebooks/modelos/01_exp_lightgbm.ipynb) (Secciones 1–6) |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`, 21.132 filas, 55 cols) |
| **Protocolo temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos) — ver [`Validacion_Temporal.md`](../metodologia/Validacion_Temporal.md) |
| **Artefactos locales** | `data/experiments/oof_00_baseline_empirico_q10_q90_gold52.parquet`, `data/experiments/metrics_00_baseline_empirico_q10_q90_gold52.json` |
| **Estado** | **Congelado como referencia transversal** |

> **Advertencia metodológica:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo** y no un test final independiente.

---

## 3. Cómo funciona `E00` (Fundamento y formulación matemática)

### 3.1. Qué es un cuantil empírico

Si ordenas de menor a mayor todos los retornos *overnight* históricos que ocurrieron entre 2010 y 2018:
- El **cuantil 10 % ($Q_{0{,}10}$)** es el valor que deja exactamente al **10 % de las peores noches** por debajo de él.
- El **cuantil 90 % ($Q_{0{,}90}$)** es el valor que deja al **90 % de las noches** por debajo (y al **10 % de las mejores subidas** por encima).

Entre ambos valores queda encerrado el **80 % central** de la historia pasada.

### 3.2. Formulación matemática

**1. Problema que resuelve:** construir un intervalo predictivo del 80 % sin usar ninguna variable explicativa $X$ ni ningún modelo supervisado, respetando estrictamente el orden temporal.

**2. Fórmula:**

$$\hat{q}_{0{,}10}^{(E00)} = Q_{0{,}10}\!\left(\{y_{i,s} : s \in \mathcal{T}_k\}\right), \qquad \hat{q}_{0{,}90}^{(E00)} = Q_{0{,}90}\!\left(\{y_{i,s} : s \in \mathcal{T}_k\}\right)$$

**3. Definición de símbolos:**
- $k \in \{2019, 2020, 2021, 2022, 2023\}$: año del *fold* externo que estamos prediciendo.
- $\mathcal{T}_k$: conjunto de todas las sesiones pasadas anteriores al año $k$ (por ejemplo, para $k=2019$, todos los días desde `2010-01-04` hasta `2018-12-31`).
- $y_{i,s}$: retorno *overnight* observado del banco $i$ en la sesión pasada $s$.
- $Q_{0{,}10}(\cdot)$ y $Q_{0{,}90}(\cdot)$: percentiles empíricos 10 % y 90 % calculados sobre ese historial.
- $\hat{q}_{0{,}10}^{(E00)}, \hat{q}_{0{,}90}^{(E00)}$: límites inferior y superior emitidos para **todos los bancos y todos los días** del año $k$.

**4. Unidades:** retorno decimal (p. ej., `-0.0113` = `−1,13 %`).

**5. Interpretación:** `E00` predice un **intervalo plano y constante** durante todo el año $k$: no distingue un lunes tranquilo de un día de *earnings* ni de un desplome del mercado.

**6. Ejemplo numérico ilustrativo:**
> *Nota: ejemplo ficticio con fines didácticos.*

Si en una lista simplificada de 10 retornos históricos ordenados tenemos `[-3,0%, -2,1%, -1,2%, -0,5%, 0,0%, +0,3%, +0,6%, +1,0%, +1,8%, +2,9%]`, el 10 % más bajo se sitúa cerca de `−2,1 %` y el 90 % cerca de `+1,8 %`. El baseline emitiría $[-2{,}1\,\%, +1{,}8\,\%]$ para todas las sesiones del año siguiente.

**7. Propiedad garantizada:** al calcularse sobre los mismos datos ordenados, siempre se cumple $\hat{q}_{0{,}10}^{(E00)} \le \hat{q}_{0{,}90}^{(E00)}$ (**0 cruces de cuantiles** garantizados).

---

## 4. Resultados Cuantitativos Verificados (OOF 2019–2023, N = 7.548)

### 4.1. Métricas globales

| Métrica | Valor real `E00` | Cómo se interpreta |
|---|---:|---|
| **Winkler Score ($\alpha = 0{,}20$)** | **508,24 bps** | Suelo de referencia (Skill = 0,00 %). |
| **Pinball Loss q10 / q90** | 25,68 / 25,15 bps | Pérdida ligeramente mayor en la cola de caídas. |
| **Cobertura global (objetivo 80 %)** | **75,09 %** | **Subcobertura de −4,91 pp**: se rompe ~25 % de las veces en lugar del 20 %. |
| **Incumplimiento cola inferior / superior** | 12,57 % / 12,33 % | Ambas colas superan el 10 % nominal. |
| **Anchura mediana / P90** | 2,26 % / 2,33 % | **Casi idénticas:** demuestra que el intervalo no se adapta a las crisis. |
| **Excedencia media inferior / superior** | 118,44 / 111,72 bps | Cuando el intervalo se rompe, el susto medio supera el 1,1 % adicional. |
| **Cruces de cuantiles** | 0 (0,00 %) | Sin intervalos invertidos. |

### 4.2. Desglose por régimen de mercado

> *Recordatorio:* los regímenes se solapan (un día de *earnings* puede coincidir con `VIX > 25`), por lo que no son sumables.

| Régimen | Winkler (bps) | Cobertura (%) | Lectura práctica |
|---|---:|---:|---|
| **Días normales** | 325,20 | 84,14 % | **Sobrecobertura (+4,14 pp):** en días tranquilos el intervalo fijo es demasiado ancho. |
| **Días con evento** | 777,01 | 61,81 % | **Subcobertura grave (−18,19 pp):** ignora eventos conocidos antes de abrir. |
| **Earnings** | 1.497,71 | 29,27 % | **Colapso total (−50,73 pp):** más de 7 de cada 10 *earnings* rompen el intervalo. |
| **VIX > 25** | 1.012,93 | 52,37 % | **Subcobertura de −27,63 pp:** falla casi la mitad de los días de estrés. |

### 4.3. Desglose anual y por banco

| Año | Winkler (bps) | Cobertura (%) | Qué ocurrió en el mercado |
|---|---:|---:|---|
| **2019** | 311,98 | 83,33 % | Año relativamente tranquilo → sobrecobertura. |
| **2020** | 1.073,42 | 54,81 % | **Shock COVID-19:** el historial 2010–2019 era tranquilo y el intervalo fijo colapsa. |
| **2021** | 359,54 | 79,83 % | El historial ya absorbió 2020 → cobertura casi en el objetivo por inercia. |
| **2022** | 465,29 | 70,12 % | Subidas agresivas de tipos de interés de la Fed → subcobertura. |
| **2023** | 327,15 | 87,53 % | Calma relativa tras la crisis de SVB → fuerte sobrecobertura (+7,53 pp). |

| Banco | `BAC` | `C` | `GS` | `JPM` | `MS` | `WFC` |
|---|---:|---:|---:|---:|---:|---:|
| **Winkler (bps)** | 535,68 | 554,01 | 444,89 | 471,90 | 516,06 | 526,94 |
| **Cobertura (%)** | 72,58 % | 73,69 % | 78,14 % | 78,54 % | 73,77 % | 73,85 % |

---

## 5. Qué nos enseña `E00` para el resto del TFM

1. **Prueba directa de que la volatilidad cambia con el tiempo:** un intervalo estático es simultáneamente *demasiado ancho* en 2019 y 2023 y *peligrosamente estrecho* en 2020 y durante `VIX > 25`. Esto justifica directamente el uso de modelos condicionales y [Escaladores Adaptativos](../metodologia/Escaladores_Adaptativos.md).
2. **Los bancos no son todos igual de volátiles:** `GS` (444,89 bps) y `JPM` (471,90 bps) se mueven menos por la noche que `C` (554,01 bps), `BAC` (535,68 bps) y `WFC` (526,94 bps).
3. **Los días de *earnings* son el mayor reto:** con 1.497,71 bps y solo 29,27 % de cobertura, anticipar los saltos de resultados trimestrales es el punto más exigente del problema.
