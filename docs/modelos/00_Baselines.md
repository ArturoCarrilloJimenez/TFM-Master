# 00 — Baselines Empíricos (`E00`)

Este documento registra el modelo de referencia no paramétrico (`E00`) utilizado como **denominador canónico del *Skill Score*** y suelo mínimo de desempeño para todos los algoritmos evaluados en el TFM.

---

## 1. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Identificador de experimento** | `00_baseline_empirico_q10_q90_gold52` (`E00`) |
| **Notebook origen** | [`src/notebooks/modelos/01_exp_lightgbm.ipynb`](../../src/notebooks/modelos/01_exp_lightgbm.ipynb) (Secciones 1–6) |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`, 21.132 filas, 55 columnas) |
| **Protocolo temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos) — ver [`Validacion_Temporal.md`](../metodologia/Validacion_Temporal.md) |
| **Artefactos locales** | `data/experiments/oof_00_baseline_empirico_q10_q90_gold52.parquet`, `data/experiments/metrics_00_baseline_empirico_q10_q90_gold52.json` |
| **Estado** | **Congelado como referencia transversal** |

> **Advertencia de interpretación:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo** y no un test final independiente.

---

## 2. Fundamento Teórico y Formulación

El baseline empírico `E00` representa la hipótesis nula más sencilla y libre de *leakage* para la predicción de intervalos de retorno *overnight* $y_{i,t}$: asume que la distribución incondicional pasada de los retornos observados en la ventana de entrenamiento es suficiente para pronosticar los cuantiles futuros $\tau \in \{0.10, 0.90\}$.

Para cada fold anual externo $k \in \{2019, 2020, 2021, 2022, 2023\}$ con ventana de entrenamiento expansiva $\mathcal{T}_k = \{t : \text{año}(t) < k\}$:

$$
\hat{q}_{0.10}^{(E00)} = Q_{0.10}\!\left(\{y_{i,s} : s \in \mathcal{T}_k\}\right), \qquad
\hat{q}_{0.90}^{(E00)} = Q_{0.90}\!\left(\{y_{i,s} : s \in \mathcal{T}_k\}\right)
$$

### Propiedades estructurales

- **Homocedasticidad intra-fold:** Emite el mismo intervalo constante para todos los bancos y sesiones dentro del año de test $k$.
- **Cero dependencia de features:** No utiliza información de volatilidad realizada, VIX, calendario macro, noticias ni filings SEC.
- **Cero cruces garantizado:** Por monotonicidad de los cuantiles empíricos, $\hat{q}_{0.10}^{(E00)} \le \hat{q}_{0.90}^{(E00)}$ siempre se cumple.
- **Función científica:** Cualquier modelo supervisado que no supere a `E00` de forma estadísticamente significativa en Winkler Score (bootstrap temporal pareado) no justifica su complejidad.

---

## 3. Resultados Cuantitativos Verificados (OOF 2019–2023, N = 7.548)

### 3.1. Métricas globales

Las definiciones exactas de todas las métricas se encuentran en [`Metricas_Evaluacion.md`](../metodologia/Metricas_Evaluacion.md).

| Métrica | Valor `E00` | Objetivo / Interpretación |
|---|---:|---|
| **Winkler Score ($\alpha = 0.20$)** | **508,24 bps** | Denominador de referencia del Skill Score (0,00 %) |
| **Pinball Loss q10** | 25,68 bps | Asimetría ligeramente mayor en cola izquierda |
| **Pinball Loss q90** | 25,15 bps | Cola derecha |
| **Cobertura global (80 % nominal)** | **75,09 %** | Subcobertura de **−4,91 pp** |
| **Incumplimiento cola inferior ($y < q_{10}$)** | 12,57 % | Objetivo: 10,00 % |
| **Incumplimiento cola superior ($y > q_{90}$)** | 12,33 % | Objetivo: 10,00 % |
| **Anchura mediana** | 2,26 % | Intervalo estático estrecho por historial previo tranquilo |
| **Anchura P90** | 2,33 % | Prácticamente constante (solo cambia entre folds anuales) |
| **Excedencia media inferior** | 118,44 bps | Severidad elevada cuando hay saltos negativos |
| **Excedencia media superior** | 111,72 bps | Severidad elevada en rebotes |
| **Cruces de cuantiles** | 0 (0,00 %) | Sin intervalos invertidos |

### 3.2. Desglose por régimen de mercado

> Los regímenes no son mutuamente excluyentes (p. ej., un día de *earnings* puede coincidir con `VIX > 25`), por lo que sus recuentos y pérdidas no son aditivos.

| Régimen | Winkler (bps) | Cobertura (%) | Diagnóstico |
|---|---:|---:|---|
| **Días normales** | 325,20 | 84,14 % | Sobrecobertura (+4,14 pp): el intervalo estático es demasiado ancho en calma |
| **Días con evento** | 777,01 | 61,81 % | Subcobertura severa (−18,19 pp) por incapacidad de reaccionar al riesgo |
| **Earnings** | 1.497,71 | 29,27 % | Colapso de cobertura (−50,73 pp): casi 7 de cada 10 *earnings* rompen el intervalo |
| **VIX > 25** | 1.012,93 | 52,37 % | Subcobertura de −27,63 pp durante estrés sistémico |

### 3.3. Desglose anual

| Año | Winkler (bps) | Cobertura (%) | Contexto financiero |
|---|---:|---:|---|
| **2019** | 311,98 | 83,33 % | Volatilidad moderada; sobrecobertura leve |
| **2020** | 1.073,42 | 54,81 % | Shock COVID-19; el historial 2010–2019 no anticipa la explosión de varianza |
| **2021** | 359,54 | 79,83 % | El historial ya incluye 2020; cobertura cercana al 80 % |
| **2022** | 465,29 | 70,12 % | Ciclo agresivo de subida de tipos de la Fed |
| **2023** | 327,15 | 87,53 % | Calma relativa tras crisis SVB; sobrecobertura (+7,53 pp) por inercia de 2020–2022 |

### 3.4. Desglose por banco

| Banco | Winkler (bps) | Cobertura (%) |
|---|---:|---:|
| **`BAC`** | 535,68 | 72,58 % |
| **`C`** | 554,01 | 73,69 % |
| **`GS`** | 444,89 | 78,14 % |
| **`JPM`** | 471,90 | 78,54 % |
| **`MS`** | 516,06 | 73,77 % |
| **`WFC`** | 526,94 | 73,85 % |

---

## 4. Diagnóstico y Rol Metodológico

1. **Evidencia directa de heterocedasticidad condicional:** `E00` sobre-cubre en años tranquilos (2019: 83,33 %; 2023: 87,53 %) y colapsa en crisis (2020: 54,81 %; `VIX > 25`: 52,37 %). Su anchura P90 (2,33 %) es casi idéntica a su mediana (2,26 %), lo que demuestra que un intervalo estático es estructuralmente inadecuado para retornos bancarios *overnight*.
2. **Asimetría transversal entre bancos:** `JPM` (471,90 bps) y `GS` (444,89 bps) presentan menor volatilidad *overnight* relativa que `C` (554,01 bps), `BAC` (535,68 bps) y `WFC` (526,94 bps).
3. **Referencia obligatoria:** Todo algoritmo posterior (`01_LightGBM`, `02_CatBoost`, etc.) reporta su **Skill Score** exactamente frente a `E00 = 508,24 bps` sobre el mismo conjunto de 7.548 observaciones OOF.
