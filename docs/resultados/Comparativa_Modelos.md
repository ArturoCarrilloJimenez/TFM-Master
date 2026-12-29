# Comparativa Transversal de Modelos (OOF 2019–2023)

> **Cómo leer esta comparativa sin caer en trampas:** Este documento reúne en un solo lugar todos los modelos evaluados hasta la fecha sobre exactamente el mismo examen (`Gold52`, 51 variables, 7.548 observaciones OOF de 2019–2023). Para juzgar los resultados con rigor ante un tribunal, recuerda tres reglas:
> 1. **Nunca juzgues solo por Winkler ni solo por Cobertura:** un buen modelo necesita Winkler bajo **y** Cobertura cercana al 80 % con ambas colas equilibradas (~10 % / ~10 %).
> 2. **Compara peras con peras:** separamos los modelos **sin calibrar** (Tabla 1.1) de los modelos **calibrados** (Tabla 1.2), y para los calibrados distinguimos siempre el periodo completo del periodo **post-warm-up**.
> 3. **Distingue mejora real de azar:** una diferencia de pocos bps solo es estadísticamente significativa si su intervalo de confianza al 95 % en el bootstrap pareado (Tabla 2) **no cruza el cero**.

- Fórmulas y significados detallados: [`docs/metodologia/Metricas_Evaluacion.md`](../metodologia/Metricas_Evaluacion.md)
- Detalle por algoritmo: [`00_Baselines.md`](../modelos/00_Baselines.md), [`01_LightGBM.md`](../modelos/01_LightGBM.md), [`02_CatBoost.md`](../modelos/02_CatBoost.md)
- Registro de decisiones: [`Registro_Decisiones.md`](./Registro_Decisiones.md)

> **Advertencia metodológica:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo**, no un test final independiente.

---

## 1. Tabla Maestra Comparativa — Periodo Completo (2019–2023, N = 7.548)

Todos los modelos listados presentan **0 cruces de cuantiles**.

### 1.1. Modelos sin calibrar (comparación directa entre arquitecturas base)

| Modelo | Familia | Escalador | HPO | Winkler (bps) | Skill vs `E00` | Cobertura (%) | Error Cal. (pp) | Colas L / H (%) | Anchura Med / P90 (%) | Exc. L / H (bps) | Train (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E00` | Empírico | Ninguno | No | 508,24 | 0,00 % | 75,09 % | −4,91 | 12,57 / 12,33 | 2,26 / 2,33 | 118,44 / 111,72 | — |
| `E03` | LightGBM Q | Ninguno | Base | 458,04 | +9,88 % | 70,99 % | −9,01 | 15,36 / 13,66 | 1,96 / 3,23 | 87,68 / 80,22 | 7,76 |
| `CB03` | CatBoost MQ | Ninguno | Base | 454,84 | +10,51 % | 74,35 % | −5,65 | — | — | — | 11,43 |
| `CB00` | CatBoost Q | Ninguno | Base | 449,69 | +11,52 % | 73,93 % | −6,07 | — | — | — | 16,28 |
| `CB02` | CatBoost MQ | `S10` | Base | 440,19 | +13,39 % | 75,95 % | −4,05 | — | — | — | 11,20 |
| `P00` (`S10`) | LightGBM Q | `S10` | Base | 438,90 | +13,64 % | 73,17 % | −6,83 | 14,27 / 12,56 | 2,13 / 3,90 | 79,53 / 69,75 | 7,76 |
| `CB01` | CatBoost Q | `S10` | Base | 435,30 | +14,35 % | 75,62 % | −4,38 | 12,59 / 11,79 | 2,11 / 3,88 | 80,79 / 70,74 | 16,01 |
| **`H01`** | **LightGBM Q** | **`S10`** | **Optuna** | **431,59** | **+15,08 %** | **78,46 %** | **−1,54** | **11,06 / 10,48** | **2,24 / 4,17** | **82,03 / 69,34** | **2,69** |

### 1.2. Modelos con calibración causal (incluye warm-up en periodo completo)

| Modelo | Base | Calibrador | Winkler Full (bps) | Skill Full vs `E00` | Cov. Full (%) | Winkler Post-WU (N=6.048) | Cov. Post-WU (%) | Coste Calib. (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`C01_120`** | **`H01` (LGBM)** | **Simétrico `S10`, W=120** | **429,32** | **+15,53 %** | **80,06 %** | **465,71** *(vs H01: 468,41)* | **80,54 %** *(vs H01: 79,33 %)* | **0,49** |

> **Interpretación clave:** La diferencia de Winkler de `C01_120` frente a `H01` (−2,70 bps post-warm-up, IC95 $L=10$ $[-12{,}4, +5{,}9]$) es **descriptiva y no estadísticamente significativa**; su valor principal es mantener la cobertura estable cerca del 80 % en todos los años y durante `VIX > 25` (80,25 % post-warm-up).

---

## 2. Resumen de Significancia Estadística (Bootstrap Pareado, $L=10$)

Todas las pruebas mantienen juntos a los 6 bancos en cada sesión y se han contrastado con sensibilidad en $L=5$ y $L=20$:

| Comparación | $\Delta$ Winkler (bps) | IC95 ($L=10$, bps) | ¿Significativo (95 %)? | Qué significa en práctica |
|---|---:|---:|:---:|---|
| `E03` vs `E00` | −50,20 | Skill $[+6{,}88, +12{,}46]$ % | **Sí** | LightGBM supera ampliamente al baseline empírico. |
| `S10` vs `E03` | −19,13 | $[-40{,}3, -4{,}7]$ | **Sí** | El escalado adaptativo híbrido aporta una gran mejora real. |
| `H01` vs `S10` | −7,31 | $[-13{,}2, -1{,}7]$ | **Sí** | La regularización estructural (`max_depth=2, num_leaves=3`) mejora de forma robusta. |
| `H02` vs `H01` | −0,30 | $[-2{,}8, +1{,}8]$ | No | Ampliar el espacio Optuna no compensa +58 % de coste ni la inestabilidad. |
| `C01_120` vs `H01` *(Post-WU)* | −2,70 | $[-12{,}4, +5{,}9]$ | No *(en Winkler)* | Su beneficio real está en la estabilidad temporal de la cobertura. |
| `CB01` vs `E03` | −22,73 | $[-46{,}4, -7{,}0]$ | **Sí** | CatBoost + `S10` (sin Optuna) bate claramente a LightGBM base. |
| `CB01` vs `P00` | −3,60 | $[-9{,}4, +1{,}1]$ | No | Ventaja descriptiva de CatBoost sobre LightGBM + `S10` sin optimizar. |
| `CB01` vs `H01` | +3,71 | $[-1{,}6, +9{,}4]$ | No | CatBoost sin Optuna ya empata estadísticamente con LightGBM optimizado. |

---

## 3. Síntesis de Hallazgos Transversales (para defender el proyecto)

1. **`S10` funciona en varias familias de modelos:** reduce el Winkler en **−19,13 bps** en LightGBM (`E03 → S10`), **−14,39 bps** en CatBoost `Quantile` (`CB00 → CB01`) y **−14,65 bps** en CatBoost `MultiQuantile` (`CB03 → CB02`).
2. **Complementariedad `LightGBM (H01)` + `CatBoost (CB01)`:** correlación de pérdidas $r = 0{,}982$ (obs.) / $0{,}985$ (fecha) e índice de Jaccard de fallos de `0,832`. `CB01` gana en el **68,0 %** de las observaciones (días normales, *earnings*, 2021, 2023, `GS` y `MS`), mientras `H01` protege mejor en extremos de estrés. Ambos están exportados en `data/experiments/ensemble/`.
3. **Reto común pendiente (*Earnings*):** ningún algoritmo ni calibrador genérico alcanza aún el 80 % de cobertura en días de resultados trimestrales (`E00`: 29,27 %; `H01`: 60,98 %; `CB02`: 62,60 %).

---

## 4. Hoja de Ruta de Modelos Pendientes

Los siguientes modelos se documentarán y añadirán a esta tabla únicamente tras ejecutarse y verificarse bajo el mismo contrato `Gold52` y Walk-Forward 2019–2023:

- `02_CatBoost` (Fase 2): Optuna anidado + Calibración causal sobre `CB01`.
- `03_XGBoost`: XGBoost Quantile Regression (`reg:quantileerror`).
- `04_LightGBM_LSS`: Modelado distribucional paramétrico (localización, escala y forma).
- `05_NGBoost`: *Natural Gradient Boosting* probabilístico.
- `06_Quantile_Random_Forest`: Bosques aleatorios cuantílicos.
- `07_GJR_GARCH`: Referencia econométrica de volatilidad asimétrica.
- `08_Quantile_GAM`: Modelos aditivos generalizados cuantílicos.
- `Feature_Selection.md`, `Ensemble.md` y `Validacion_Final.md` en `docs/resultados/`.
