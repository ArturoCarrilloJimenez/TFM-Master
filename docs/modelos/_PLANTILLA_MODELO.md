# Plantilla de Documentación de Modelo — `<NN>_<Nombre_Modelo>`

> **Uso de esta plantilla:** Copiar este archivo en `docs/modelos/<NN>_<Nombre_Modelo>.md` al finalizar la fase experimental de un nuevo algoritmo (`03_XGBoost.md`, `04_LightGBM_LSS.md`, `05_NGBoost.md`, `06_Quantile_Random_Forest.md`, `07_GJR_GARCH.md`, `08_Quantile_GAM.md`, etc.).
>
> **Reglas pedagógicas y de rigor:**
> 1. Seguir el orden progresivo: **Intuición → Problema → Fundamento teórico → Formulación matemática (con los 7 elementos: intuición, fórmula, símbolos, unidades, interpretación, ejemplo ilustrativo y aplicación en el TFM) → Resultados reales → Limitaciones**.
> 2. No duplicar fórmulas ni protocolos comunes; enlazar a [`docs/metodologia/`](../metodologia/Validacion_Temporal.md).
> 3. Etiquetar explícitamente los ejemplos numéricos ficticios como *ilustrativos* para no confundirlos con resultados experimentales.
> 4. Distinguir siempre: (a) modelos sin calibrar vs. calibrados, (b) periodo completo vs. post-warm-up, y (c) mejoras descriptivas vs. estadísticamente significativas vía bootstrap pareado.
> 5. Actualizar [`docs/resultados/Registro_Decisiones.md`](../resultados/Registro_Decisiones.md) y [`docs/resultados/Comparativa_Modelos.md`](../resultados/Comparativa_Modelos.md).

---

## 1. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Familia / Algoritmo** | `<Nombre del algoritmo, librería y versión>` |
| **Notebook principal** | `src/notebooks/modelos/<NN>_exp_<modelo>.ipynb` |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`) |
| **Variables predictoras** | `51` (`FEATURES_HIBRIDO_PROD`; sin `news_sent_date_only_t0` ni `ticker`) |
| **Esquema temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos) — ver [`Validacion_Temporal.md`](../metodologia/Validacion_Temporal.md) |
| **Artefactos OOF / Métricas** | `data/experiments/oof_<id>_gold52.parquet`, `data/experiments/metrics_<id>_gold52.json` |
| **Artefactos Ensemble** | `data/experiments/ensemble/ensemble_oof_<id>_gold52.parquet` |
| **Estado** | `En desarrollo / Preliminar / Candidato consolidado` |

> **Nota metodológica obligatoria:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo** y **no** un test final independiente.

---

## 2. Cómo funciona el algoritmo desde sus fundamentos

Explicar sin asumir conocimientos previos especializados:
- **Intuición y analogía:** qué idea central usa este algoritmo para aprender patrones.
- **Arquitectura interna:** piezas básicas del modelo (árboles, distribuciones paramétricas, ecuaciones de varianza, splines, etc.) y cómo estima los cuantiles `q10` y `q90`.
- **Diferencias clave frente a los modelos ya evaluados** (LightGBM, CatBoost, etc.).
- **Explicación individual de cada hiperparámetro relevante:** tabla o lista que responda para cada hiperparámetro *qué controla*, *qué ocurre si es demasiado alto o bajo* y *por qué se evaluó en el TFM*.

---

## 3. Auditoría Previa y Configuración Base

- Disponibilidad en `pyproject.toml` / `uv.lock`.
- Verificación de cumplimiento PIT y *Zero Leakage* (orden temporal, sin encoding categórico que filtre el mismo día o el futuro).
- Justificación conservadora de la configuración inicial (sin copiar mecánicamente hiperparámetros de otra familia de modelos).
- Estimación del coste computacional.

---

## 4. Evolución Experimental

> Para cada fase ejecutada (arquitectura base, escalado adaptativo, ponderación si aplica, optimización con Optuna, calibración causal), documentar los 10 puntos:

### 4.X. Fase `<ID>` — `<Nombre de la Fase>`

1. **Intuición e hipótesis inicial:** qué problema concreto busca resolver esta fase.
2. **Fundamento metodológico:** enlace al protocolo en `docs/metodologia/`.
3. **Diseño experimental:** variantes, espacio de búsqueda, presupuesto y semilla.
4. **Configuraciones evaluadas:** tabla clara de hiperparámetros / variantes.
5. **Resultados cuantitativos reales:** tabla con Winkler (bps), Pinball q10/q90, Skill frente a `E00` y referencias pertinentes, Cobertura (%), Error de calibración (pp), Colas L/H (%), Anchuras (Mediana / P90), Excedencias L/H (bps), Cruces y Tiempos.
6. **Significancia estadística:** bootstrap pareado por bloques ($L = 5, 10, 20$) — ver [`Metricas_Evaluacion.md`](../metodologia/Metricas_Evaluacion.md).
7. **Decisiones adoptadas:** qué se conserva y por qué.
8. **Alternativas descartadas y motivos.**
9. **Limitaciones observadas.**
10. **Hallazgos transferibles a otros modelos o al *ensemble*.**

---

## 5. Desglose por Régimen, Año y Banco (Mejor Candidato)

Tablas verificadas contra los JSON/Parquet locales:
- **Regímenes:** Días normales, Días con evento, Earnings, `VIX > 25` *(no aditivos por solapamiento)*.
- **Evolución anual:** 2019–2023.
- **Bancos:** `BAC`, `C`, `GS`, `JPM`, `MS`, `WFC`.
- **Periodo completo vs. post-warm-up** (si incluye calibración causal).

---

## 6. Diagnóstico de Complementariedad para Ensembles

Comparar el mejor candidato frente a LightGBM (`H01` sin calibrar y `C01_120` calibrado si corresponde), explicando en lenguaje claro qué significa cada indicador:
- Correlación de pérdidas Winkler (por observación y por fecha).
- Correlación de errores de cuantiles (`q10`, `q90`).
- Índice de Jaccard de incumplimientos y fallos exclusivos de cada modelo.
- Porcentaje de observaciones/fechas ganadas y fortalezas por banco/régimen.

---

## 7. Arquitectura Final Provisional, Limitaciones y Conclusiones

- Resumen de configuración seleccionada y métricas finales.
- Limitaciones honestas (earnings, evidencia OOF de desarrollo).
- Próximos pasos recomendados.
