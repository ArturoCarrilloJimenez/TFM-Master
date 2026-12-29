# Plantilla de Documentación de Modelo — `<NN>_<Nombre_Modelo>`

> **Uso de esta plantilla:** Copiar este archivo en `docs/modelos/<NN>_<Nombre_Modelo>.md` al completar la fase experimental de un nuevo algoritmo (`03_XGBoost.md`, `04_LightGBM_LSS.md`, `05_NGBoost.md`, `06_Quantile_Random_Forest.md`, `07_GJR_GARCH.md`, `08_Quantile_GAM.md`, etc.).
>
> **Reglas de consistencia:**
> 1. No duplicar fórmulas ni protocolos comunes; enlazar a [`docs/metodologia/`](../metodologia/Validacion_Temporal.md).
> 2. No inventar métricas ni proyectar resultados de experimentos no ejecutados.
> 3. Distinguir siempre: (a) modelos sin calibrar frente a modelos calibrados, (b) periodo completo frente a periodo post-warm-up, y (c) mejoras descriptivas frente a mejoras estadísticamente significativas vía bootstrap pareado.
> 4. Registrar cada decisión consolidada en [`docs/resultados/Registro_Decisiones.md`](../resultados/Registro_Decisiones.md) y actualizar [`docs/resultados/Comparativa_Modelos.md`](../resultados/Comparativa_Modelos.md).

---

## 1. Metadatos y Trazabilidad

| Campo | Valor |
|---|---|
| **Familia / Algoritmo** | `<Nombre del algoritmo y librería + versión>` |
| **Notebook principal** | `src/notebooks/modelos/<NN>_exp_<modelo>.ipynb` |
| **Dataset y hash SHA-256** | `Gold52` (`4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba`) |
| **Variables predictoras** | `51` (`FEATURES_HIBRIDO_PROD`; ver exclusión de `news_sent_date_only_t0` y `ticker`) |
| **Esquema temporal** | Walk-Forward expansivo 2019–2023 (N = 7.548; 1.258 sesiones × 6 bancos) — ver [`Validacion_Temporal.md`](../metodologia/Validacion_Temporal.md) |
| **Artefactos OOF / Métricas** | `data/experiments/oof_<id>_gold52.parquet`, `data/experiments/metrics_<id>_gold52.json` |
| **Artefactos Ensemble** | `data/experiments/ensemble/ensemble_oof_<id>_gold52.parquet` |
| **Estado** | `En desarrollo / Preliminar / Candidato consolidado` |

> **Nota metodológica obligatoria:** Los resultados OOF 2019–2023 constituyen **evidencia experimental de desarrollo** y **no** un test final independiente.

---

## 2. Fundamento Teórico del Algoritmo

- Mecanismo de predicción cuantílica o probabilística (p. ej., pérdida *pinball* independiente, multi-cuantil conjunto, distribución paramétrica GAMLSS/NGBoost, heterocedasticidad condicional GARCH, splines aditivos GAM).
- Propiedades estructurales relevantes para series financieras (tratamiento de no linealidades, colas pesadas, regularización nativa, riesgo de cruce de cuantiles, tratamiento de variables categóricas bajo restricciones PIT).
- Diferencias clave frente a los modelos ya evaluados (LightGBM, CatBoost, etc.).

---

## 3. Auditoría Previa y Configuración Base

- Disponibilidad y versión de la librería en `pyproject.toml` / `uv.lock`.
- Verificación de cumplimiento PIT y *Zero Leakage* (orden temporal, sin encoding categórico que utilice información futura ni del mismo día).
- Hiperparámetros iniciales de referencia y justificación conservadora (evitando trasladar mecánicamente parámetros de otras familias de modelos).
- Estimación del coste computacional.

---

## 4. Evolución Experimental

> Para cada fase ejecutada (arquitectura base, escalado adaptativo, ponderación si aplica, optimización de hiperparámetros, calibración causal), documentar sistemáticamente los 10 puntos siguientes:

### 4.X. Fase `<ID>` — `<Nombre de la Fase>`

1. **Hipótesis inicial:** `<Qué se espera mejorar y por qué>`.
2. **Fundamento metodológico:** Enlace al protocolo aplicable ([`Escaladores_Adaptativos.md`](../metodologia/Escaladores_Adaptativos.md), [`Optimizacion_Hiperparametros.md`](../metodologia/Optimizacion_Hiperparametros.md), [`Calibracion_Causal.md`](../metodologia/Calibracion_Causal.md)).
3. **Diseño experimental:** Variantes evaluadas, espacio de búsqueda o configuración exacta, presupuesto computacional y semilla.
4. **Configuraciones evaluadas:** Tabla de hiperparámetros / variantes.
5. **Resultados cuantitativos:** Tabla con Winkler (bps), Pinball q10/q90, Skill frente a `E00` y referencias pertinentes, Cobertura (%), Error de calibración (pp), Colas L/H (%), Anchuras (Mediana / P90), Excedencias L/H (bps), Cruces y Tiempos.
6. **Significancia estadística:** Resultados del bootstrap pareado por bloques ($L = 5, 10, 20$) preservando la dependencia transversal — ver [`Metricas_Evaluacion.md`](../metodologia/Metricas_Evaluacion.md).
7. **Decisiones adoptadas:** Configuración retenida y motivo cuantitativo.
8. **Alternativas descartadas y motivos:** Qué variantes se descartan y por qué.
9. **Limitaciones:** Restricciones observadas (p. ej., cobertura en *earnings*, sensibilidad a régimen, coste).
10. **Hallazgos transferibles a otros modelos:** Lecciones aplicables al resto del TFM o al futuro *ensemble*.

---

## 5. Desglose por Régimen, Año y Banco (Mejor Candidato)

Incluir tablas verificadas contra los JSON/Parquet locales para:
- **Regímenes:** Días normales, Días con evento, Earnings, `VIX > 25` (recordando que los regímenes solapados no son aditivos).
- **Evolución anual:** 2019, 2020, 2021, 2022, 2023.
- **Bancos:** `BAC`, `C`, `GS`, `JPM`, `MS`, `WFC`.
- **Periodo completo vs. post-warm-up** (si incluye calibración causal).

---

## 6. Diagnóstico de Complementariedad para Ensembles

Comparar las predicciones OOF del candidato principal frente a la referencia de LightGBM (`H01` sin calibrar y, cuando corresponda, `C01_120` calibrado):
- Correlación de pérdidas Winkler por observación y por fecha.
- Correlación de errores de cuantiles (`q10` y `q90`).
- Índice de Jaccard de incumplimientos de cobertura y discrepancias exclusivas.
- Porcentaje de observaciones y fechas en las que este modelo supera a la referencia.
- Complementariedad por banco y por régimen.

---

## 7. Arquitectura Final Provisional, Limitaciones y Conclusiones

- **Configuración seleccionada** (sin calibrar y, si aplica, calibrada).
- **Resumen de métricas finales** y posición frente a `E00`, `H01` y `C01_120`.
- **Limitaciones honestas** (earnings, dependencia temporal, evidencia OOF de desarrollo).
- **Próximos pasos recomendados.**
