# Optimización de Hiperparámetros

## 1. Diferencia entre parámetros e hiperparámetros

En aprendizaje automático supervisado conviene distinguir dos niveles de ajuste:

- **Parámetros del modelo ($\theta$):** son estimados automáticamente durante el entrenamiento (`fit`) minimizando la función de pérdida empírica sobre los datos de entrenamiento (por ejemplo, umbrales de corte y valores en las hojas de un árbol de decisión, o pesos de una regresión lineal).
- **Hiperparámetros ($\lambda \in \Lambda$):** definen la arquitectura, la capacidad y la regularización del estimador **antes** del entrenamiento (profundidad máxima, número de hojas, mínimo de observaciones por hoja, tasas de aprendizaje, penalizaciones $L_1/L_2$ o fracciones de submuestreo). No pueden optimizarse sobre la pérdida de entrenamiento porque elegirían invariablemente la máxima complejidad y sobreajustarían el ruido.

---

## 2. Fundamentos matemáticos de la optimización

La optimización de hiperparámetros (HPO) se formula como un problema de **optimización de caja negra** (*black-box optimization*) sobre un espacio mixto $\Lambda$ (continuo, discreto y categórico):

$$\lambda^* = \arg\min_{\lambda \in \Lambda} \; \mathcal{L}_{\text{val}}\!\left(\mathcal{A}(\mathcal{D}_{\text{train}};\, \lambda),\; \mathcal{D}_{\text{val}}\right),$$

donde $\mathcal{A}(\mathcal{D}_{\text{train}};\, \lambda)$ es el modelo ajustado con hiperparámetros $\lambda$ y $\mathcal{L}_{\text{val}}$ es la pérdida fuera de muestra evaluada en validación. En regresión cuantílica financiera, $\mathcal{L}_{\text{val}}$ es no diferenciable respecto a $\lambda$, costosa de evaluar y ruidosa entre regímenes de mercado.

---

## 3. Comparativa de estrategias: Grid Search, Random Search y Optimización Bayesiana

| Método | Mecánica | Ventajas | Limitaciones | Uso en este TFM |
|---|---|---|---|---|
| **Grid Search** | Evalúa exhaustivamente un producto cartesiano discreto de valores prefijados. | Determinista, fácil de auditar y visualizar en 1–2 dimensiones. | Explosión combinatoria (*curse of dimensionality*) en espacios de $\ge 4$ dimensiones; gasta presupuesto en ejes poco relevantes. | Espacios de muy baja dimensión (p. ej., búsqueda de 3 pesos en símplex con 2 grados de libertad). |
| **Random Search** | Muestrea $\lambda$ de forma independiente desde distribuciones previas (*Bergstra & Bengio, 2012*). | Mucho más eficiente que Grid Search cuando solo unos pocos hiperparámetros dominan la pérdida; paralelizable. | No aprende de evaluaciones pasadas; puede insistir en regiones pobres del espacio. | Baseline conceptual y fase de exploración inicial (*startup trials*). |
| **Optimización Bayesiana (Optuna / TPE)** | Construye un modelo probabilístico sustituto (*surrogate*) de $\mathcal{L}_{\text{val}}(\lambda)$ y elige el siguiente punto maximizando una función de adquisición. | Alta eficiencia muestral en espacios mixtos de 5–12 dimensiones con presupuesto limitado (50–100 *trials*). | Requiere control de reproducibilidad (semillas) y vigilancia frente al sobreajuste a la ventana de validación. | **Estándar del TFM** para optimización de hiperparámetros de modelos predictivos. |

---

## 4. Justificación de Optuna y funcionamiento de TPE

Se selecciona **Optuna** (*Akiba et al., 2019*) con muestreador **TPE (*Tree-structured Parzen Estimator*, Bergstra et al., 2011)** por cuatro motivos técnicos:

1. **Espacios condicionales y mixtos:** maneja de forma natural variables categóricas, enteras, reales en escala logarítmica y restricciones de coherencia entre hiperparámetros.
2. **Eficiencia de TPE:** en lugar de modelar $p(y \mid \lambda)$ como un proceso gaussiano clásico, TPE modela dos densidades no paramétricas $p(\lambda \mid y)$ dividiendo el historial de *trials* según un umbral cuantil $\gamma$ (p. ej., el mejor 10–25 %):
   $$p(\lambda \mid y) = \begin{cases} \ell(\lambda) & \text{si } y < y^*, \\ g(\lambda) & \text{si } y \ge y^*. \end{cases}$$
   Maximizar la mejora esperada (*Expected Improvement*, EI) equivale a elegir el candidato $\lambda$ que maximiza el cociente de verosimilitudes:
   $$\text{EI}_{y^*}(\lambda) \propto \frac{\ell(\lambda)}{g(\lambda)}.$$
   Así, TPE concentra las nuevas pruebas en regiones con alta probabilidad bajo $\ell(\lambda)$ (buenos *trials*) y baja probabilidad bajo $g(\lambda)$ (malos *trials*).
3. **Persistencia nativa:** permite guardar cada estudio en SQLite (`load_if_exists=True`), evitando repetir cálculos al reiniciar el kernel.
4. **Diagnósticos integrados:** historial de convergencia, registro de métricas auxiliares (`trial.user_attrs`) e importancia de hiperparámetros mediante `fANOVA` (`optuna.importance.get_param_importances`).

---

## 5. Definición de espacios de búsqueda y coherencia estructural

El diseño del espacio $\Lambda$ sigue tres principios:

- **Rangos conservadores basados en el tamaño muestral:** con $N_{\text{train}} \in [10{,}5\text{k}, 19{,}6\text{k}]$ y colas del 10 % / 90 % (~1.000–1.900 observaciones efectivas en cada cola), los rangos priorizan regularización estructural fuerte sobre complejidad profunda.
- **Escalas apropiadas:** tasas de aprendizaje y penalizaciones $L_1/L_2$ se muestrean en escala logarítmica; tamaños discretos en escala entera o categórica.
- **Coherencia explícita y referencia encolada:** toda restricción estructural (p. ej., coherencia entre profundidad y número de hojas o activación de `subsample_freq`) se resuelve de forma explícita y trazable sin alterar las distribuciones estáticas de TPE. Además, se encola la configuración base como *trial 0* (`study.enqueue_trial`) para garantizar que la optimización parte de la referencia conocida.

*(Los hiperparámetros específicos, rangos concretos y configuraciones elegidas se documentan exclusivamente en el documento de cada modelo en `docs/modelos/`.)*

---

## 6. Función objetivo: justificación del Winkler Score

La función objetivo única de Optuna es la **minimización del Winkler Interval Score medio en la escala original del target** (tras revertir cualquier escalado adaptativo), cuya formulación matemática se detalla en [Metricas_Evaluacion.md](./Metricas_Evaluacion.md):

- **Por qué no RMSE:** el RMSE optimiza la media condicional y es ciego a la calibración y asimetría de los cuantiles $[q_{10}, q_{90}]$.
- **Por qué Winkler Score:** es una regla de puntuación estrictamente propia (*proper scoring rule*) para intervalos al nivel nominal $(1-\alpha) = 80\,\%$, que penaliza conjuntamente intervalos innecesariamente anchos y violaciones fuera de banda ($2/\alpha = 10$ veces el exceso). Cuando no existen cruces, satisface exactamente $\text{Winkler}_{80} = 20 \cdot \overline{\text{Pinball}}(q_{10}, q_{90})$.
- **Política ante cruces en optimización:** los cruces ($q_{10} > q_{90}$) **nunca se corrigen silenciosamente**. Cada *trial* registra `crossing_n` y `crossing_%` en `user_attrs`; cualquier *trial* con al menos un cruce recibe una penalización centinela (`1e6 + 1e3 * crossing_n`) para quedar excluido de la selección manteniendo su registro completo.
- **Métricas diagnósticas por trial:** junto al objetivo se registran cobertura global, Pinball $q_{10}$ y $q_{90}$, anchura media, fallos por cola y cruces.

---

## 7. Aplicación de la validación temporal anidada

Para impedir fuga de información desde los folds externos (`2019–2023`), Optuna opera estrictamente dentro del protocolo de validación temporal anidada definido en [Validacion_Temporal.md](./Validacion_Temporal.md):

- Para cada fold externo $Y \in \{2019..2023\}$ se crea un **estudio independiente** cuya función objetivo evalúa los dos años internos previos $\{Y-2, Y-1\}$ bajo Walk-Forward expansivo interno.
- Nunca se transfieren hiperparámetros descubiertos en folds futuros hacia folds anteriores. Si se encola una configuración de una fase previa (p. ej., de un estudio reducido a uno ampliado), se transfiere únicamente la del **mismo fold externo $Y$**.
- El fold externo $Y$ solo se evalúa una vez tras reentrenar con el historial completo permitido ($\text{year} < Y$).

---

## 8. Presupuesto computacional, reproducibilidad y control de paralelismo

- **Presupuesto escalonado:** se prioriza una búsqueda acotada en arquitectura y regularización (~60 *trials*/fold) antes de evaluar si ampliar el espacio (~100 *trials*/fold) aporta ganancia real.
- **Sin paralelismo anidado:** se fija `study.optimize(..., n_jobs=1)` dejando el paralelismo controlado al motor del algoritmo base (`n_jobs` / `thread_count`), evitando saturación de CPU y variabilidad innecesaria.
- **Reproducibilidad y persistencia:** semillas deterministas por fold (`seed_base + fold_idx * 100`), estudios persistidos en SQLite local (`data/experiments/optuna_*.db`) y resúmenes JSON con historial de convergencia, importancias y tiempos totales de optimización.

---

## 9. Prevención del sobreajuste y criterios de selección y parsimonia

Optimizar hiperparámetros sobre ventanas internas limitadas puede sobreajustar a los 2 años internos. Para diagnosticarlo y controlarlo:

1. **Brecha de sobreajuste (`ganancia_interna - ganancia_externa`):** en cada fold externo se compara la reducción de Winkler lograda en validación interna frente a la reducción real en el año externo.
2. **Estabilidad temporal:** se analiza si los hiperparámetros seleccionados convergen a una región estable entre folds o oscilan erráticamente por ruido muestral.
3. **Criterio de parsimonia y significancia:** una configuración optimizada solo se adopta si (a) mejora de forma **estadísticamente significativa** en el bootstrap temporal pareado ([Metricas_Evaluacion.md](./Metricas_Evaluacion.md)) o aporta una mejora estructural clara en calibración sin deterioro de Winkler, y (b) justifica su coste computacional y complejidad frente a la referencia anterior.

---

## 10. Referencias

- **Bibliografía:**
  - Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD*, 2623–2631.
  - Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for hyper-parameter optimization. *Advances in Neural Information Processing Systems (NeurIPS)*, 24.
  - Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281–305.
  - Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
