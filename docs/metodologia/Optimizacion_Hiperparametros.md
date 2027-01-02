# Optimización de Hiperparámetros

> **Cómo leer este documento:** Esta guía explica qué son los hiperparámetros, por qué ajustarlos mal provoca sobreajuste y cómo funciona nuestro protocolo común de optimización con **Optuna (TPE)** y **validación temporal anidada**. Los rangos concretos y resultados de cada algoritmo se documentan por separado en `docs/modelos/`.

---

## 1. Intuición: la receta frente a los ingredientes

Piensa en hornear un bizcocho:
- Lo que ocurre dentro del horno a partir de los ingredientes (cómo sube la masa, cómo se carameliza) equivale a los **parámetros del modelo**: el algoritmo los aprende automáticamente al ver los datos durante el entrenamiento (`fit`).
- Los ajustes que **tú eliges antes de empezar** (temperatura del horno, tiempo de horneado, tamaño del molde) equivalen a los **hiperparámetros**: definen cómo va a aprender el modelo y cuánta libertad tiene para memorizar los datos.

| Concepto | Símbolo | ¿Quién los fija? | Ejemplos en modelos de árboles |
|---|---|---|---|
| **Parámetros** | $\theta$ | El algoritmo durante `model.fit(X_train, y_train)`. | Qué variable usar en cada corte del árbol, en qué umbral cortar, qué valor poner en cada hoja. |
| **Hiperparámetros** | $\lambda$ | El científico de datos (o un optimizador como Optuna) **antes** de `fit`. | Profundidad máxima (`max_depth`), número de hojas (`num_leaves`), mínimo de datos por hoja (`min_child_samples`), penalizaciones $L_1/L_2$, tasa de aprendizaje (`learning_rate`). |

---

## 2. El problema que queremos resolver: sobreajuste y regularización

- **¿Qué es optimizar un modelo?** Buscar la combinación de hiperparámetros $\lambda$ que consiga el **menor error posible en datos nuevos** (fuera de muestra), no en los datos de entrenamiento.
- **¿Qué es el sobreajuste (*overfitting*)?** Ocurre cuando el modelo tiene demasiada flexibilidad (por ejemplo, árboles muy profundos con hojas de 5 observaciones) y empieza a **memorizar el ruido aleatorio** del pasado en lugar de aprender patrones generales. Resultado típico en nuestro TFM: acierta muy bien en entrenamiento, pero en test emite intervalos demasiado estrechos que se rompen constantemente.
- **¿Qué es la regularización?** Son los «frenos» que imponemos al modelo para evitar que memorice ruido: limitar la profundidad de los árboles, exigir muchas observaciones en cada hoja, penalizar hojas con valores extremos ($L_1$/$L_2$) o entrenar cada árbol con una fracción aleatoria de filas/columnas.

---

## 3. Formulación matemática del problema

**1. Problema que resuelve:** expresar formalmente que buscamos la configuración $\lambda^*$ que minimiza la pérdida en **validación** (datos no vistos al entrenar).

**2. Fórmula:**

$$\lambda^* = \arg\min_{\lambda \in \Lambda} \; \mathcal{L}_{\text{val}}\!\left(\mathcal{A}(\mathcal{D}_{\text{train}};\, \lambda),\; \mathcal{D}_{\text{val}}\right)$$

**3. Definición de símbolos:**
- $\lambda$: vector concreto de hiperparámetros que estamos probando (por ejemplo, `max_depth=2, min_child_samples=150`).
- $\Lambda$: **espacio de búsqueda**, es decir, el conjunto de todas las combinaciones válidas de hiperparámetros que permitimos explorar.
- $\mathcal{D}_{\text{train}}$ y $\mathcal{D}_{\text{val}}$: los datos de entrenamiento y los datos de validación interna.
- $\mathcal{A}(\mathcal{D}_{\text{train}};\, \lambda)$: el algoritmo entrenado sobre $\mathcal{D}_{\text{train}}$ usando los hiperparámetros $\lambda$.
- $\mathcal{L}_{\text{val}}(\cdot)$: **función objetivo** (en nuestro TFM, el **Winkler Score** medio en validación).
- $\arg\min_{\lambda \in \Lambda}$: operador que significa «devuelve la configuración $\lambda$ (no solo el valor mínimo del error) que logra el valor más pequeño de $\mathcal{L}_{\text{val}}$».

**4. Unidades:** la salida de $\mathcal{L}_{\text{val}}$ se mide en **puntos básicos (bps)** de Winkler Score (menor es mejor); $\lambda^*$ es una configuración de hiperparámetros.

**5. Ejemplo numérico ilustrativo:**
> *Nota: ejemplo ficticio con fines didácticos.*

Si probamos 3 configuraciones en validación interna:
- $\lambda_1$ (`max_depth=6, min_child=20`) → Winkler validación = `455 bps` (sobreajusta).
- $\lambda_2$ (`max_depth=2, min_child=150`) → Winkler validación = `430 bps` (**mínimo**).
- $\lambda_3$ (`max_depth=1, min_child=500`) → Winkler validación = `465 bps` (demasiado simple, *underfitting*).

Entonces $\lambda^* = \lambda_2$.

**6. Aplicación en el TFM:** cada modelo que pasa por HPO (como LightGBM `H01`/`H02` o el futuro `CB01` optimizado) resuelve esta ecuación de forma independiente en cada fold Walk-Forward usando **solo los dos años internos anteriores**.

---

## 4. Comparativa de estrategias: Grid Search, Random Search y Optimización Bayesiana

Imagina que buscas el punto más bajo de un valle cubierto de niebla y solo puedes medir la altitud en **60 puntos** (tu presupuesto computacional):

| Estrategia | Analogía en el valle | Mecánica técnica | Ventajas | Limitaciones | Uso en el TFM |
|---|---|---|---|---|---|
| **Grid Search** | Trazar una cuadrícula rígida y medir cada intersección. | Evalúa todas las combinaciones de una malla discreta prefijada. | Determinista y muy fácil de auditar en 1–2 variables. | **Explosión combinatoria:** con 6 hiperparámetros y 5 valores cada uno, necesitaría $5^6 = 15.625$ pruebas. | Solo en espacios muy pequeños (ej. 3 pesos de un escalador que suman 1). |
| **Random Search** | Lanzar 60 dardos al azar sobre el mapa del valle. | Muestrea $\lambda$ aleatoriamente de distribuciones previas (*Bergstra & Bengio, 2012*). | Mucho mejor que Grid Search cuando solo 2 o 3 hiperparámetros importan de verdad. | No tiene memoria: si los primeros 30 intentos demuestran que el norte es una montaña alta, sigue tirando dardos al norte. | Fase inicial de exploración (*startup trials*). |
| **Optimización Bayesiana (Optuna / TPE)** | Tras cada medición, dibujas un mapa probabilístico mental y eliges el siguiente punto cerca de los mejores hallazgos (sin dejar de explorar zonas prometedoras). | Construye un modelo probabilístico sustituto (*surrogate*) del historial y elige el siguiente candidato con mayor potencial de mejora. | Muy eficiente con presupuestos reducidos (60–100 pruebas) en espacios mixtos (enteros, decimales, categóricos). | Requiere fijar semillas para reproducibilidad y vigilar el sobreajuste a la validación. | **Estándar del TFM** para optimizar modelos predictivos. |

---

## 5. ¿Cómo funciona Optuna y el algoritmo TPE?

**Optuna** (*Akiba et al., 2019*) es la librería de optimización que automatiza esta búsqueda. Dos conceptos básicos:
- ***Trial* (intento):** una evaluación completa de una configuración concreta $\lambda_k$ (entrenar en los folds internos y calcular su Winkler medio).
- **Estudio (*Study*):** el conjunto de todos los *trials* (por ejemplo, 60 *trials*) guardados en una base de datos SQLite local para poder auditarlos o reanudarlos sin perder el trabajo.

### ¿Qué es TPE (*Tree-structured Parzen Estimator*)?

**1. Intuición:** tras unos primeros *trials* aleatorios, TPE separa los resultados que ya conoce en **dos grupos**: el grupo de los «buenos» (por ejemplo, el mejor 15–25 %, con Winkler por debajo de un umbral $y^*$) y el grupo de los «malos» (el resto). Luego estima qué valores de hiperparámetros suelen aparecer en el grupo bueno ($\ell$) y cuáles en el grupo malo ($g$), y propone nuevos candidatos donde es muy probable ser «bueno» y muy poco probable ser «malo».

**2. Fórmula:**

$$p(\lambda \mid y) = \begin{cases} \ell(\lambda) & \text{si } y < y^*, \\ g(\lambda) & \text{si } y \ge y^*. \end{cases} \qquad \Longrightarrow \qquad \text{EI}_{y^*}(\lambda) \propto \frac{\ell(\lambda)}{g(\lambda)}$$

**3. Definición de símbolos:**
- $y$: valor de la función objetivo (Winkler Score en validación) obtenido por un *trial*.
- $y^*$: umbral que separa los mejores *trials* del resto (un cuantil $\gamma$ del historial).
- $p(\lambda \mid y)$: probabilidad de observar los hiperparámetros $\lambda$ dado que el resultado fue $y$.
- $\ell(\lambda)$: densidad de probabilidad estimada con los **buenos *trials***.
- $g(\lambda)$: densidad de probabilidad estimada con los **malos *trials***.
- $\text{EI}_{y^*}(\lambda)$ (*Expected Improvement*): mejora esperada de probar $\lambda$; el símbolo $\propto$ significa «proporcional a».

**4. Interpretación:** maximizar $\ell(\lambda) / g(\lambda)$ significa buscar combinaciones de hiperparámetros que se parezcan mucho a las que ya funcionaron bien y muy poco a las que funcionaron mal.

**5. Ejemplo ilustrativo:** si casi todos los buenos *trials* tienen `max_depth` entre 2 y 3 y casi todos los malos tienen `max_depth` entre 6 y 8, el cociente $\ell / g$ será muy alto cerca de `max_depth = 2` y muy bajo cerca de `max_depth = 7`, concentrando ahí los siguientes intentos.

---

## 6. Función objetivo: por qué optimizamos Winkler Score y no RMSE

- **¿Por qué NO usar RMSE?** El RMSE (error cuadrático medio) mide lo cerca que está una predicción puntual de la media. No sabe nada de cuantiles del 10 % y 90 %, ni de si un intervalo cubre el 80 % de los días.
- **¿Por qué SÍ usar Winkler Score?** Como se explica paso a paso en [Metricas_Evaluacion.md](./Metricas_Evaluacion.md), el **Winkler Score** (evaluado siempre en la **escala original del target** tras revertir cualquier escalador) penaliza a la vez dos fallos:
  1. Hacer intervalos demasiado anchos sin necesidad.
  2. Dejar el retorno real fuera del intervalo (multiplicando cada exceso por $2/\alpha = 10$).
  Es una **regla de puntuación estrictamente propia** (*strictly proper scoring rule*): su mínimo teórico se alcanza únicamente cuando el modelo acierta los verdaderos cuantiles $q_{10}$ y $q_{90}$.
- **Política estricta ante cruces de cuantiles:** si un *trial* produce algún cruce ($q_{10} > q_{90}$), **nunca se corrige en silencio**. Se registra en los metadatos del *trial* (`trial.user_attrs`) y se le asigna una penalización centinela (`1e6 + 1e3 * crossing_n`) para que Optuna lo descarte dejando constancia auditable.

---

## 7. Validación temporal anidada aplicada a Optuna

Para evitar cualquier fuga desde los años externos (`2019–2023`), aplicamos el esquema de doble nivel definido en [Validacion_Temporal.md](./Validacion_Temporal.md):

```mermaid
flowchart LR
    A["Fold Externo Y (ej. 2022)"] --> B["Estudio Optuna independiente para Y"]
    B --> C["Cada trial evalúa 2 folds internos:<br/>2010–2019 → Val 2020<br/>2010–2020 → Val 2021"]
    C --> D["Elegir mejores hiperparámetros λ*(Y)"]
    D --> E["Reentrenar con 2010–2021 y predecir 2022"]
```

Reglas innegociables:
1. **Un estudio Optuna distinto por cada año externo** (5 estudios en total, guardados en `data/experiments/optuna_*.db`).
2. **Prohibido transferir hiperparámetros desde años futuros** hacia años pasados.
3. **Referencia encolada (*trial 0*):** siempre encolamos (`study.enqueue_trial`) la configuración base del modelo para asegurar que Optuna parte al menos desde el rendimiento ya conocido.

---

## 8. Definición de espacios de búsqueda, presupuesto y reproducibilidad

- **Espacios conservadores adaptados a los datos:** con $10.500\text{–}19.600$ filas de entrenamiento y colas del 10 % (~1.000–1.900 ejemplos efectivos por cola), los rangos priorizan regularización fuerte frente a árboles muy profundos.
- **Escalas correctas:** penalizaciones $L_1/L_2$ y `learning_rate` se buscan en **escala logarítmica** (para explorar por igual entre `0.001–0.01` y `1–10`); enteros y categorías en escala lineal/discreta.
- **Coherencia estructural explícita:** cuando dos hiperparámetros tienen una relación matemática (por ejemplo, en un árbol binario de profundidad $d$, el número máximo de hojas posibles es $2^d - 1$), imponemos la restricción explícitamente y registramos tanto el valor propuesto como el efectivo.
- **Presupuesto escalonado:** empezamos con un espacio acotado (~60 *trials*/fold) centrado en regularización y solo ampliamos (~100 *trials*/fold) para comprobar si merece la pena el coste extra.
- **Reproducibilidad:** fijamos semillas deterministas por fold (`seed_base + fold_idx * 100`), desactivamos el paralelismo anidado (`n_jobs=1` en Optuna, paralelismo controlado dentro del modelo) y persistimos todos los estudios en SQLite (`load_if_exists=True`).

---

## 9. Cómo detectamos el sobreajuste de Optuna y elegimos por parsimonia

Que Optuna baje el error en validación interna **no garantiza** que mejore en el año externo. Por eso aplicamos tres filtros obligatorios antes de aceptar un modelo optimizado:

1. **Brecha de sobreajuste (`ganancia_interna - ganancia_externa`):** comparamos cuánto mejoró en los 2 años internos frente a cuánto mejoró realmente en el año externo. Si mejora mucho dentro y casi nada fuera, Optuna sobreajustó.
2. **Estabilidad temporal de hiperparámetros:** si los 5 folds eligen hiperparámetros coherentes (en la misma zona), la señal es sólida; si saltan erráticamente de un extremo a otro cada año, estamos persiguiendo ruido.
3. **Parsimonia y significancia estadística:** solo adoptamos la versión optimizada si supera a la referencia en el **bootstrap temporal pareado** ([Metricas_Evaluacion.md](./Metricas_Evaluacion.md)) o aporta una mejora estructural clara de calibración que justifique el tiempo computacional invertido.

---

## 10. Referencias

- **Bibliografía:**
  - Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD*, 2623–2631.
  - Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for hyper-parameter optimization. *Advances in Neural Information Processing Systems (NeurIPS)*, 24.
  - Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281–305.
  - Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
