# Defensa individual · Misión 11 — Adilem Dobras (3 min)

**1. Qué he hecho (20 s)**
He automatizado el ciclo de vida de un clasificador Iris: tests, calidad, entrenamiento trazable con MLflow, un quality gate, la API en Docker y la detección de anomalías con Isolation Forest. Todo corre en un pipeline de cuatro etapas: test → quality → ml → package.

**2. DevOps: el pipeline rojo (40 s)**
La primera ejecución en CI falló en `test` y las tres etapas siguientes se saltaron. Esa es justo la garantía que busca el pipeline: no se entrena ni se empaqueta código roto. La causa era que en local yo usaba `python -m pytest`, que añade la carpeta del proyecto al path, y el CI usa `pytest` a secas. Lo arreglé con un `pytest.ini`. Lección: el CI parte de un entorno limpio y destapa lo que en local funciona «por casualidad».

**3. MLOps y quality gate: la decisión clave (50 s)**
Cada run registra en MLflow los parámetros, la accuracy, el f1, la etiqueta PASS/FAIL y el modelo. Con 5 árboles obtuve 0,921 de accuracy y con 60, 0,947. Pero el test solo tiene 38 muestras, así que esa diferencia es una sola predicción y no basta para decidir sin validación cruzada.
Encontré un fallo en el kit: el modelo se guardaba **antes** de evaluar el gate, así que un modelo rechazado podía acabar en la imagen Docker. Lo reordené: el run se registra siempre, para tener trazabilidad, pero el modelo solo se guarda si supera el umbral. Un test lo garantiza. Con `MIN_ACCURACY=0.99` el entrenamiento sale con código 1 y el modelo no se guarda.
¿Por qué no promocionar sin validación? Una métrica en un único split no detecta sobreajuste, drift ni sesgos. En producción haría falta además comparar con el modelo actual, aprobación humana y despliegue gradual con rollback.

**4. Despliegue (25 s)**
La imagen Docker sirve `/health` y `/predict`, y devuelve 422 ante una entrada inválida. El CI hace un smoke test dentro del contenedor. Mejoras pendientes: una imagen sin herramientas de desarrollo, un usuario no root y CD con aprobación y rollback.

**5. AIOps: límites (35 s)**
Isolation Forest detectó los 3 incidentes, pero también 2 falsos positivos: precisión del 60 %. El motivo es que `contamination=0.025` le obliga a marcar siempre el 2,5 % de las muestras. Además, no distingue «peor» de «mejor»: marcó una latencia anormalmente baja. Tampoco tiene memoria temporal.
Mi propuesta: alertar solo si la muestra es anómala, supera un umbral de negocio (p99 de latencia o más del 5 % de errores) y el estado dura 3 minutos. Una persona etiqueta cada alerta para recalibrar el sistema.

**6. Cierre (10 s)**
También adapté el kit a MLflow 3 (SQLite y skops) y añadí cuatro tests. La idea central: automatizar no es quitar a las personas, es que los fallos se paren solos y las decisiones importantes queden trazadas.

---
**Preguntas probables**
- *¿Qué pasa si falla un test?* → El pipeline se detiene en `test` y no se entrena ni se empaqueta nada (figura 2 de la memoria).
- *¿Por qué SQLite en MLflow?* → MLflow 3.18 rechaza el backend de ficheros `./mlruns`.
- *¿Es seguro cargar el .joblib?* → Solo si es un artefacto propio. Pickle puede ejecutar código, por eso skops solo confía en el tipo concreto del RandomForest.
- *¿Por qué GitHub y no GitLab?* → El `.gitlab-ci.yml` también funciona; repliqué el pipeline en Actions con la misma semántica de etapas.
