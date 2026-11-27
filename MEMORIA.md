# Memoria técnica · Misión 11 — Automatiza, despliega y supervisa tu IA

**Asignatura:** Programación y Entornos de Trabajo · **Fecha:** 27/11/2026
**Repositorio:** https://github.com/adobrasca512/PROGRAMACION-Y-ENTORNOS-DE-TRABAJO-MISION-11

## 1. Objetivo y alcance
Automatizar el ciclo de vida de un clasificador Iris (RandomForest) aplicando prácticas DevOps (tests, calidad y pipeline CI/CD), MLOps (seguimiento de experimentos con MLflow y un *quality gate* de modelo) y AIOps (detección de anomalías en métricas operativas con Isolation Forest). El modelo se sirve mediante una API FastAPI empaquetada en Docker.

Entorno de ejecución: Windows 11, Python 3.12, Docker Desktop 29.5. Versiones resueltas de `requirements.txt`: fastapi 0.165, scikit-learn 1.9.1, mlflow 3.18, pytest 9.2 y flake8 7.5. Todas las evidencias están en `evidencias/`.

## 2. Arquitectura

```
 push ──► CI: test ──► quality ──► ml (train + gate) ──► package (docker build)
                                        │                       │
                                   MLflow (sqlite)        imagen mission11
                                   params/métricas/modelo       │
                                        │                       ▼
                               models/model.joblib ──► API FastAPI /health /predict

 Métricas operativas (latencia, % error) ──► Isolation Forest ──► índices anómalos ──► revisión humana
```

| Componente | Fichero | Función |
|---|---|---|
| Entrenamiento | `src/train.py` | Entrena el modelo, registra el experimento en MLflow y aplica el gate `MIN_ACCURACY` |
| API | `src/api.py` | `GET /health` y `POST /predict`, con validación Pydantic (4 *features*) |
| AIOps | `src/anomaly.py` | Isolation Forest sobre 200 muestras simuladas de latencia y tasa de error |
| CI GitLab | `.gitlab-ci.yml` | Etapas test → quality → ml → package |
| CI GitHub | `.github/workflows/ci.yml` | Las mismas etapas en GitHub Actions, más un *smoke test* del contenedor |

## 3. Reto 1 — DevOps: pruebas, calidad y pipeline
- **Tests (pytest):** 7 tests, todos superados (`evidencias/01_pytest.log`). A los tres originales he añadido otros cuatro:
  - `/predict` con un modelo real devuelve la clase correcta;
  - el gate aprobado guarda el modelo;
  - el gate fallido **no** guarda el modelo;
  - las tres anomalías inyectadas se detectan.
- **Calidad (flake8):** se buscan errores de sintaxis y nombres indefinidos (E9, F63, F7, F82). Resultado: 0 incidencias, `exit=0` (`evidencias/02_flake8.log`).
- **Pipeline:** las etapas son secuenciales y cada una depende de la anterior. Por eso **un test fallido detiene el pipeline en la etapa `test`**: no se ejecutan `quality`, `ml` ni `package`, así que nunca se entrena ni se empaqueta código roto. Como el repositorio de entrega está en GitHub, he portado el pipeline de GitLab a GitHub Actions con la misma semántica (`needs:` encadena los jobs igual que `stages:`).
- **Caso real de pipeline rojo.** La primera ejecución en GitHub Actions ([run 46051962247](https://github.com/adobrasca512/PROGRAMACION-Y-ENTORNOS-DE-TRABAJO-MISION-11/actions/runs/46051962247)) falló en `test` con `ModuleNotFoundError: No module named 'src'`. En local los tests se lanzaban con `python -m pytest`, que añade el directorio actual al `sys.path`; el CI ejecuta `pytest -q` a secas, que no lo hace. El kit original tenía el mismo defecto latente. Resultado: `quality`, `train_and_validate` y `package` se saltaron, así que no se entrenó ni se empaquetó nada. **Corrección:** `pytest.ini` con `pythonpath = .`. La ejecución siguiente ([run 46055090473](https://github.com/adobrasca512/PROGRAMACION-Y-ENTORNOS-DE-TRABAJO-MISION-11/actions/runs/46055090473)) quedó en verde en las cuatro etapas: test, quality, train_and_validate y package, esta última con *smoke test* de `/health` y `/predict` dentro del contenedor. Lección: el CI reproduce un entorno limpio y detecta dependencias implícitas del entorno local.

## 4. Reto 2 — MLOps: seguimiento con MLflow
Cada ejecución registra:
- **parámetros:** `n_estimators`, `random_state`, `test_size` y `min_accuracy`;
- **métricas:** `accuracy` y `f1_macro`;
- **etiqueta:** `quality_gate` (PASS/FAIL);
- **el modelo serializado.**

He comparado dos configuraciones (`evidencias/03_mlflow_entrenamientos.log` y `06_mlflow_comparativa.log`):

| Run | n_estimators | min_accuracy | accuracy | f1_macro | Gate |
|---|---|---|---|---|---|
| 77ff4a8a | 5 | 0.80 | 0.9211 | 0.9230 | PASS |
| f8bf992f | 60 | 0.80 | **0.9474** | **0.9487** | PASS |
| 0d4f88e3 | 60 | 0.99 | 0.9474 | 0.9487 | **FAIL** |

Con 60 árboles la accuracy mejora unos 2,6 puntos respecto a 5 árboles. El conjunto de test es pequeño (38 muestras), así que esa diferencia equivale a una sola predicción. Con tan pocos datos, para decidir entre ambas configuraciones haría falta validación cruzada.

**Incidencias técnicas resueltas:**
1. **Backend de ficheros:** MLflow 3.18 ya no acepta `./mlruns` como *backend* de seguimiento y lanza una excepción. El kit original fallaba al entrenar. He migrado a **SQLite** (`sqlite:///mlflow.db`), que es el backend recomendado. La UI se abre con `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
2. **Serialización con skops:** MLflow 3 serializa los modelos sklearn con **skops** y rechaza los tipos que no se declaran como confiables. Solo he declarado confiable `sklearn.tree._tree.Tree`, que es el tipo interno de nuestro propio RandomForest. No he desactivado la comprobación de forma global. Esto sigue el punto 8 de la guía de seguridad: cargar solo artefactos creados por el equipo.

## 5. Reto 3 — Quality gate
Con `MIN_ACCURACY=0.99` el entrenamiento termina con `Quality gate FAIL: 0.9474 < 0.9900` y código de salida 1 (`evidencias/04_quality_gate_fail.log`). En CI, ese código de salida marca el job como fallido y bloquea la etapa `package`.

**Defecto corregido en el kit.** El `train.py` original guardaba `models/model.joblib` **antes** de evaluar el gate. Como el artefacto de CI se publica con `when: always`, un modelo rechazado salía igualmente del pipeline y podía acabar empaquetado. Ahora el orden es este:
1. registrar siempre el run en MLflow, también los fallidos, porque son trazabilidad útil;
2. evaluar el gate;
3. promocionar (guardar el `.joblib`) solo si lo supera.

El test `test_quality_gate_fail_does_not_promote_model` protege este comportamiento. La evidencia lo confirma: tras la ejecución fallida, `model.joblib` sigue siendo el de la ejecución aprobada anterior.

**Por qué no promocionar sin validación.** Una métrica alta en un único *split* no garantiza que el modelo funcione bien en producción. Puede haber sobreajuste, datos de entrenamiento distintos de los reales (*data drift*), sesgos por subgrupo o regresiones frente al modelo que ya está en servicio. El gate automático es solo un mínimo. En un sistema real, la promoción debería exigir además:
- comparar el modelo con el actual (*champion/challenger*);
- revisar métricas por clase;
- aprobación manual;
- despliegue gradual (*canary*) con posibilidad de *rollback*.

## 6. Reto 4 — Empaquetado y despliegue
- `docker build -t mission11:local .` construye la imagen `323f7cd1837a`, de 1,37 GB en disco (`evidencias/05_docker_build.log`).
- `docker run --rm -p 8000:8000 mission11:local` arranca la API. Pruebas realizadas (`evidencias/08_api_docker.log`):

| Petición | Respuesta |
|---|---|
| `GET /health` | `{"status":"ok"}` — 200 |
| `POST /predict [5.1,3.5,1.4,0.2]` | `{"class_id":0}` (setosa) — 200 |
| `POST /predict [6.0,2.7,5.1,1.6]` | `{"class_id":1}` (versicolor) — 200 |
| `POST /predict [7.7,3.0,6.1,2.3]` | `{"class_id":2}` (virginica) — 200 |
| `POST /predict [1.0]` | Error de validación — 422 |

He repetido las mismas pruebas sin Docker, con uvicorn local (`evidencias/08a_api_local.log`), y los resultados son idénticos.

**Limitaciones y mejoras:**
- **Contexto de build en OneDrive.** Con el proyecto dentro de OneDrive y una ruta con «Ó», el envío del contexto al daemon se quedaba bloqueado. Lo he resuelto construyendo desde una copia mínima del contexto (Dockerfile, requirements, `src/`, `models/`). En CI esto no ocurre.
- **Tamaño de la imagen.** La imagen es grande porque instala `requirements.txt` completo, incluidos mlflow, pytest y flake8. La API solo necesita fastapi, uvicorn, scikit-learn y joblib. Propuesta: un `requirements-api.txt` y un build multi-etapa, que reducirían la imagen a unos 400 MB y también la superficie de ataque.
- **Ejecución como root.** El contenedor se ejecuta como root. Convendría añadir un usuario sin privilegios (`USER app`) y un `HEALTHCHECK`.
- **Sin despliegue continuo.** No se publica en ningún registry ni se despliega en AWS. Un CD real añadiría:
  - *push* a ECR con credenciales en variables protegidas;
  - un despliegue en ECS con aprobación manual;
  - validación de `/health` tras desplegar y *rollback* automático.

## 7. Reto 5 — AIOps: detección de anomalías
Datos simulados: 200 muestras con latencia ~N(110 ms, 12) y tasa de error ~N(1 %, 0,4 %). Se inyectan tres incidentes en las muestras 35, 112 y 178.

Resultado de Isolation Forest (`evidencias/07_aiops_anomalias.log`): marca las muestras **[4, 35, 112, 139, 178]**.

| Muestra | Latencia | Error | Interpretación |
|---|---|---|---|
| 35 | 410 ms | 21 % | Incidente real ✔ |
| 112 | 520 ms | 32 % | Incidente real ✔ |
| 178 | 360 ms | 19 % | Incidente real ✔ |
| 4 | 86,6 ms | 0,18 % | Falso positivo: va *mejor* de lo normal |
| 139 | 145 ms | 1,24 % | Falso positivo: cola alta del ruido normal |

Recall 3/3 (100 %), precisión 3/5 (60 %).

**Límites del algoritmo:**
1. **`contamination=0.025` obliga a marcar el 2,5 % de las muestras** (5 de 200), haya o no incidentes. Si mañana no hay ningún problema, seguirá marcando 5; si hay 10, se le escaparán 5.
2. **No tiene dirección.** Considera anómalo tanto lo peor como lo mejor de lo normal (muestra 4). Para operaciones solo importa una de las dos colas.
3. **No tiene memoria temporal.** Trata cada muestra por separado. No detecta degradaciones lentas (*drift*), estacionalidad (picos diarios esperados) ni ráfagas.
4. **Detecta, pero no explica.** Una anomalía estadística no prueba un incidente ni indica su causa. Hay que investigarla.

**Propuesta de alerta supervisada.** Combinar el modelo con reglas y con una persona que revise:
- abrir una **alerta** solo si la muestra es anómala **y** además latencia > p99 o error > 5 %, **y** el estado se mantiene durante 3 ventanas consecutivas de 1 minuto. Esto filtra el ruido y la cola «buena»;
- tratar cualquier otra anomalía como un **aviso** de severidad baja en un panel, sin avisar a la guardia;
- hacer que la persona de guardia etiquete cada alerta (incidente real o falso positivo). Con esas etiquetas se reajustan los umbrales y la `contamination` y, con el tiempo, se puede entrenar un clasificador supervisado;
- sustituir `contamination` fija por un umbral sobre `decision_function`, calibrado con datos históricos.

## 8. Seguridad
- No hay claves, tokens ni credenciales en el repositorio. `.gitignore` excluye `.env`, `*.pem`, `.venv`, `mlflow.db`, `mlruns/` y `models/`.
- Los modelos se cargan con joblib/pickle o skops solo si son artefactos generados por el propio pipeline.
- Las credenciales para un posible despliegue en AWS irían en *secrets* protegidos del CI, con permisos mínimos.

## 9. Conclusiones
El proyecto cubre de forma automatizada el ciclo completo: código → tests → calidad → entrenamiento trazable → gate → imagen → API → supervisión.

Las aportaciones principales respecto al kit de partida son:
- la **corrección del gate**, que ya no promociona modelos rechazados;
- la **adaptación a MLflow 3** (SQLite y skops con tipos confiables explícitos);
- **cuatro tests nuevos**;
- el **pipeline equivalente en GitHub Actions**, con *smoke test* del contenedor.

Pendiente para producción: CD con aprobación y *rollback*, imagen mínima sin root, y alertas AIOps con supervisión humana y retroalimentación.

## Anexo — Índice de evidencias
| Fichero | Contenido |
|---|---|
| `01_pytest.log` | 7 tests superados |
| `02_flake8.log` | Calidad sin incidencias |
| `03_mlflow_entrenamientos.log` | Ejecuciones con 5 y 60 árboles |
| `04_quality_gate_fail.log` | Gate fallido (exit 1) |
| `05_docker_build.log` | Construcción de la imagen |
| `06_mlflow_comparativa.log` | Runs registrados en MLflow |
| `07_aiops_anomalias.log` | Detección de anomalías |
| `08_api_docker.log` / `08a_api_local.log` | Pruebas de la API |
| `train_original.py.bak` | `train.py` original, para comparar |
