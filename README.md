# Misión 11 · DevOps, MLOps y AIOps
Proyecto didáctico: clasificador Iris, API FastAPI, CI/CD (GitLab CI y GitHub Actions), MLflow Tracking e Isolation Forest sobre métricas operativas simuladas.

## Estructura
| Ruta | Contenido |
|---|---|
| `src/train.py` | Entrenamiento RandomForest + MLflow + quality gate (`MIN_ACCURACY`) |
| `src/api.py` | API FastAPI: `GET /health`, `POST /predict` |
| `src/anomaly.py` | AIOps: Isolation Forest sobre latencia y tasa de error |
| `tests/` | pytest: API, quality gate (pasa/falla) y detección de anomalías |
| `.gitlab-ci.yml` | Pipeline GitLab: test → quality → ml → package |
| `.github/workflows/ci.yml` | Mismo pipeline en GitHub Actions (+ smoke test del contenedor) |
| `evidencias/` | Logs de ejecución de cada reto |
| `Memoria_Mision_11.docx` | Memoria técnica (Word, con anexo de capturas) |
| `evidencias/capturas/` | Capturas de pipeline, MLflow, API y AIOps |

## Inicio rápido
```bash
python -m venv .venv
# Activar .venv (Windows: .venv\Scripts\activate; Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pytest -q
python src/train.py                      # N_ESTIMATORS=60 y MIN_ACCURACY=0.80 por defecto
uvicorn src.api:app --host 127.0.0.1 --port 8000
# GET http://127.0.0.1:8000/health
# POST http://127.0.0.1:8000/predict con {"features":[5.1,3.5,1.4,0.2]}
python src/anomaly.py
```

Variables de entorno de `train.py`:
- `N_ESTIMATORS`: árboles del RandomForest (para comparar ejecuciones).
- `MIN_ACCURACY`: umbral del quality gate. Si no se alcanza, el script sale con código 1 y **no** guarda `models/model.joblib` (el run sí queda en MLflow con la etiqueta `quality_gate=FAIL`).
- `MLFLOW_TRACKING_URI`: por defecto `sqlite:///mlflow.db` en la raíz del proyecto.

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db` (abrir http://127.0.0.1:5000).

> MLflow 3.x ya no acepta el backend de ficheros `./mlruns` (lanza excepción), por eso se usa SQLite. Los artefactos se guardan en `mlruns/`.

Docker: `docker build -t mission11:local .` y `docker run --rm -p 8000:8000 mission11:local` (requiere haber entrenado antes para que exista `models/model.joblib`).

**Nota:** seguimiento local de MLflow y modelo cargado desde artefacto empaquetado. La etapa `package` construye la imagen, pero no publica ni despliega en AWS. Para un CD real hay que añadir credenciales seguras, registry, aprobación manual, rollback y validación de salud.
