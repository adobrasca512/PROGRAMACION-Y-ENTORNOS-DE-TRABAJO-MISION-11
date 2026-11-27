import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / 'models' / 'model.joblib'


def train(n_estimators=None, threshold=None, random_state=42):
    n_estimators = int(n_estimators or os.getenv('N_ESTIMATORS', '60'))
    threshold = float(threshold if threshold is not None else os.getenv('MIN_ACCURACY', '0.80'))

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y)
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='macro')
    passed = accuracy >= threshold

    # Seguimiento local en SQLite por defecto (MLflow 3 ya no admite el backend de
    # ficheros ./mlruns); respeta MLFLOW_TRACKING_URI si está definida.
    if not os.getenv('MLFLOW_TRACKING_URI'):
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment('mision11_iris')
    with mlflow.start_run():
        mlflow.log_params({'n_estimators': n_estimators, 'random_state': random_state,
                           'test_size': 0.25, 'min_accuracy': threshold})
        mlflow.log_metrics({'accuracy': accuracy, 'f1_macro': f1})
        mlflow.set_tag('quality_gate', 'PASS' if passed else 'FAIL')
        if int(mlflow.__version__.split('.')[0]) >= 3:
            # MLflow 3 serializa con skops: solo se declara confiable el tipo concreto
            # de nuestro propio RandomForest (artefacto creado por el equipo).
            mlflow.sklearn.log_model(model, name='model',
                                     skops_trusted_types=['sklearn.tree._tree.Tree'])
        else:
            mlflow.sklearn.log_model(model, artifact_path='model')

    print(f'n_estimators={n_estimators} accuracy={accuracy:.4f} f1_macro={f1:.4f} '
          f'threshold={threshold:.4f}')
    if not passed:
        # El modelo queda registrado en MLflow para análisis, pero NO se promociona.
        raise SystemExit(f'Quality gate FAIL: {accuracy:.4f} < {threshold:.4f}')

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f'Quality gate PASS -> modelo guardado en {MODEL_PATH}')
    return accuracy


if __name__ == '__main__':
    train()
