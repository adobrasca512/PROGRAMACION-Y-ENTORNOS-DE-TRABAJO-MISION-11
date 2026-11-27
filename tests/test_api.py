from fastapi.testclient import TestClient
from src.api import app

def test_health():
    response = TestClient(app).get('/health')
    assert response.status_code == 200
    assert response.json()['status'] == 'ok'

def test_invalid_features():
    response = TestClient(app).post('/predict', json={'features': [1.0]})
    assert response.status_code == 422


def test_predict_with_model(tmp_path, monkeypatch):
    from sklearn.datasets import load_iris
    from sklearn.ensemble import RandomForestClassifier
    import src.api as api

    X, y = load_iris(return_X_y=True)
    model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
    monkeypatch.setattr(api, 'get_model', lambda: model)
    response = TestClient(app).post('/predict', json={'features': [5.1, 3.5, 1.4, 0.2]})
    assert response.status_code == 200
    assert response.json() == {'class_id': 0}
