from src.anomaly import detect

def test_detect_returns_indices():
    indices = detect()
    assert len(indices) > 0
    assert all(0 <= index < 200 for index in indices)


def test_detect_finds_injected_incidents():
    # Los índices 35, 112 y 178 son picos inyectados de latencia y errores.
    assert {35, 112, 178}.issubset(set(detect()))
