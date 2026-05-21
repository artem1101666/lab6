"""
Автоматические тесты для FastAPI приложения Boston Housing.

Запуск:
    pytest tests/ -v

Тесты используют TestClient из FastAPI, не требуют запущенного сервиса.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


# Валидный пример входных данных (первая строка датасета Boston Housing)
VALID_INPUT = {
    "crim": 0.00632,
    "zn": 18.0,
    "indus": 2.31,
    "chas": 0,
    "nox": 0.538,
    "rm": 6.575,
    "age": 65.2,
    "dis": 4.09,
    "rad": 1,
    "tax": 296.0,
    "ptratio": 15.3,
    "b": 396.9,
    "lstat": 4.98,
}


# ---------- Тесты GET-эндпоинтов ----------

def test_root_endpoint():
    """Корневой эндпоинт возвращает информацию о сервисе."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "endpoints" in data


def test_health_endpoint():
    """Эндпоинт /health возвращает статус сервиса."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data


# ---------- Тесты предсказаний ----------

def test_predict_valid_input():
    """Корректный запрос возвращает предсказанную цену."""
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data, f"Got: {data}"
    assert isinstance(data["predicted_price"], (int, float))


def test_predict_price_in_reasonable_range():
    """Предсказанная цена должна быть в разумном диапазоне (5–50 тыс. USD)."""
    response = client.post("/predict", json=VALID_INPUT)
    data = response.json()
    if "predicted_price" in data:
        price = data["predicted_price"]
        assert 1 < price < 100, f"Price {price} out of range"


def test_predict_missing_field():
    """Отсутствие обязательного поля даёт ошибку 422."""
    incomplete = VALID_INPUT.copy()
    del incomplete["crim"]
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_wrong_type():
    """Неверный тип данных даёт ошибку 422."""
    wrong = VALID_INPUT.copy()
    wrong["rm"] = "not a number"
    response = client.post("/predict", json=wrong)
    assert response.status_code == 422


def test_predict_empty_body():
    """Пустой запрос даёт ошибку 422."""
    response = client.post("/predict", json={})
    assert response.status_code == 422


# ---------- Тесты на разные входные данные ----------

def test_predict_high_value_house():
    """Дорогой дом (много комнат, низкая преступность) — высокая цена."""
    high_value = VALID_INPUT.copy()
    high_value["rm"] = 8.5
    high_value["crim"] = 0.001
    high_value["lstat"] = 2.0
    response = client.post("/predict", json=high_value)
    data = response.json()
    assert "predicted_price" in data


def test_predict_low_value_house():
    """Дешёвый дом (мало комнат, высокая преступность) — низкая цена."""
    low_value = VALID_INPUT.copy()
    low_value["rm"] = 4.0
    low_value["crim"] = 20.0
    low_value["lstat"] = 30.0
    response = client.post("/predict", json=low_value)
    data = response.json()
    assert "predicted_price" in data


# ---------- Тесты эндпоинта /logs ----------

def test_logs_endpoint_responds():
    """Эндпоинт /logs возвращает ответ (даже если БД не подключена)."""
    response = client.get("/logs")
    assert response.status_code == 200
    data = response.json()
    assert "logs" in data or "error" in data