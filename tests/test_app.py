"""Flask app tests: pages load, valid input is classified, invalid input gets a message instead of a crash."""
import pytest

from app import MAX_CHARS, app


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200 and b"News topic classifier" in r.data
    assert b"educational prototype" in r.data           # honest statement of what the system is for


def test_form_prediction_shows_topic_and_confidence(client):
    r = client.post("/", data={"text": "The striker scored twice as the home team won the cup final."})
    assert r.status_code == 200
    assert b"Predicted topic" in r.data and b"Confidence" in r.data


@pytest.mark.parametrize("bad", ["", "   ", "Stocks"])
def test_invalid_form_input_gives_message(client, bad):
    r = client.post("/", data={"text": bad})
    assert r.status_code == 200 and b"Please" in r.data and b"Predicted topic" not in r.data


def test_too_long_input_rejected(client):
    r = client.post("/", data={"text": "word " * (MAX_CHARS // 4)})
    assert r.status_code == 200 and b"under" in r.data


def test_api_valid_and_invalid(client):
    ok = client.post("/api/predict", json={"text": "Shares fell after the bank cut its profit forecast."})
    assert ok.status_code == 200 and set(ok.get_json()) >= {"label", "confidence", "probabilities"}
    assert client.post("/api/predict", json={"text": ""}).status_code == 400
    assert client.post("/api/predict", data="not json").status_code == 400


def test_health(client):
    assert client.get("/health").get_json()["status"] == "ok"
