import pytest
from fastapi.testclient import TestClient

from tiny_gpt.web import MODELS, ROOT, app


@pytest.fixture(scope="module")
def client():
    return TestClient(app, base_url="http://127.0.0.1:8765")


@pytest.fixture(scope="module")
def trained_client():
    if any(not (ROOT / "runs" / run / "best.pt").is_file() for run in MODELS.values()):
        pytest.skip("local trained checkpoints are required for this integration test")
    with TestClient(app, base_url="http://127.0.0.1:8765") as browser:
        yield browser


def test_page_assets_and_local_content_policy(client):
    response = client.get("/")
    assert "Compare outputs" in response.text
    assert "connect-src 'self'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "/api/generate" in client.get("/app.js").text
    assert client.get("/styles.css").status_code == 200


def test_verified_model_info(trained_client):
    info = trained_client.get("/api/models").json()
    assert info["architecture"]["parameters"] == 2_590_848
    assert info["pretraining"]["checkpoint_step"] == 19531
    assert info["test_evaluation"]["targets"] == 241203
    assert info["instruction_validation"]["validation_examples"] == 564


def test_real_checkpoints_generate_both_outputs(trained_client):
    response = trained_client.post(
        "/api/generate",
        headers={"Origin": "http://127.0.0.1:8765"},
        json={"prompt": "The letter arrived three days after the lighthouse went dark.", "max_new_tokens": 12},
    )
    assert response.status_code == 200
    outputs = response.json()["outputs"]
    assert set(outputs) == {"pretrained", "fine_tuned"}
    assert outputs["pretrained"]["text"] != outputs["fine_tuned"]["text"]
    for output in outputs.values():
        assert output["text"].strip()
        assert 1 <= output["token_count"] <= 12
        assert output["latency_ms"] > 0
        assert output["tokens_per_second"] == pytest.approx(output["token_count"] * 1000 / output["latency_ms"])


@pytest.mark.parametrize("payload", [
    {"prompt": "   "},
    {"prompt": "A story", "top_p": 0},
    {"prompt": "A story", "top_k": 4097},
    {"prompt": "A story", "max_new_tokens": 257},
    {"prompt": "A story", "temperature": "0.5"},
])
def test_invalid_inputs_return_json_validation_errors(client, payload):
    response = client.post("/api/generate", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"][0]["msg"]


def test_foreign_origins_cannot_request_generation(client):
    response = client.post("/api/generate", headers={"Origin": "https://example.org"}, json={"prompt": "A story"})
    assert response.status_code == 403
