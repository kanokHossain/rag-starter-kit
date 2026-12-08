from fastapi.testclient import TestClient

from rag_kit.api import create_app
from rag_kit.evals import Dataset, ingest_dir, run

from .conftest import ROOT


def test_api_ingest_and_ask(pipeline):
    client = TestClient(create_app(pipeline))
    assert client.get("/health").json() == {"status": "ok", "chunks": 0}

    created = client.post(
        "/documents",
        json={"source": "refunds.md", "text": "Yearly plans can be refunded within 30 days."},
    )
    assert created.status_code == 201
    assert created.json()["chunks"] == 1

    answer = client.post("/ask", json={"question": "Refund window for yearly plans?"}).json()
    assert "30 days" in answer["text"]
    assert answer["citations"][0]["source"] == "refunds.md"


def test_api_upload_rejects_unknown_types(pipeline):
    client = TestClient(create_app(pipeline))
    response = client.post("/documents/upload", files={"file": ("x.exe", b"MZ")})
    assert response.status_code == 422


def test_api_upload_markdown(pipeline):
    client = TestClient(create_app(pipeline))
    response = client.post(
        "/documents/upload", files={"file": ("notes.md", b"# Notes\n\nHello there.")}
    )
    assert response.status_code == 201
    assert response.json()["source"] == "notes.md"


def test_sample_eval_meets_quality_bar(pipeline):
    dataset = Dataset.load(ROOT / "evals" / "sample.yaml")
    assert ingest_dir(pipeline, dataset.documents) == 4
    report = run(pipeline, dataset)
    assert report.hit_rate >= 0.9
    assert report.keyword_recall >= 0.8
    assert report.total_tokens > 0
