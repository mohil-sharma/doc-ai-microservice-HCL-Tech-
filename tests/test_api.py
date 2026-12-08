import time

from fastapi.testclient import TestClient

from main import create_app


def test_health_endpoint_and_timing_header():
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["llm_mode"] in {"local", "openai"}
    assert "X-Process-Time-Ms" in response.headers


def test_summarize_endpoint_success_and_validation():
    app = create_app()
    with TestClient(app) as client:
        ok = client.post(
            "/api/v1/summarize",
            json={
                "text": (
                    "Python and FastAPI make it straightforward to build asynchronous REST APIs. "
                    "Pydantic validates incoming JSON payloads automatically before business logic runs."
                ),
                "max_length": 160,
                "max_sentences": 2,
            },
        )
        assert ok.status_code == 200
        payload = ok.json()
        assert payload["status"] == "success"
        assert len(payload["summary"]) <= 160
        assert payload["compression_ratio"] <= 1.0

        invalid = client.post("/api/v1/summarize", json={"text": "   short   "})
        assert invalid.status_code == 422


def test_ask_endpoint_grounded_and_validation():
    app = create_app()
    with TestClient(app) as client:
        ok = client.post(
            "/api/v1/ask",
            json={
                "context": (
                    "Uvicorn serves the FastAPI application on port 8000. "
                    "Docker Compose mounts the project workspace for rapid local iteration."
                ),
                "question": "Which port does Uvicorn serve the application on?",
            },
        )
        assert ok.status_code == 200
        data = ok.json()
        assert "8000" in data["answer"]
        assert data["confidence"] >= 0.4
        assert data["supporting_sentence"] is not None

        bad = client.post("/api/v1/ask", json={"context": "Valid context text here.", "question": "  "})
        assert bad.status_code == 422


def test_batch_summarize_background_job_lifecycle():
    app = create_app()
    with TestClient(app) as client:
        submit = client.post(
            "/api/v1/jobs/summarize",
            json={
                "documents": [
                    {
                        "id": "doc-1",
                        "text": "FastAPI supports asynchronous endpoints for I/O bound LLM workloads.",
                    },
                    {
                        "id": "doc-2",
                        "text": "Docker ensures consistent runtime dependencies across local and cloud environments.",
                    },
                ],
                "max_length": 120,
                "max_sentences": 1,
            },
        )
        assert submit.status_code == 202
        job_id = submit.json()["job_id"]

        # Poll briefly until background task completes
        final_body = None
        for _ in range(10):
            poll = client.get(f"/api/v1/jobs/{job_id}")
            assert poll.status_code == 200
            final_body = poll.json()
            if final_body["status"] == "completed":
                break
            time.sleep(0.05)

        assert final_body is not None
        assert final_body["status"] == "completed"
        assert final_body["processed_documents"] == 2
        assert [item["id"] for item in final_body["results"]] == ["doc-1", "doc-2"]

        missing = client.get("/api/v1/jobs/does-not-exist")
        assert missing.status_code == 404
