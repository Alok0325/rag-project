"""End-to-end API tests via FastAPI TestClient."""

from __future__ import annotations


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_chat_with_no_documents_returns_no_context(client):
    r = client.post("/chat", json={"question": "what is revenue?"})
    assert r.status_code == 200
    body = r.json()
    assert body["no_context"] is True
    assert body["citations"] == []
    assert body["session_id"]


def test_chat_validates_empty_question(client):
    # Pydantic enforces min_length=1 -> 422
    r = client.post("/chat", json={"question": ""})
    assert r.status_code == 422


def test_upload_rejects_non_pdf(client):
    files = {"files": ("notes.txt", b"hello", "text/plain")}
    r = client.post("/upload", files=files)
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_file"


def test_upload_rejects_empty_file(client):
    files = {"files": ("empty.pdf", b"", "application/pdf")}
    r = client.post("/upload", files=files)
    assert r.status_code == 400


def test_documents_endpoint_lists_zero_initially(client):
    r = client.get("/documents")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 0
    assert body["documents"] == []
