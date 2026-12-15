"""Scores through a running verifier service (halludet/service.py), so the harness
measures exactly what is deployed: config loading, JSON and HTTP included."""
import numpy as np


class HTTPScorer:
    def __init__(self, url="http://127.0.0.1:8000", client=None, timeout=600):
        """client: any httpx.Client-like object, e.g. FastAPI's TestClient in tests."""
        if client is None:
            import httpx
            client = httpx.Client(base_url=url, timeout=timeout)
        self.client = client
        health = self.client.get("/health").raise_for_status().json()
        self.config = health["config"]
        self.name = f"http-{health['name']}"
        self.batch_size = 8  # same as ChunkedScorer, so both sides batch (and pad) identically

    def score(self, documents, claims):
        r = self.client.post("/score", json={"documents": list(documents), "claims": list(claims)})
        return np.array(r.raise_for_status().json()["scores"], dtype=float)
