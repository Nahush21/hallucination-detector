"""HTTP API for the verifier. It wraps the same Verifier as the app and the harness.

    python -m halludet.service                                  # HHEM verifier on port 8000
    python -m halludet.service --config configs/verifier.json   # calibrated / fine-tuned verifier

GET  /health   {"status", "name", "config"}: the verifier config the service runs
POST /verify   {"documents": str | [str], "answer": str} -> Verifier.verify (per-sentence result)
POST /score    {"documents": [str], "claims": [str]} -> {"scores": [P(supported)]}, one per pair.
               This is what scorers/http.py calls, so the harness can evaluate the deployed service.
"""
import argparse
import threading
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .verifier import Verifier, VerifierConfig

MAX_PAIRS = 256  # per /score request; the harness sends batches of 8


class VerifyRequest(BaseModel):
    documents: str | list[str]
    answer: str


class ScoreRequest(BaseModel):
    documents: list[str]
    claims: list[str]


def create_app(verifier):
    app = FastAPI(title="Hallucination Detector")
    lock = threading.Lock()  # one model, one request at a time (FastAPI runs sync endpoints in threads)

    @app.get("/health")
    def health():
        return {"status": "ok", "name": verifier.name, "config": asdict(verifier.config)}

    @app.post("/verify")
    def verify(req: VerifyRequest):
        with lock:
            return verifier.verify(req.documents, req.answer)

    @app.post("/score")
    def score(req: ScoreRequest):
        if len(req.documents) != len(req.claims):
            raise HTTPException(422, f"{len(req.documents)} documents but {len(req.claims)} claims")
        if len(req.claims) > MAX_PAIRS:
            raise HTTPException(413, f"at most {MAX_PAIRS} pairs per request")
        if not all(req.documents) or not all(c.strip() for c in req.claims):
            raise HTTPException(422, "documents and claims must be non-empty")
        if not req.claims:
            return {"scores": []}
        with lock:
            return {"scores": verifier.score(req.documents, req.claims).tolist()}

    return app


if __name__ == "__main__":
    import uvicorn

    p = argparse.ArgumentParser()
    p.add_argument("--config", help="verifier config JSON")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--log-level", default="info")
    a = p.parse_args()
    config = VerifierConfig.load(a.config) if a.config else VerifierConfig()
    uvicorn.run(create_app(Verifier(config)), host=a.host, port=a.port, log_level=a.log_level)
