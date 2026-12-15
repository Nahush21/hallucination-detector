import numpy as np
import pytest
from fastapi.testclient import TestClient

from halludet.eval.harness import score_examples
from halludet.eval.schema import Example
from halludet.scorers.http import HTTPScorer
from halludet.service import create_app
from halludet.verifier import Verifier, VerifierConfig
from test_pipeline import WordOverlapScorer

DOCS = ["The tower is 330 metres tall. It opened in 1889.", "The bridge opened in 1932."]


@pytest.fixture
def verifier():
    return Verifier(VerifierConfig(threshold=0.8, temperature=1.5), base_scorer=WordOverlapScorer())


@pytest.fixture
def client(verifier):
    return TestClient(create_app(verifier))


def test_health_reports_the_config(client, verifier):
    body = client.get("/health").json()
    assert body["status"] == "ok" and VerifierConfig(**body["config"]) == verifier.config


def test_verify_endpoint_matches_the_verifier(client, verifier):
    answer = "The tower is 330 metres tall. It is painted bright purple."
    assert client.post("/verify", json={"documents": DOCS, "answer": answer}).json() == verifier.verify(DOCS, answer)


def test_harness_scores_match_through_http(client, verifier):
    claims = ["The tower is 330 metres tall.", "It is purple.", "The bridge opened in 1932.", "It opened in 1999."]
    examples = [Example(DOCS[i % 2], c, 1, "s") for i, c in enumerate(claims * 3)]
    local, _ = score_examples(verifier, examples)
    remote, _ = score_examples(HTTPScorer(client=client), examples)
    np.testing.assert_allclose(remote, local, atol=1e-9)
    assert not np.allclose(local, verifier.scorer.score([e.document for e in examples],
                                                        [e.claim for e in examples]))  # temperature applied


def test_score_rejects_bad_requests(client):
    assert client.post("/score", json={"documents": ["a"], "claims": ["a", "b"]}).status_code == 422
    assert client.post("/score", json={"documents": ["a"], "claims": [" "]}).status_code == 422
    assert client.post("/score", json={"documents": ["a"] * 300, "claims": ["b"] * 300}).status_code == 413
    assert client.post("/score", json={"documents": [], "claims": []}).json() == {"scores": []}
