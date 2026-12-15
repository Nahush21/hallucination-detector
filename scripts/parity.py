"""Parity test: the HTTP service must score exactly like the harness (within 0.001).

    python scripts/parity.py                                  # starts the service itself
    python scripts/parity.py --config configs/verifier.json   # same, with your verifier
    python scripts/parity.py --url http://127.0.0.1:8000      # check a service that is already running

Both sides go through harness.score_examples on the same RAGTruth test sentences: once
with a Verifier built here, once with HTTPScorer against the service (its own process,
its own model load, built from the config it reports on /health). /verify is checked
too, sentence by sentence, on the first --n-verify examples. Writes results/parity_*.json
and exits 1 on failure.
"""
import argparse
import json
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from halludet.eval.harness import _git_commit, score_examples
from halludet.scorers.http import HTTPScorer
from halludet.training_data import read_jsonl, to_eval_examples
from halludet.verifier import Verifier, VerifierConfig


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_service(config_path, startup_timeout):
    """Starts `python -m halludet.service` and waits until /health answers."""
    import httpx

    port = free_port()
    cmd = [sys.executable, "-m", "halludet.service", "--port", str(port), "--log-level", "warning"]
    if config_path:
        cmd += ["--config", config_path]
    proc = subprocess.Popen(cmd, cwd=ROOT)
    url, deadline = f"http://127.0.0.1:{port}", time.time() + startup_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"service exited with code {proc.returncode}")
        try:
            httpx.get(f"{url}/health", timeout=2).raise_for_status()
            return proc, url
        except httpx.HTTPError:
            time.sleep(1)
    proc.terminate()
    sys.exit(f"service did not answer /health within {startup_timeout} s")


def sample_examples(data_dir, n):
    """n test sentences, half supported and half not, against their full documents."""
    docs = json.loads((Path(data_dir) / "docs.json").read_text())
    rows = read_jsonl(Path(data_dir) / "test.jsonl")
    rng = random.Random(0)
    by_label = [[r for r in rows if r["label"] == y] for y in (0, 1)]
    picked = [r for group in by_label for r in rng.sample(group, min(n // 2, len(group)))]
    rng.shuffle(picked)
    return to_eval_examples(picked, docs, "RAGTruth-sentences")


def verify_diffs(client, verifier, examples):
    """Largest score difference per example between POST /verify and Verifier.verify;
    inf if the two split the answer into different sentences or disagree on a label."""
    diffs = []
    for ex in examples:
        remote = client.post("/verify", json={"documents": ex.document, "answer": ex.claim}).raise_for_status().json()
        local = verifier.verify(ex.document, ex.claim)
        same_split = [s["text"] for s in remote["sentences"]] == [s["text"] for s in local["sentences"]]
        same_labels = [s["supported"] for s in remote["sentences"]] == [s["supported"] for s in local["sentences"]]
        diffs.append(max((abs(r["score"] - l["score"]) for r, l in zip(remote["sentences"], local["sentences"])),
                         default=0.0) if same_split and same_labels else float("inf"))
    return np.array(diffs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", help="a running service; default: start one")
    p.add_argument("--config", help="verifier config JSON for the service this script starts")
    p.add_argument("--data-dir", default="data/train")
    p.add_argument("--n", type=int, default=200, help="examples for /score")
    p.add_argument("--n-verify", type=int, default=20, help="examples also checked through /verify")
    p.add_argument("--tolerance", type=float, default=1e-3)
    p.add_argument("--startup-timeout", type=int, default=600, help="seconds; the first run downloads the model")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    examples = sample_examples(a.data_dir, a.n)
    proc, url = (None, a.url) if a.url else start_service(a.config, a.startup_timeout)
    try:
        remote = HTTPScorer(url)
        # The local side is built from the config the service reports, so a service running
        # an old or different config fails here instead of passing against itself.
        config = VerifierConfig(**remote.config)
        if a.config and config != VerifierConfig.load(a.config):
            sys.exit(f"service config {config} differs from {a.config}")
        local = Verifier(config)

        local_scores, local_sec = score_examples(local, examples)
        remote_scores, remote_sec = score_examples(remote, examples)
        score_diff = np.abs(local_scores - remote_scores)
        v_diff = verify_diffs(remote.client, local, examples[:a.n_verify])
    finally:
        if proc:
            proc.terminate()
            proc.wait()

    passed = bool(score_diff.max() <= a.tolerance and v_diff.max(initial=0.0) <= a.tolerance)
    result = {
        "name": remote.name,
        "config": remote.config,
        "git_commit": _git_commit(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_score": len(examples),
        "n_verify": len(v_diff),
        "tolerance": a.tolerance,
        "max_abs_diff_score": float(score_diff.max()),
        "mean_abs_diff_score": float(score_diff.mean()),
        "over_tolerance_score": int((score_diff > a.tolerance).sum()),
        "max_abs_diff_verify": float(v_diff.max(initial=0.0)),
        "seconds_per_claim_harness": local_sec,
        "seconds_per_claim_service": remote_sec,
        "passed": passed,
    }
    print(f"/score  on {len(examples)} examples: max |diff| {result['max_abs_diff_score']:.2e}, "
          f"mean {result['mean_abs_diff_score']:.2e}, {result['over_tolerance_score']} over {a.tolerance}")
    print(f"/verify on {len(v_diff)} examples: max |diff| {result['max_abs_diff_verify']:.2e}")
    print(f"seconds per claim: harness {local_sec:.3f}, service {remote_sec:.3f} "
          f"(HTTP overhead {remote_sec - local_sec:+.3f})")
    print("PASS" if passed else "FAIL")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"parity_{result['timestamp']}.json").write_text(json.dumps(result, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
