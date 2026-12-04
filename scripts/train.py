"""Fine-tune the verifier (run on a Kaggle GPU).

    python scripts/train.py --data data/train --out models/verifier-base
    python scripts/train.py --data data/train --out /tmp/smoke --limit 32 --epochs 1 --max-length 128   # CPU smoke test
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from halludet.finetune import train
from halludet.scorers.nli import DEFAULT_NLI


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train")
    p.add_argument("--out", default="models/verifier-base")
    p.add_argument("--model", default=DEFAULT_NLI)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-length", type=int, default=512, help="tokens per (premise, claim) pair")
    p.add_argument("--no-fp16", action="store_true", help="use if the loss turns NaN")
    p.add_argument("--limit", type=int, help="use only the first N examples (smoke test)")
    a = p.parse_args()

    metrics = train(f"{a.data}/train.jsonl", f"{a.data}/dev.jsonl", a.out, model_id=a.model,
                    epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, grad_accum=a.grad_accum,
                    max_length=a.max_length, fp16=False if a.no_fp16 else None, seed=a.seed,
                    limit=a.limit)
    print({k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
