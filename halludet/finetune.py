"""Fine-tune a (premise, claim) -> supported/unsupported classifier.

Starts from an NLI checkpoint and replaces its 3-way head with a 2-way one. Meant to
run on a Kaggle T4; on CPU use --limit for a quick smoke test."""
import math

import numpy as np

from .scorers.nli import DEFAULT_NLI
from .training_data import read_jsonl

LABELS = {0: "unsupported", 1: "supported"}


def train(train_path, dev_path, out_dir, model_id=DEFAULT_NLI, epochs=2, lr=2e-5,
          batch_size=16, grad_accum=1, max_length=512, fp16=None, seed=42, limit=None):
    import torch
    from datasets import Dataset
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=2, id2label=LABELS, label2id={v: k for k, v in LABELS.items()},
        ignore_mismatched_sizes=True)

    def load(path):
        rows = read_jsonl(path)[:limit]
        ds = Dataset.from_list([{"premise": r["premise"], "claim": r["claim"], "label": r["label"]} for r in rows])
        # Truncate only the premise so the claim is never cut.
        return ds.map(lambda b: tokenizer(b["premise"], b["claim"], truncation="only_first",
                                          max_length=max_length), batched=True,
                      remove_columns=["premise", "claim"])

    def metrics(pred):
        logits, labels = pred
        probs = torch.softmax(torch.tensor(logits).float(), -1)[:, 1].numpy()
        # A tiny --limit dev set can hold one class only, where AUROC is undefined.
        auroc = roc_auc_score(labels, probs) if len(np.unique(labels)) == 2 else 0.5
        return {"auroc": auroc,
                "balanced_accuracy": balanced_accuracy_score(labels, (probs >= 0.5).astype(int))}

    if fp16 is None:
        fp16 = torch.cuda.is_available()
    train_ds = load(train_path)
    # 10% warmup, as an integer step count so it works on transformers 4 and 5.
    warmup = int(0.1 * epochs * math.ceil(len(train_ds) / (batch_size * grad_accum)))
    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=grad_accum, warmup_steps=warmup, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="auroc",
        fp16=fp16, seed=seed, report_to="none", logging_steps=50)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=load(dev_path), data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=metrics)
    trainer.train()
    final = trainer.evaluate()
    if np.isnan(final.get("eval_loss", 0.0)):
        raise RuntimeError("loss is NaN: fp16 overflow is common with DeBERTa-v3; rerun with fp16=False")
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    return final
