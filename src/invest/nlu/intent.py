"""Query intent classification (the fine-tuned transformer component, section C).

Six intents drive the adaptive retrieval router (retrieval/hybrid.py POLICY):
  lookup        - one fact, one entity, one period          ("What was Apple's net income in fiscal 2024?")
  temporal      - one entity across time / 'when'           ("How did Tesla's revenue change from 2023 to 2024?")
  semantic      - descriptive / explanatory                 ("What risks does NVIDIA describe about export controls?")
  relationship  - links between entities                    ("Which companies rely on TSMC?")
  multi_hop     - combine evidence across entities           ("Which had higher revenue in 2024, Apple or Microsoft?")
  verification  - check consistency of claims / sources     ("Do the sources agree on NVIDIA's FY2025 revenue?")

Model: DistilBERT (Sanh et al., 2019; 66M params, 6 layers) fine-tuned for sequence
classification ([CLS] representation -> linear layer -> softmax, cross-entropy loss).
Justification: queries are short and their intent depends on word order and function
words ("compared with", "which ... or ..."), which bag-of-words baselines model poorly;
a distilled encoder keeps 97% of BERT's GLUE performance at 60% of the size and trains
in minutes on a laptop CPU. Baselines: keyword rules and TF-IDF + logistic regression.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

INTENTS = ["lookup", "temporal", "semantic", "relationship", "multi_hop", "verification"]

_VER = re.compile(r"\b(consistent|contradict\w*|conflict\w*|verify|true|agree|confirm|refute|check|supported by|really|differs? between)\b", re.I)
_REL = re.compile(r"\b(suppl\w*|acqui\w*|competitor\w*|partner\w*|rel(y|ies) on|customer\w*|relationship|connected|manufactur\w*|invest\w* in|depend\w*)\b", re.I)
_MULTI = re.compile(r"\b(which (company|of)|compare|combined|rank|larger|higher|lower|better|difference between|share of|both)\b", re.I)
_TEMP = re.compile(r"\b(change\w*|trend|grow\w*|growth|increase\w*|decrease\w*|evolve\w*|when|year-over-year|since|over the last)\b", re.I)
_METRIC = re.compile(r"\b(revenue|sales|income|earnings|eps|profit|assets|cash|expense|margin)\b", re.I)
_YEAR = re.compile(r"\b(20\d{2}|FY\s?\d{2,4})\b", re.I)


def rule_intent(q: str) -> str:
    """Hand-written keyword baseline (also the fallback when no trained model exists)."""
    if _VER.search(q):
        return "verification"
    if _MULTI.search(q) and (len(re.findall(r"\b(or|and)\b", q)) >= 1 or "which" in q.lower()):
        return "multi_hop"
    if _REL.search(q):
        return "relationship"
    if _TEMP.search(q):
        return "temporal"
    if _METRIC.search(q) and _YEAR.search(q):
        return "lookup"
    return "semantic"


class IntentClassifier:
    def __init__(self, model_dir: str | Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.dir = Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(self.dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.dir).eval()
        self.labels = json.loads((self.dir / "labels.json").read_text())

    def predict(self, q: str) -> dict:
        with self.torch.no_grad():
            enc = self.tok(q, return_tensors="pt", truncation=True, max_length=64)
            p = self.torch.softmax(self.model(**enc).logits, -1)[0]
        i = int(p.argmax())
        return {"label": self.labels[i], "confidence": round(float(p[i]), 3), "method": "distilbert",
                "probs": {l: round(float(x), 3) for l, x in zip(self.labels, p)}}

    def predict_batch(self, qs: list[str]) -> list[str]:
        with self.torch.no_grad():
            enc = self.tok(qs, return_tensors="pt", truncation=True, max_length=64, padding=True)
            p = self.model(**enc).logits.argmax(-1).tolist()
        return [self.labels[i] for i in p]

    @staticmethod
    def maybe_load(model_dir: str | Path):
        try:
            if (Path(model_dir) / "labels.json").exists():
                return IntentClassifier(model_dir)
        except Exception as e:  # torch / transformers missing
            print("intent model not loaded:", e)
        return None


def train_transformer(train: list[dict], dev: list[dict], base_model: str, out_dir: str | Path, epochs: int = 4,
                      lr: float = 5e-5, batch_size: int = 16, seed: int = 13) -> dict:
    """Plain PyTorch fine-tuning loop (no Trainer) so every step is visible and explainable."""
    import random
    import time

    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    lab2id = {l: i for i, l in enumerate(INTENTS)}
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=len(INTENTS), id2label=dict(enumerate(INTENTS)), label2id=lab2id)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    history = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        random.shuffle(train)
        tot = 0.0
        for i in range(0, len(train), batch_size):
            b = train[i:i + batch_size]
            enc = tok([x["text"] for x in b], return_tensors="pt", truncation=True, max_length=64, padding=True)
            y = torch.tensor([lab2id[x["label"]] for x in b])
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(dev), 64):
                enc = tok([x["text"] for x in dev[i:i + 64]], return_tensors="pt", truncation=True, max_length=64, padding=True)
                preds += model(**enc).logits.argmax(-1).tolist()
        acc = float(np.mean([INTENTS[p] == x["label"] for p, x in zip(preds, dev)]))
        history.append({"epoch": ep + 1, "train_loss": round(tot / len(train), 4), "dev_acc": round(acc, 4)})
        print(history[-1])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "labels.json").write_text(json.dumps(INTENTS))
    n_params = sum(p.numel() for p in model.parameters())
    return {"history": history, "train_seconds": round(time.perf_counter() - t0, 1), "n_params": n_params,
            "base_model": base_model}
