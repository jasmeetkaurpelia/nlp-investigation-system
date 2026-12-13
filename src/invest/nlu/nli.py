"""Natural language inference (entailment / contradiction / neutral) with a cross-encoder.

Model: cross-encoder/nli-deberta-v3-xsmall (DeBERTa-v3, 22M backbone params, trained on
SNLI + MultiNLI). A cross-encoder reads premise and hypothesis jointly
([CLS] premise [SEP] hypothesis [SEP]) so attention can align the two texts token by
token; this is what NLI needs, unlike a bi-encoder which compresses each text alone.
Used for: (1) claim verification (does the evidence entail the generated claim?),
(2) textual contradiction detection between evidence passages.

Known weakness (discussed in the failure analysis): NLI models trained on SNLI/MNLI
are poor at numeric reasoning ("$391 million" vs "$319 million" often still
'entailment'), which is why the verifier combines NLI with an explicit numeric check.

`lexical` mode: a token-overlap stand-in used only for offline unit tests.
"""
from __future__ import annotations

from functools import lru_cache

from ..text import tokenize


class NLI:
    def __init__(self, model_name: str):
        self.name = model_name
        if model_name != "lexical":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
            self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[dict]:
        if not pairs:
            return []
        if self.name == "lexical":
            out = []
            for p, h in pairs:
                hp, pp = set(tokenize(h)), set(tokenize(p))
                ov = len(hp & pp) / max(1, len(hp))
                out.append({"entailment": ov, "neutral": 1 - ov, "contradiction": 0.0})
            return out
        res = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                b = pairs[i:i + batch_size]
                enc = self.tok([p for p, _ in b], [h for _, h in b], return_tensors="pt", truncation=True,
                               max_length=512, padding=True)
                probs = self.torch.softmax(self.model(**enc).logits, -1).tolist()
                res += [dict(zip(self.labels, pr)) for pr in probs]
        return res


@lru_cache(maxsize=2)
def get_nli(model_name: str) -> NLI:
    return NLI(model_name)
