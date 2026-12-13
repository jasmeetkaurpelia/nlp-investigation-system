"""Train + evaluate the query-intent classifier (section C) against two baselines.

Data: synthetic queries from templates with FICTIONAL company names (Contoso, Fabrikam ...),
so the training data shares no entities with the evaluation set (which uses the real
companies) -> no leakage. Split is by TEMPLATE: the last 3 templates of every intent are
held out, so the test measures generalisation to unseen phrasings, not memorisation.

Models compared:
  1. rules         - keyword heuristics (invest.nlu.intent.rule_intent)
  2. tfidf_lr      - TF-IDF (word 1-2 grams) + logistic regression
  3. distilbert    - fine-tuned DistilBERT (default; --base-model to try others)
Also reported: accuracy of each model on the intents of the real evaluation queries
(eval/queries.json), which were never used for training or tuning.

Usage: python scripts/train_intent.py [--base-model distilbert-base-uncased] [--epochs 4]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from invest.config import ROOT, load_config
from invest.nlu.intent import INTENTS, rule_intent, train_transformer

COS = ["Contoso", "Fabrikam", "Northwind Traders", "Litware", "Proseware", "Woodgrove Bank", "Tailspin Toys",
       "Adventure Works", "Wingtip Toys", "Coho Vineyard", "Alpine Ski House", "Lucerne Publishing", "Blue Yonder Airlines",
       "Margie's Travel", "Trey Research", "Wide World Importers", "Humongous Insurance", "Fourth Coffee"]
METRICS = ["revenue", "net income", "operating income", "gross profit", "diluted EPS", "R&D expense", "total assets",
           "cash and cash equivalents", "net sales", "earnings"]
TOPICS = ["supply chain disruptions", "export controls", "foreign exchange risk", "climate change", "cybersecurity",
          "competition", "interest rates", "regulation", "artificial intelligence", "inflation", "litigation"]
COMPONENTS = ["chips", "batteries", "displays", "memory", "cloud capacity"]

T = {
    "lookup": [
        "What was {co}'s {m} in fiscal {y}?", "How much {m} did {co} report for FY{y}?", "{co} {m} {y}",
        "Report the {m} of {co} for the fiscal year {y}.", "What were the total {m} for {co} in {y}?",
        "Give me {co}'s {m} for fiscal year {y}.", "What did {co} report as {m} in its {y} annual report?",
        "{m} of {co} in FY{y}?", "Tell me the {m} figure {co} disclosed for {y}.",
        "Find the exact {m} for {co}, fiscal {y}.", "What is the reported {m} of {co} for {y}?",
        "How large was {co}'s {m} in fiscal year {y}?", "What {m} did {co} post in {y}?"],
    "temporal": [
        "How did {co}'s {m} change from {y} to {y2}?", "What is the trend in {co}'s {m} between {y} and {y2}?",
        "Did {co}'s {m} increase or decrease in {y2} compared with {y}?", "By how much did {co}'s {m} grow from fiscal {y} to fiscal {y2}?",
        "When did {co} complete the acquisition of {co2}?", "What happened to {co}'s {m} over the last two fiscal years?",
        "How has {co}'s {m} evolved since {y}?", "What was the year-over-year growth of {co}'s {m} in {y2}?",
        "When did {co} first report {m} above $100 billion?", "Show the change in {m} for {co} between fiscal years {y} and {y2}.",
        "What was the percentage change in {co}'s {m} from {y} to {y2}?", "Was {co}'s {m} higher in {y2} than in {y}?",
        "How did {m} develop at {co} from {y} through {y2}?"],
    "semantic": [
        "What risks does {co} describe regarding {t}?", "How does {co} describe its competitive position?",
        "What does {co} say about {t}?", "Explain {co}'s strategy for {t}.", "Why did {co}'s gross margin change according to management?",
        "What are the main factors affecting {co}'s results?", "Summarize {co}'s discussion of {t}.", "How is {co} exposed to {t}?",
        "What concerns are raised about {t} in {co}'s filings?", "Describe the business model of {co}.",
        "What uncertainties does {co} highlight about {t}?", "What drives demand for {co}'s products?",
        "In what way could {t} hurt {co}'s business?"],
    "relationship": [
        "Which suppliers does {co} depend on?", "What companies did {co} acquire?", "Who are {co}'s main competitors?",
        "Which companies rely on {co2}?", "What is the relationship between {co} and {co2}?", "Who supplies {co} with {c}?",
        "Which firms partner with {co}?", "Is {co2} a customer of {co}?", "Which companies in the corpus are connected to {co2}?",
        "Who manufactures {c} for {co}?", "What partnerships does {co} have?", "Which entities has {co} invested in?",
        "Who does {co} buy {c} from?"],
    "multi_hop": [
        "Which company had higher {m} in fiscal {y}, {co} or {co2}?", "Compare the {m} of {co} and {co2} for {y}.",
        "What is the combined {m} of {co} and {co2} in {y}?", "Which of {co} and {co2} grew {m} faster between {y} and {y2}?",
        "Rank {co} and {co2} by {m} in {y}.", "How much larger was {co}'s {m} than {co2}'s in {y}?",
        "Did {co} or {co2} report the larger {m} for {y}?", "What is the difference between {co}'s and {co2}'s {m} in fiscal {y}?",
        "Which supplier of {co} is also a supplier of {co2}?", "Of the companies that rely on {co2}, which had the highest {m} in {y}?",
        "What share of the combined {m} of {co} and {co2} came from {co} in {y}?", "Who had the better net margin in {y}, {co} or {co2}?",
        "Between {co} and {co2}, whose {m} was bigger in {y}?"],
    "verification": [
        "Is the {m} figure for {co} in the memo consistent with the annual report?", "Do the sources agree on {co}'s {m} for {y}?",
        "Are there conflicting figures for {co}'s {m} in {y}?", "Does the investigation memo contradict the 10-K on {co}'s {m}?",
        "Verify the claim that {co}'s {m} was ${n} million in {y}.", "Is it true that {co} reported {m} of ${n} million for fiscal {y}?",
        "Check whether the reported {m} for {co} differs between documents.", "Which statements about {co}'s {m} conflict?",
        "Is there any contradiction regarding {co}'s {m} in fiscal {y}?", "Was {co}'s {m} really ${n} billion in {y}?",
        "Confirm or refute: {co}'s {m} in {y} was ${n} million.", "Are the memo's numbers for {co} supported by the filings?",
        "Can the memo's statement on {co}'s {m} be trusted?"],
}
N_HOLDOUT = 3


def fill(t: str, rng: random.Random) -> str:
    co, co2 = rng.sample(COS, 2)
    y = rng.randint(2018, 2024)
    s = t.format(co=co, co2=co2, m=rng.choice(METRICS), y=y, y2=y + rng.randint(1, 2), t=rng.choice(TOPICS),
                 c=rng.choice(COMPONENTS), n=f"{rng.randint(10, 400):,}{rng.choice(['', ',000', '.5'])}")
    if rng.random() < 0.15:
        s = s.lower()
    if rng.random() < 0.1:
        s = s.rstrip("?.")
    return s


def make_data(per_template: int = 12, seed: int = 7):
    rng = random.Random(seed)
    train, test = [], []
    for lab, temps in T.items():
        for i, t in enumerate(temps):
            target = test if i >= len(temps) - N_HOLDOUT else train
            for _ in range(per_template):
                target.append({"text": fill(t, rng), "label": lab})
    rng.shuffle(train)
    return train, test


def scores(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score

    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=INTENTS, zero_division=0), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config()
    base = a.base_model or cfg["intent"]["base_model"]
    out_dir = a.out or cfg["intent"]["model_dir"]
    train, test = make_data()
    ddir = ROOT / "data" / "intent"
    ddir.mkdir(parents=True, exist_ok=True)
    for name, d in (("train", train), ("test_heldout_templates", test)):
        (ddir / f"{name}.jsonl").write_text("\n".join(json.dumps(x) for x in d))
    print(f"train={len(train)} test(held-out templates)={len(test)}")
    eval_q = []
    qf = ROOT / "eval" / "queries.json"
    if qf.exists():
        eval_q = [{"text": q["query"], "label": q["intent"]} for q in json.loads(qf.read_text()) if q.get("intent") in INTENTS]

    results = {"n_train": len(train), "n_test": len(test), "n_eval_queries": len(eval_q), "models": {}}
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(max_iter=2000, C=5))
    tfidf.fit([x["text"] for x in train], [x["label"] for x in train])
    import time
    preds = {}
    for name, fn in (("rules", lambda xs: [rule_intent(x) for x in xs]), ("tfidf_lr", lambda xs: list(tfidf.predict(xs)))):
        t0 = time.perf_counter()
        p_test = fn([x["text"] for x in test])
        ms = 1000 * (time.perf_counter() - t0) / len(test)
        results["models"][name] = {"heldout_templates": scores([x["label"] for x in test], p_test), "ms_per_query": round(ms, 3)}
        if eval_q:
            p = fn([x["text"] for x in eval_q])
            results["models"][name]["eval_queries"] = scores([x["label"] for x in eval_q], p)
            preds[name] = p
    # transformer: a small dev split carved from TRAIN templates is used for epoch monitoring only
    dev = train[: len(train) // 10]
    info = train_transformer(train[len(train) // 10:], dev, base, out_dir, epochs=a.epochs)
    from invest.nlu.intent import IntentClassifier

    clf = IntentClassifier(out_dir)
    t0 = time.perf_counter()
    p_test = clf.predict_batch([x["text"] for x in test])
    ms = 1000 * (time.perf_counter() - t0) / len(test)
    key = Path(base).name
    results["models"][key] = {"heldout_templates": scores([x["label"] for x in test], p_test), "ms_per_query_batched": round(ms, 3),
                              **info}
    if eval_q:
        p = clf.predict_batch([x["text"] for x in eval_q])
        results["models"][key]["eval_queries"] = scores([x["label"] for x in eval_q], p)
        preds[key] = p
        from sklearn.metrics import confusion_matrix

        results["confusion_eval_queries"] = {"labels": INTENTS, key: confusion_matrix([x["label"] for x in eval_q], p, labels=INTENTS).tolist()}
        results["errors_eval_queries"] = [{"query": x["text"], "gold": x["label"], **{m: preds[m][i] for m in preds}}
                                          for i, x in enumerate(eval_q) if any(preds[m][i] != x["label"] for m in preds)]
    (ROOT / "results").mkdir(exist_ok=True)
    out = ROOT / "results" / f"intent_results_{key}.json"
    out.write_text(json.dumps(results, indent=1))
    print(json.dumps({m: {k: v for k, v in r.items() if k in ("heldout_templates", "eval_queries")} for m, r in results["models"].items()}, indent=1))
    print("->", out)


if __name__ == "__main__":
    sys.exit(main())
