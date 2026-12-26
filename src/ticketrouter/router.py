from .ner import extract

TASKS = ("category", "priority", "sentiment")
QUEUES = {"billing": "finance-support", "technical": "tech-support", "account": "identity-support",
          "shipping": "logistics-support"}

def route(bundle: dict, texts: list[str]) -> list[dict]:
    preds = {}
    for t in TASKS:
        m = bundle["models"][t]
        preds[t] = [(m.classes[p.argmax()], float(p.max())) for p in m.predict_proba(texts)]
    results = []
    for i, text in enumerate(texts):
        r = {t: {"label": preds[t][i][0], "confidence": round(preds[t][i][1], 4)} for t in TASKS}
        reasons = [f"low_{t}_confidence" for t in ("category", "priority")
                   if preds[t][i][1] < bundle["thresholds"][t]]
        if preds["priority"][i][0] == "urgent":
            reasons.append("urgent_priority")
        queue = "human-triage" if reasons else QUEUES.get(preds["category"][i][0], "human-triage")
        results.append({**r, "entities": extract(text), "queue": queue,
                        "escalate": bool(reasons), "reasons": reasons})
    return results
