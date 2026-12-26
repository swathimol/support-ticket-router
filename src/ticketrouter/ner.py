"""Rule-based entities (precise for IDs); optional BERT NER for names and organisations."""
import os
import re
from functools import lru_cache

PATTERNS = {"ORDER_ID": r"\bORD-\d{4,}\b", "INVOICE_ID": r"\bINV-\d{3,}\b",
 "EMAIL": r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", "ERROR_CODE": r"\b(?:ERR-\d{3,}|E\d{4})\b",
 "AMOUNT": r"(?:₹|\$|\bRs\.?|\bINR|\bUSD)\s?\d[\d,]*(?:\.\d{1,2})?",
 "DATE": r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", "PHONE": r"(?<![\w-])(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"}

@lru_cache(maxsize=1)
def _bert():
    from transformers import pipeline
    return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

def extract(text: str) -> list[dict]:
    found = [{"label": k, "text": m.group(), "start": m.start(), "end": m.end()}
             for k, p in PATTERNS.items() for m in re.finditer(p, text, re.I)]
    if os.getenv("USE_BERT_NER") == "1":
        found += [{"label": e["entity_group"], "text": text[e["start"]:e["end"]], "start": int(e["start"]),
                   "end": int(e["end"])} for e in _bert()(text) if e["entity_group"] in {"PER","ORG","LOC"}]
    return sorted(found, key=lambda e: e["start"])
