import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from .data import generate
from .models import Baseline, Transformer
from .router import TASKS

def split(df, size, seed):
    a, b = next(GroupShuffleSplit(1, test_size=size, random_state=seed).split(df, groups=df["group"]))
    return df.iloc[a], df.iloc[b]

def pick_threshold(conf, correct, target=0.95):
    """Lowest threshold whose auto-routed validation accuracy meets the target."""
    for t in np.arange(0.60, 0.96, 0.01):
        keep = conf >= t
        if keep.any() and correct[keep].mean() >= target:
            return round(float(t), 2)
    return 0.95

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["baseline","distilbert","bert"], default="baseline")
    ap.add_argument("--data", help="CSV with text,category,priority,sentiment[,group]")
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    df = pd.read_csv(a.data) if a.data else generate()
    if "group" not in df:
        df["group"] = df["text"]
    train, test = split(df, 0.25, 1)  # identical texts (or your groups) never cross splits
    train, val = split(train, 0.2, 2)
    bundle, report = {"models": {}, "thresholds": {}, "backend": a.backend}, {}
    for t in TASKS:
        m = Baseline() if a.backend == "baseline" else Transformer(f"{a.backend}-base-uncased", a.epochs)
        m.fit(train.text.tolist(), train[t].tolist())
        pv, pt = m.predict_proba(val.text.tolist()), m.predict_proba(test.text.tolist())
        classes = np.array(m.classes)
        th = pick_threshold(pv.max(1), classes[pv.argmax(1)] == val[t].to_numpy())
        pred, keep = classes[pt.argmax(1)], pt.max(1) >= th
        report[t] = {"accuracy": accuracy_score(test[t], pred), "macro_f1": f1_score(test[t], pred, average="macro"),
            "threshold": th, "coverage": float(keep.mean()),
            "auto_accuracy": float((pred[keep] == test[t].to_numpy()[keep]).mean()) if keep.any() else None}
        bundle["models"][t], bundle["thresholds"][t] = m, th
    sample = test.text.tolist()[:100]
    start = time.perf_counter()
    for s in sample:
        for t in TASKS:
            bundle["models"][t].predict_proba([s])
    report["latency_ms_per_ticket"] = (time.perf_counter() - start) * 1000 / len(sample)
    Path("models").mkdir(exist_ok=True); Path("reports").mkdir(exist_ok=True)
    joblib.dump(bundle, f"models/{a.backend}.joblib")
    Path(f"reports/{a.backend}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
