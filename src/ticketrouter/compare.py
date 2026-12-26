import json
from pathlib import Path

print("| model | task | accuracy | macro F1 | coverage | auto accuracy | ms/ticket |\n|---|---|---|---|---|---|---|")
for f in sorted(Path("reports").glob("*.json")):
    r = json.loads(f.read_text())
    for t in ("category","priority","sentiment"):
        m = r[t]
        auto = "n/a" if m["auto_accuracy"] is None else f'{m["auto_accuracy"]:.3f}'
        print(f'| {f.stem} | {t} | {m["accuracy"]:.3f} | {m["macro_f1"]:.3f} | {m["coverage"]:.3f} | {auto} | {r["latency_ms_per_ticket"]:.1f} |')
