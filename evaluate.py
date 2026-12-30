"""Compares keyword baseline with the system on 'gap' detection (run main.py first)."""
import csv, json
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support
from agents.indexer import index_folder

def load(p):
    return {(int(r["week"]), r["concept"]): r["status"] for r in csv.DictReader(open(p, encoding="utf-8"))}

gold, pred = load("sample_data/gold.csv"), load("outputs/alignment.csv")
cfg = json.loads(Path("config/course.json").read_text())
plain = {c: [] for c in cfg["concepts"]}            # no synonyms
lec = index_folder(Path("sample_data/lectures"), plain)
lab = index_folder(Path("sample_data/labs"), plain)
base = {(l["week"], c): "taught" if any(c in d["concepts"] for d in lec if d["week"] <= l["week"]) else "missing"
        for l in lab for c in l["concepts"]}

is_gap = lambda s: s in ("missing", "only mentioned")
y = [is_gap(v) for v in gold.values()]
for name, p in [("keyword baseline", base), ("system", pred)]:
    yhat = [is_gap(p.get(k, "not detected")) for k in gold]
    P, R, F, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    print(f"{name:18} precision={P:.2f} recall={R:.2f} F1={F:.2f}")
