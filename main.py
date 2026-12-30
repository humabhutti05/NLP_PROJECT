import argparse, csv, json
from pathlib import Path
from agents.indexer import index_folder
from agents import alignment as al
from agents.remedial import handout

def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def main():
    ap = argparse.ArgumentParser(description="Lecture-to-Lab Continuity Verifier")
    ap.add_argument("--data", default="sample_data")
    ap.add_argument("--config", default="config/course.json")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    lex, pre = cfg["concepts"], set(cfg["prerequisites"])
    data, out = Path(a.data), Path(a.out); out.mkdir(exist_ok=True)

    lectures = index_folder(data / "lectures", lex)
    labs = index_folder(data / "labs", lex)
    subs = index_folder(data / "submissions", lex)
    if not lectures or not labs:
        raise SystemExit("Need files with 'weekN' in the name inside lectures/ and labs/")

    rows = al.check_labs(labs, lectures, pre)
    reports = {"alignment": rows, "course_check": al.check_course(labs + subs, lectures),
               "bloom": al.check_bloom(labs, lectures),
               "submissions": al.check_submissions(subs, lectures, pre)}
    for name, r in reports.items():
        save(out / f"{name}.csv", r)
        print(f"\n== {name} ==")
        for x in r: print("  " + " | ".join(str(v) for v in x.values()))
    (out / "recap_sheet.md").write_text(handout(rows, lectures, lex), encoding="utf-8")
    print(f"\nReports saved in {out}/")

if __name__ == "__main__":
    main()