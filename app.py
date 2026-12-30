"""Web dashboard server for the Bloom-Aware Lecture-Lab Alignment Verifier.

Uses only the Python standard library plus the existing project pipeline.
Run:
    .venv\\Scripts\\python.exe app.py
"""
import argparse
import base64
import csv
import io
import json
import mimetypes
import os
import re
import tempfile
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from sklearn.metrics import precision_recall_fscore_support

from agents import alignment as al
from agents.indexer import index_folder
from agents.remedial import handout

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
CONFIG_PATH = BASE_DIR / "config" / "course.json"
SAMPLE_DATA = BASE_DIR / "sample_data"
OUT_DIR = BASE_DIR / "outputs"

MAX_BODY_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTS = {".txt", ".md", ".py", ".ipynb", ".pdf", ".docx", ".pptx"}
DOWNLOAD_WHITELIST = {
    "alignment.csv",
    "course_check.csv",
    "bloom.csv",
    "submissions.csv",
    "recap_sheet.md",
}

BLOOM_NAMES = {
    0: "Unknown",
    1: "Remember",
    2: "Understand",
    3: "Apply",
    4: "Analyze",
    5: "Evaluate",
    6: "Create",
}


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def save_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        if cols:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def list_data_files(data_dir: Path) -> dict:
    result = {}
    for bucket in ("lectures", "labs", "submissions"):
        folder = data_dir / bucket
        files = []
        if folder.exists():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
                    rel = p.relative_to(folder).as_posix()
                    files.append({
                        "name": p.name,
                        "path": rel,
                        "size": p.stat().st_size,
                    })
        result[bucket] = files
    return result


def evaluate_against_gold(alignment_rows: list[dict], cfg: dict) -> dict | None:
    gold_path = SAMPLE_DATA / "gold.csv"
    if not gold_path.exists():
        return None
    gold = {
        (int(r["week"]), r["concept"]): r["status"]
        for r in csv.DictReader(open(gold_path, encoding="utf-8"))
    }
    if not gold:
        return None
    pred = {(int(r["week"]), r["concept"]): r["status"] for r in alignment_rows}
    plain = {c: [] for c in cfg["concepts"]}
    lec = index_folder(SAMPLE_DATA / "lectures", plain)
    lab = index_folder(SAMPLE_DATA / "labs", plain)
    base = {
        (l["week"], c): (
            "taught"
            if any(c in d["concepts"] for d in lec if d["week"] <= l["week"])
            else "missing"
        )
        for l in lab
        for c in l["concepts"]
    }
    is_gap = lambda s: s in ("missing", "only mentioned")
    y = [is_gap(v) for v in gold.values()]
    metrics = []
    for name, p in [("keyword baseline", base), ("system", pred)]:
        yhat = [is_gap(p.get(k, "not detected")) for k in gold]
        P, R, F, _ = precision_recall_fscore_support(
            y, yhat, average="binary", zero_division=0
        )
        metrics.append({
            "model": name,
            "precision": round(float(P), 2),
            "recall": round(float(R), 2),
            "f1": round(float(F), 2),
        })
    return {"gold_count": len(gold), "metrics": metrics}


def build_summary(reports: dict, lectures: list, labs: list, subs: list) -> dict:
    align = reports["alignment"]
    total = len(align)
    counts = {
        "taught": 0,
        "assumed prerequisite": 0,
        "only mentioned": 0,
        "missing": 0,
    }
    for r in align:
        s = r.get("status", "")
        counts[s] = counts.get(s, 0) + 1
    gaps = counts["only mentioned"] + counts["missing"]
    bloom_gaps = sum(1 for r in reports["bloom"] if r.get("result") == "GAP")
    off_course = sum(
        1 for r in reports["course_check"] if "REVIEW" in r.get("verdict", "")
    )
    flagged_subs = sum(
        1 for r in reports["submissions"] if r.get("not_yet_taught", "").strip()
    )
    coverage = round(((counts["taught"] + counts["assumed prerequisite"]) / total) * 100) if total else 0
    return {
        "total_checks": total,
        "taught": counts["taught"],
        "prerequisites": counts["assumed prerequisite"],
        "only_mentioned": counts["only mentioned"],
        "missing": counts["missing"],
        "gaps": gaps,
        "coverage_pct": coverage,
        "bloom_gaps": bloom_gaps,
        "off_course": off_course,
        "flagged_subs": flagged_subs,
        "lecture_count": len(lectures),
        "lab_count": len(labs),
        "submission_count": len(subs),
    }


def serialize_docs(docs: list[dict]) -> list[dict]:
    return [
        {"file": d["file"], "week": d["week"], "concepts": d["concepts"]}
        for d in docs
    ]


def run_pipeline(
    data_dir: Path,
    cfg: dict,
    save_outputs: bool = True,
    include_eval: bool = False,
) -> dict:
    lex = cfg.get("concepts", {})
    pre = set(cfg.get("prerequisites", []))

    lectures = index_folder(data_dir / "lectures", lex)
    labs = index_folder(data_dir / "labs", lex)
    subs = (
        index_folder(data_dir / "submissions", lex)
        if (data_dir / "submissions").exists()
        else []
    )
    if not lectures and not labs:
        raise ValueError(
            "No readable text was extracted from either Lectures or Labs. "
            "Make sure files are not scanned/image-only PDFs and are valid .txt, .md, .py, .ipynb, .pdf, .docx, or .pptx files."
        )
    if not lectures:
        raise ValueError(
            "No readable text could be read from your Lecture file(s). "
            "Check that it is not an empty or scanned image-only PDF."
        )
    if not labs:
        raise ValueError(
            "No readable text could be read from your Lab file(s). "
            "Check that it is not an empty or scanned image-only PDF."
        )

    rows = al.check_labs(labs, lectures, pre)
    course_rows = al.check_course(labs + subs, lectures)
    bloom_rows = al.check_bloom(labs, lectures)
    sub_rows = al.check_submissions(subs, lectures, pre)
    recap_md = handout(rows, lectures, lex)

    reports = {
        "alignment": rows,
        "course_check": course_rows,
        "bloom": bloom_rows,
        "submissions": sub_rows,
    }

    if save_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        save_csv(
            OUT_DIR / "alignment.csv",
            rows,
            ["week", "file", "concept", "status", "taught_later_in_week"],
        )
        save_csv(
            OUT_DIR / "course_check.csv",
            course_rows,
            ["file", "similarity", "verdict"],
        )
        save_csv(
            OUT_DIR / "bloom.csv",
            bloom_rows,
            ["week", "lecture_level", "lab_level", "result"],
        )
        save_csv(
            OUT_DIR / "submissions.csv",
            sub_rows,
            ["student", "week", "not_yet_taught", "week_concepts_used"],
        )
        (OUT_DIR / "recap_sheet.md").write_text(recap_md, encoding="utf-8")

    evaluation = evaluate_against_gold(rows, cfg) if include_eval else None
    summary = build_summary(reports, lectures, labs, subs)

    warnings = []
    if summary["total_checks"] == 0:
        warnings.append(
            "Files were read successfully, but none of the concepts in Course Config matched your lab text. "
            "Open the 'Course Config' tab to add topics from your course (with synonyms)."
        )

    return {
        "summary": summary,
        "reports": reports,
        "recap_sheet": recap_md,
        "evaluation": evaluation,
        "warnings": warnings,
        "bloom_names": BLOOM_NAMES,
        "indexed": {
            "lectures": serialize_docs(lectures),
            "labs": serialize_docs(labs),
            "submissions": serialize_docs(subs),
        },
        "saved_to_outputs": save_outputs,
    }


def validate_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a JSON object.")
    prereqs = cfg.get("prerequisites", [])
    concepts = cfg.get("concepts", {})
    if not isinstance(prereqs, list) or not all(isinstance(x, str) for x in prereqs):
        raise ValueError("'prerequisites' must be a list of strings.")
    if not isinstance(concepts, dict):
        raise ValueError("'concepts' must be an object mapping concept names to synonym lists.")
    clean_concepts = {}
    for k, v in concepts.items():
        key = str(k).strip()
        if not key:
            continue
        if not isinstance(v, list):
            raise ValueError(f"Synonyms for '{key}' must be a list of strings.")
        clean_concepts[key] = [str(s).strip() for s in v if str(s).strip()]
    if not clean_concepts:
        raise ValueError("Add at least one concept to the configuration.")
    clean_prereqs = [p.strip() for p in prereqs if p.strip()]
    return {"prerequisites": clean_prereqs, "concepts": clean_concepts}


def sanitize_filename(name: str) -> str:
    # Strip any directory components; preserve only the safe filename.
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip()
    if not base or base in (".", ".."):
        raise ValueError(f"Invalid filename: {name!r}")
    return base


def detect_week_number(name: str) -> int | None:
    patterns = [
        r"\b(?:week|wk)[ _-]?(\d+)\b",
        r"(?:week|wk)[ _-]?(\d+)",
        r"(?:lecture|lec|lab|module|unit|chapter|ch|session|class|assignment)[ _-]?(\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, name, re.I)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 52:
                return n
    return None


def write_uploaded_files(root: Path, payload_files: dict) -> tuple[dict, dict]:
    """Save uploaded files with guaranteed weekN prefixes so indexer.week_of() always works.

    Returns (counts_by_bucket, stored_name_to_display_name).
    """
    counts = {}
    display_map = {}
    for bucket in ("lectures", "labs", "submissions"):
        target = root / bucket
        target.mkdir(parents=True, exist_ok=True)
        items = payload_files.get(bucket, []) or []
        saved = 0
        for item in items:
            raw_name = item.get("name", "")
            content_b64 = item.get("content_b64", "")
            fname = sanitize_filename(raw_name)
            ext = Path(fname).suffix.lower()
            if ext not in ALLOWED_EXTS:
                raise ValueError(
                    f"Unsupported file type '{ext}' for '{fname}'. Allowed: {', '.join(sorted(ALLOWED_EXTS))}"
                )
            data = base64.b64decode(content_b64, validate=True)

            raw_week = item.get("week")
            try:
                week = int(raw_week) if raw_week not in (None, "") else (detect_week_number(fname) or 1)
            except (TypeError, ValueError):
                week = detect_week_number(fname) or 1
            week = max(1, min(52, week))

            # Always encode the chosen week in a parent folder `weekN/` so the user's
            # selected week overrides any number inside the filename cleanly.
            week_dir = target / f"week{week}"
            week_dir.mkdir(parents=True, exist_ok=True)
            out_path = week_dir / fname
            idx = 1
            while out_path.exists():
                out_path = week_dir / f"{Path(fname).stem}_{idx}{ext}"
                idx += 1
            out_path.write_bytes(data)
            display_map[out_path.name] = fname
            saved += 1
        counts[bucket] = saved
    return counts, display_map


class VerifierHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[app] {self.address_string()} - {format % args}", flush=True)

    def _send_json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, body: bytes, content_type: str, download_name: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_BODY_BYTES:
            raise ValueError("Payload too large (max 25 MB).")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI file missing."})
                return
            self._send_bytes(
                HTTPStatus.OK,
                index_file.read_bytes(),
                "text/html; charset=utf-8",
            )
            return

        if path == "/api/state":
            try:
                cfg = load_config()
                state = {
                    "config": cfg,
                    "sample_files": list_data_files(SAMPLE_DATA),
                    "has_gold": (SAMPLE_DATA / "gold.csv").exists(),
                    "bloom_names": BLOOM_NAMES,
                    "allowed_exts": sorted(ALLOWED_EXTS),
                }
                if (OUT_DIR / "alignment.csv").exists():
                    align = read_csv_rows(OUT_DIR / "alignment.csv")
                    course = read_csv_rows(OUT_DIR / "course_check.csv")
                    bloom = read_csv_rows(OUT_DIR / "bloom.csv")
                    subs = read_csv_rows(OUT_DIR / "submissions.csv")
                    for r in align:
                        r["week"] = int(r["week"]) if r.get("week") else 0
                    for r in course:
                        r["similarity"] = float(r["similarity"]) if r.get("similarity") else 0.0
                    for r in bloom:
                        r["week"] = int(r["week"]) if r.get("week") else 0
                        r["lecture_level"] = int(r["lecture_level"]) if r.get("lecture_level") else 0
                        r["lab_level"] = int(r["lab_level"]) if r.get("lab_level") else 0
                    for r in subs:
                        r["week"] = int(r["week"]) if r.get("week") else 0
                    recap_path = OUT_DIR / "recap_sheet.md"
                    recap_md = recap_path.read_text(encoding="utf-8") if recap_path.exists() else ""
                    reports = {
                        "alignment": align,
                        "course_check": course,
                        "bloom": bloom,
                        "submissions": subs,
                    }
                    lectures = index_folder(SAMPLE_DATA / "lectures", cfg["concepts"])
                    labs = index_folder(SAMPLE_DATA / "labs", cfg["concepts"])
                    sub_docs = index_folder(SAMPLE_DATA / "submissions", cfg["concepts"])
                    state["latest"] = {
                        "mode": "sample",
                        "summary": build_summary(reports, lectures, labs, sub_docs),
                        "reports": reports,
                        "recap_sheet": recap_md,
                        "evaluation": evaluate_against_gold(align, cfg),
                        "indexed": {
                            "lectures": serialize_docs(lectures),
                            "labs": serialize_docs(labs),
                            "submissions": serialize_docs(sub_docs),
                        },
                    }
                self._send_json(HTTPStatus.OK, state)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        if path.startswith("/api/download/"):
            fname = path[len("/api/download/"):]
            if fname not in DOWNLOAD_WHITELIST:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
                return
            fpath = OUT_DIR / fname
            if not fpath.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Report not generated yet."})
                return
            ctype = mimetypes.guess_type(fname)[0] or "text/plain; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, fpath.read_bytes(), ctype, download_name=fname)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/config":
            try:
                body = self._read_json()
                clean = validate_config(body)
                CONFIG_PATH.write_text(json.dumps(clean, indent=2), encoding="utf-8")
                self._send_json(HTTPStatus.OK, {"ok": True, "config": clean})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        if path == "/api/run":
            try:
                body = self._read_json()
                mode = body.get("mode", "sample")
                cfg = validate_config(body["config"]) if "config" in body and body["config"] else load_config()
                save_outputs = bool(body.get("save_outputs", True))
                if body.get("save_config"):
                    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

                if mode == "custom":
                    files_payload = body.get("files") or {}
                    with tempfile.TemporaryDirectory(prefix="llv_") as tmp:
                        tmp_path = Path(tmp)
                        counts, _ = write_uploaded_files(tmp_path, files_payload)
                        if not counts["lectures"] or not counts["labs"]:
                            missing = []
                            if not counts["lectures"]:
                                missing.append("at least 1 Lecture file")
                            if not counts["labs"]:
                                missing.append("at least 1 Lab file")
                            raise ValueError(
                                "Please upload " + " and ".join(missing) + " before running."
                            )
                        result = run_pipeline(
                            tmp_path,
                            cfg,
                            save_outputs=save_outputs,
                            include_eval=False,
                        )
                        result["mode"] = "custom"
                else:
                    result = run_pipeline(
                        SAMPLE_DATA,
                        cfg,
                        save_outputs=save_outputs,
                        include_eval=True,
                    )
                    result["mode"] = "sample"

                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})


def main():
    ap = argparse.ArgumentParser(description="Lecture-Lab Continuity Verifier Web App")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), VerifierHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Lecture-Lab Continuity Verifier running at {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
