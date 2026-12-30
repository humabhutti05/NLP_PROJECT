"""Agent 1: reads folders and extracts week-wise concepts."""
import json, re
from pathlib import Path

def read_file(p: Path) -> str:
    ext = p.suffix.lower()
    if ext in {".txt", ".md", ".py"}:
        return p.read_text(encoding="utf-8", errors="ignore")
    if ext == ".ipynb":
        nb = json.loads(p.read_text(encoding="utf-8"))
        return "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(p).pages)
    if ext == ".docx":
        from docx import Document
        return "\n".join(x.text for x in Document(p).paragraphs)
    if ext == ".pptx":
        from pptx import Presentation
        return "\n".join(s.text_frame.text for sl in Presentation(p).slides
                         for s in sl.shapes if s.has_text_frame)
    return ""

def week_of(p: Path):
    m = re.search(r"week[ _-]?(\d+)", str(p), re.I)
    return int(m.group(1)) if m else None

def count_concepts(text: str, lexicon: dict) -> dict:
    found = {}
    for name, synonyms in lexicon.items():
        terms = sorted([name, *synonyms], key=len, reverse=True)
        pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, terms)) + r")(?!\w)"
        n = len(re.findall(pattern, text, re.I))
        if n:
            found[name] = n
    return found

def index_folder(folder: Path, lexicon: dict):
    docs = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and week_of(p) is not None:
            text = read_file(p)
            if text.strip():
                docs.append({"file": p.name, "week": week_of(p), "text": text,
                             "concepts": count_concepts(text, lexicon)})
            else:
                print(f"WARNING: no text read from {p.name}")
    return docs
