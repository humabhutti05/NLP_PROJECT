"""Agent 2: sequence, course-relevance and Bloom level checks."""
import hashlib, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BLOOM = {
    1: ["define", "list", "recall", "name", "state"],
    2: ["explain", "describe", "summarize", "understand", "discuss"],
    3: ["apply", "implement", "use", "compute", "run"],
    4: ["analyze", "analyse", "compare", "examine", "differentiate"],
    5: ["evaluate", "justify", "assess", "critique"],
    6: ["design", "create", "develop", "build", "propose"],
}

def bloom_level(text: str, objectives_only=False) -> int:
    """Highest level among verbs that start a sentence or bullet."""
    if objectives_only:
        text = "\n".join(l for l in text.splitlines() if l.lower().startswith("objective"))
        text = re.sub(r"(?im)^objective\s*:", "", text)
    starts = re.findall(r"(?:^|[.\n:])\s*(?:[-*\d.)]+\s*)?([A-Za-z]+)", text)
    levels = [lv for lv, verbs in BLOOM.items() for w in starts if w.lower() in verbs]
    return max(levels, default=0)

def status(concept, week, lectures, prerequisites):
    mentions = sum(d["concepts"].get(concept, 0) for d in lectures if d["week"] <= week)
    if mentions >= 2: return "taught"
    if concept in prerequisites: return "assumed prerequisite"
    if mentions == 1: return "only mentioned"
    return "missing"

def check_labs(labs, lectures, prerequisites):
    rows = []
    for lab in labs:
        for c in lab["concepts"]:
            later = [d["week"] for d in lectures if d["week"] > lab["week"] and c in d["concepts"]]
            rows.append({"week": lab["week"], "file": lab["file"], "concept": c,
                         "status": status(c, lab["week"], lectures, prerequisites),
                         "taught_later_in_week": min(later, default="")})
    return rows

def check_course(docs, lectures, threshold=0.08):
    if not docs: return []
    corpus = [d["text"] for d in lectures] + [d["text"] for d in docs]
    X = TfidfVectorizer(stop_words="english").fit_transform(corpus)
    sims = cosine_similarity(X[len(lectures):], X[:len(lectures)]).max(axis=1)
    return [{"file": d["file"], "similarity": round(float(s), 3),
             "verdict": "same course" if s >= threshold else "REVIEW: may be another course"}
            for d, s in zip(docs, sims)]

def check_bloom(labs, lectures):
    out = []
    for lab in labs:
        lec = max((bloom_level(d["text"], True) for d in lectures if d["week"] == lab["week"]), default=0)
        lv = bloom_level(lab["text"])
        flag = "unknown" if not (lec and lv) else ("GAP" if lv - lec > 1 else "ok")
        out.append({"week": lab["week"], "lecture_level": lec, "lab_level": lv, "result": flag})
    return out

def check_submissions(subs, lectures, prerequisites):
    """Flags only. No marks are deducted. File names are hashed."""
    out = []
    for s in subs:
        ahead = [c for c in s["concepts"]
                 if status(c, s["week"], lectures, prerequisites) in ("missing", "only mentioned")]
        week_topics = {c for d in lectures if d["week"] == s["week"] for c in d["concepts"]}
        out.append({"student": "S-" + hashlib.sha256(s["file"].encode()).hexdigest()[:6],
                    "week": s["week"], "not_yet_taught": ", ".join(ahead),
                    "week_concepts_used": ", ".join(week_topics & set(s["concepts"]))})
    return out
