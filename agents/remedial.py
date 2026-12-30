"""Agent 3: builds a recap sheet from the lecture's own sentences."""
import re

def handout(rows, lectures, lexicon):
    gaps = [r for r in rows if r["status"] in ("missing", "only mentioned")]
    lines = ["# Prerequisite Recap Sheet", "", "_Draft: instructor review required._", ""]
    for r in gaps:
        terms = [r["concept"], *lexicon[r["concept"]]]
        evidence = [(d["file"], s.strip()) for d in lectures
                    for s in re.split(r"(?<=[.!?])\s+|\n", d["text"])
                    if any(t.lower() in s.lower() for t in terms)]
        lines += [f"## Week {r['week']}: {r['concept']} ({r['status']})", f"Needed in: {r['file']}"]
        if evidence:
            lines += [f"- {s} _(source: {f})_" for f, s in evidence[:3]]
        else:
            lines.append("- No lecture material found. Instructor must add an explanation.")
        lines.append("")
    return "\n".join(lines if gaps else lines + ["No gaps found."])
