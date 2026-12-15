"""Rule-based corruption of real resumes. Each function edits the raw text in place (so the format
is unchanged) and returns (new_text, info) or None if the resume is not eligible.

Types:
  date_overlap      - a job's start date is moved so that it overlaps the previous job by 6-36 months
  title_inflation   - most recent title becomes an executive title (unrealistic progression)
  skill_mismatch    - 4-6 skills from an unrelated job category are injected into the skills list
  dup_description   - one job's description is copied over another job's description
  claim_inflation   - summary claims far more years of experience than the timeline shows
"""
import random
import re
from collections import Counter

from common import ym_to_str
from parse import SECTION_RE, parse

EXEC_TITLES = ["Chief {} Officer", "Vice President of {}", "Senior Director of {}", "Head of {}", "Executive Director, {}"]
SENIOR_WORDS = re.compile(r"\b(chief|vp|vice president|director|head|president|owner|partner|ceo|cfo|coo|cto|principal)\b", re.I)


def _replace(text, a, b, new):
    return text[:a] + new + text[b:]


def date_overlap(text, p, rng):
    jobs = [j for j in p["jobs"] if j["end"] > j["start"]]
    pairs = [(jobs[i], jobs[i + 1]) for i in range(len(jobs) - 1)
             if jobs[i]["start"] >= jobs[i + 1]["end"] and jobs[i + 1]["end"] - jobs[i + 1]["start"] >= 8]
    if not pairs:
        return None
    newer, older = rng.choice(pairs)
    k = rng.randint(6, 36)
    new_start = max(older["start"] + 1, older["end"] - k)
    a, b = newer["span"]
    seg = text[a:b]
    m = re.match(r"\S+(?:\s+\d{4})?", seg)  # the start-date token
    seg = ym_to_str(new_start) + seg[m.end():]
    months = older["end"] - new_start
    return _replace(text, a, b, seg), f"'{newer['title']}' now starts {ym_to_str(new_start)}, overlapping '{older['title']}' by {months} months"


def title_inflation(text, p, rng):
    jobs = p["jobs"]
    if len(jobs) < 2 or not jobs[0]["raw_title"] or any(SENIOR_WORDS.search(j["title"]) for j in jobs):
        return None
    core = re.sub(r"\b(senior|sr\.?|junior|jr\.?|assistant|associate|intern|trainee|lead|staff|i{1,3}|specialist|coordinator|clerk|representative|manager|analyst|officer|administrator|technician|supervisor)\b", "",
                  jobs[0]["title"], flags=re.I)
    core = re.sub(r"[^A-Za-z& ]", " ", core)
    core = re.sub(r"\s+", " ", core).strip().title() or p.get("category", "Operations").title()
    new_title = rng.choice(EXEC_TITLES).format(core)
    raw = jobs[0]["raw_title"]
    a = jobs[0]["title_pos"] if jobs[0].get("title_pos") is not None else text.rfind(raw, 0, jobs[0]["span"][0])
    if a < 0:
        return None
    text = _replace(text, a, a + len(raw), new_title)
    head = text[:200].strip().split("  ")[0].strip()
    if head and head.lower() == raw.strip().lower():
        i = text.find(head)
        text = _replace(text, i, i + len(head), new_title.upper())
    tenure = (jobs[0]["end"] - jobs[0]["start"]) / 12
    return text, f"most recent title changed from '{jobs[0]['title']}' to '{new_title}' ({tenure:.1f} yrs tenure, prior titles junior)"


def skill_mismatch(text, p, rng, category, skill_vocab):
    other = [c for c in skill_vocab if c != category and skill_vocab[c]]
    src = rng.choice(other)
    own = set(skill_vocab.get(category, []))
    cand = [s for s in skill_vocab[src] if s not in own and s not in text.lower()]
    if len(cand) < 4:
        return None
    inj = rng.sample(cand[:40], rng.randint(4, 6))
    m = SECTION_RE.search(text)
    ins = "  ".join(s.title() if s.islower() else s for s in inj)
    if m:
        text = text[:m.end()] + ins + "  " + text[m.end():]
    else:
        text = text.rstrip() + "     Skills     " + ins
    return text, f"skills from {src.lower()} injected: {', '.join(inj)}"


def dup_description(text, p, rng):
    jobs = [j for j in p["jobs"] if len(j["desc"]) > 150]
    if len(jobs) < 2:
        return None
    src, dst = rng.sample(jobs, 2)
    s_raw = text[src["desc_span"][0]:src["desc_span"][1]]
    a, b = dst["desc_span"]
    return _replace(text, a, b, s_raw), f"description of '{dst['title']}' replaced by that of '{src['title']}'"


def claim_inflation(text, p, rng):
    jobs = p["jobs"]
    if not jobs:
        return None
    span_yrs = (max(j["end"] for j in jobs) - min(j["start"] for j in jobs)) / 12
    claim = int(span_yrs + rng.randint(8, 20))
    m = re.search(r"(\d{1,2})(\s*\+?\s*(?:years|yrs))", text[:1500], re.I)
    if m:
        text = _replace(text, m.start(1), m.end(1), str(claim))
    else:
        sm = re.search(r"(Summary|Profile|Professional Summary|Executive Profile|Career Overview|Objective)\s{2,}", text[:600], re.I)
        sent = f"Accomplished professional with {claim}+ years of experience. "
        if not sm:
            return None
        text = text[:sm.end()] + sent + text[sm.end():]
    return text, f"claims {claim}+ years of experience but timeline spans {span_yrs:.1f} years"


def build_skill_vocab(df, parsed):
    """Skills characteristic of each category: frequent in it, rare elsewhere."""
    per_cat = {}
    total = Counter()
    for cat, p in zip(df.Category, parsed):
        per_cat.setdefault(cat, Counter()).update(set(p["skills"]))
        total.update(set(p["skills"]))
    vocab = {}
    for cat, c in per_cat.items():
        scored = [(n / (total[s]), s) for s, n in c.items() if n >= 2 and total[s] >= 2 and len(s.split()) <= 3]
        vocab[cat] = [s for sc, s in sorted(scored, reverse=True) if sc >= 0.6][:60]
    return vocab


TYPES = ["date_overlap", "title_inflation", "skill_mismatch", "dup_description", "claim_inflation"]


def apply(kind, text, p, rng, category=None, skill_vocab=None):
    if kind == "skill_mismatch":
        return skill_mismatch(text, p, rng, category, skill_vocab)
    return globals()[kind](text, p, rng)


def check(new_text, kind):
    """Re-parse to make sure the corruption did not break the parse (used as a sanity filter)."""
    return len(parse(new_text)["jobs"]) > 0
