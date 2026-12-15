"""Parse resume text into structured fields: jobs (title, start, end, description), skills,
education year, and claimed years of experience. Uses regular expressions for the dataset's
date/entry layout and spaCy noun chunks for skill phrases."""
import re
from functools import lru_cache

import spacy

from common import CURRENT_YM, MONTH_IDX, clean_ws

MON = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
DATE = rf"(?:{MON}\s+\d{{4}}|\d{{1,2}}/\d{{4}}|\d{{4}})"
END = rf"(?:{DATE}|Current|Present|current|present)"
# "<title>   <start>   to   <end>   Company Name ..." -- title is the text right before the date.
JOB_RE = re.compile(rf"(?P<start>{DATE})\s+(?:to|-|–)\s+(?P<end>{END})")
SECTION_RE = re.compile(r"\s{2,}(Skills|Highlights|Qualifications|Technical Skills|Core Qualifications|Skill Highlights)\s{2,}", re.I)
EDU_RE = re.compile(r"\s{2,}(Education(?: and Training)?|Education and Certifications)\s{2,}", re.I)
CLAIM_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs)(?:'|’)?\s+(?:of\s+)?(?:\w+\s+){0,3}?experience", re.I)
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")

_nlp = None


def nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    return _nlp


def to_ym(s: str, is_end=False):
    s = s.strip()
    if s.lower() in ("current", "present"):
        return CURRENT_YM
    m = re.match(r"([A-Za-z]{3})[a-z]*\.?\s+(\d{4})", s)
    if m and m.group(1).lower() in MONTH_IDX:
        return int(m.group(2)) * 12 + MONTH_IDX[m.group(1).lower()]
    m = re.match(r"(\d{1,2})/(\d{4})", s)
    if m:
        return int(m.group(2)) * 12 + max(0, min(11, int(m.group(1)) - 1))
    m = re.match(r"(\d{4})", s)
    if m:
        return int(m.group(1)) * 12 + (11 if is_end else 0)
    return None


CHUNK_RE = re.compile(r"(?:(?!\s{3,}|\n).)+")
PLACEHOLDER_RE = re.compile(r"(?:Company Name|City|State|[\s,－–\-:|])+")
COMPANY_RE = re.compile(r"Company Name\s*[－–\-]?\s*(City\s*,\s*State)?|City\s*,\s*State")


def _chunks(region, a, b):
    """Non-empty chunks (separated by 3+ spaces or newline) of region[a:b] with absolute positions."""
    out = []
    for m in CHUNK_RE.finditer(region, a, b):
        s = m.group().strip()
        if s:
            st = m.start() + (len(m.group()) - len(m.group().lstrip()))
            out.append((st, st + len(s), s))
    return out


def _is_ph(c):
    return PLACEHOLDER_RE.fullmatch(c) is not None


def _title_like(c):
    return (2 <= len(c) <= 90 and len(c.split()) <= 10 and not c.endswith(".") and re.search("[A-Za-z]", c)
            and not _is_ph(c) and not JOB_RE.search(c))


def parse_jobs(text: str):
    """Return list of job dicts in document order (usually most recent first)."""
    exp_start = re.search(r"\s{2,}(Experience|Work History|Professional Experience|Employment History|Work Experience)\s{2,}", text, re.I)
    lo = exp_start.end() if exp_start else 0
    edu = EDU_RE.search(text, lo)
    hi = edu.start() if edu else len(text)
    region = text[:hi]
    matches = list(JOB_RE.finditer(region, lo))
    if not matches:
        return []
    bounds = [m.start() for m in matches[1:]] + [hi]
    prevb = [lo] + [m.end() for m in matches[:-1]]
    info = []
    for m, nb, pb in zip(matches, bounds, prevb):
        before = _chunks(region, pb, m.start())
        after = _chunks(region, m.end(), nb)
        b_ph = bool(before) and _is_ph(before[-1][2])
        b_title = bool(before) and _title_like(before[-1][2])
        a_first = next((c for c in after if not _is_ph(c[2])), None)
        a_title = a_first is not None and _title_like(a_first[2]) and len(a_first[2].split()) <= 8
        info.append((before, after, b_ph, b_title, a_first, a_title))
    # Layout vote: title after the date when the chunk before the date is a placeholder
    # ("Company Name  Jan 2010 to ...  Title") or is rarely title-like.
    votes_after = sum(1 for _, _, bph, bt, _, at in info if at and (bph or not bt))
    votes_before = sum(1 for _, _, bph, bt, _, at in info if bt and not bph)
    title_after = votes_after > votes_before
    jobs = []
    for m, nb, (before, after, bph, bt, a_first, at) in zip(matches, bounds, info):
        s, e = to_ym(m.group("start")), to_ym(m.group("end"), is_end=True)
        if s is None or e is None:
            continue
        if title_after and a_first is not None:
            title, tpos = a_first[2], a_first[0]
            d0 = a_first[1]
        elif bt:
            title, tpos = before[-1][2], before[-1][0]
            d0 = m.end()
        else:
            title, tpos, d0 = "", None, m.end()
        # description ends where the next job's header begins: its title (layout A) and any
        # placeholder chunks ("Company Name", "City , State") directly before the next date.
        d1 = nb
        if nb < hi:
            tail = _chunks(region, d0, nb)
            if not title_after and tail and _title_like(tail[-1][2]):
                d1 = tail.pop()[0]
            while tail and _is_ph(tail[-1][2]):
                d1 = tail.pop()[0]
        jobs.append({"title": clean_ws(title).strip(" ,|-")[:80], "raw_title": title, "title_pos": tpos, "start": s, "end": e,
                     "desc": clean_ws(COMPANY_RE.sub(" ", text[d0:d1])), "span": (m.start(), m.end()),
                     "desc_span": (d0, d1)})
    return jobs


def skills_section(text: str):
    m = SECTION_RE.search(text)
    if not m:
        return ""
    rest = text[m.end():]
    stop = re.search(r"\s{3,}(Experience|Education|Accomplishments|Work History|Certifications|Summary|Interests|Additional Information)\s{2,}", rest, re.I)
    return rest[: stop.start() if stop else 1500]


@lru_cache(maxsize=None)
def _skill_phrases(section: str):
    if not section.strip():
        return ()
    parts = [p.strip(" .;:") for p in re.split(r",|;|\s{2,}|\n|•|\|", section) if p.strip(" .;:")]
    phrases = []
    for p in parts:
        if len(p.split()) <= 4:
            phrases.append(p.lower())
        else:  # longer fragments: split into noun chunks with spaCy
            phrases.extend(nc.text.lower() for nc in nlp()(p[:300]).noun_chunks if len(nc.text) > 2)
    return tuple(dict.fromkeys(ph for ph in phrases if 2 < len(ph) < 40))


def parse(text: str):
    jobs = parse_jobs(text)
    skills = list(_skill_phrases(skills_section(text)))
    edu = EDU_RE.search(text)
    edu_years = [int(y) for y in YEAR_RE.findall(text[edu.end(): edu.end() + 600])] if edu else []
    claims = [int(c) for c in CLAIM_RE.findall(text[:1500])]
    return {"jobs": jobs, "skills": skills, "edu_year": min(edu_years) if edu_years else None,
            "claimed_years": max(claims) if claims else None}
