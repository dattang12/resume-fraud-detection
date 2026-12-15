"""Feature extraction.

consistency_features(): career-consistency signals computed from the parsed resume, each paired with
  a human-readable explanation used by the rules checker and in the final report of a flagged resume.
stylometry(): writing-style statistics computed on the first TEXT_CHARS characters.
"""
import re
from itertools import combinations

import numpy as np

from common import CURRENT_YM, ym_to_str
from parse import parse

TEXT_CHARS = 2500  # all text-based features look only at the beginning, to limit length confounds

LEVELS = [  # (level, pattern) - first match from the top wins
    (5, r"\b(chief|ceo|cfo|coo|cto|cio|president|vice president|vp|svp|evp|founder|owner|partner)\b"),
    (4, r"\b(director|head of|executive director|principal)\b"),
    (3, r"\b(senior manager|manager|lead|supervisor|superintendent)\b"),
    (2, r"\b(senior|sr\.?|specialist|analyst|engineer|consultant|officer|administrator|accountant|chef|teacher|nurse)\b"),
    (1, r"\b(assistant|associate|clerk|representative|coordinator|technician|cashier|server|agent)\b"),
    (0, r"\b(intern|trainee|volunteer|student|apprentice)\b"),
]
LEVELS = [(lv, re.compile(p, re.I)) for lv, p in LEVELS]


def seniority(title):
    for lv, rx in LEVELS:
        if rx.search(title or ""):
            return lv
    return 2


def _shingles(s, k=3):
    w = re.findall(r"[a-z0-9]+", s.lower())
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}


def consistency_features(text, skill_sim_fn=None):
    """Returns (features: dict, reasons: dict feature->explanation string)."""
    p = parse(text)
    jobs = [j for j in p["jobs"] if j["end"] >= j["start"]]
    f, why = {}, {}
    f["n_jobs"] = len(jobs)
    f["parse_failed"] = int(len(jobs) == 0)
    if jobs:
        start, end = min(j["start"] for j in jobs), max(j["end"] for j in jobs)
        f["career_span_yrs"] = (end - start) / 12
    else:
        start = end = None
        f["career_span_yrs"] = 0.0

    # --- timeline overlaps and gaps
    max_ov, n_ov, ov_pair = 0, 0, None
    for a, b in combinations(jobs, 2):
        if (a["start"], a["end"]) == (b["start"], b["end"]):
            continue  # same dates = several roles listed for one employer; legitimate
        ov = min(a["end"], b["end"]) - max(a["start"], b["start"])
        if ov > 2:
            n_ov += 1
        if ov > max_ov:
            max_ov, ov_pair = ov, (a, b)
    f["max_overlap_mo"], f["n_overlaps"] = max_ov, n_ov
    if ov_pair:
        why["max_overlap_mo"] = f"'{ov_pair[0]['title']}' and '{ov_pair[1]['title']}' overlap by {max_ov} months"
    chron = sorted(jobs, key=lambda j: j["start"])
    gaps = [b["start"] - a["end"] for a, b in zip(chron, chron[1:])]
    f["max_gap_mo"] = max([0] + gaps)
    f["bad_dates"] = sum(j["start"] < 1960 * 12 or j["end"] > CURRENT_YM + 1 for j in jobs)

    # --- seniority / progression
    levels = [seniority(j["title"]) for j in chron]
    f["latest_level"] = levels[-1] if levels else 0
    f["max_level_jump"] = max([0] + [b - a for a, b in zip(levels, levels[1:])])
    f["level_vs_span"] = f["latest_level"] / (1 + f["career_span_yrs"])
    f["prior_max_level"] = max(levels[:-1]) if len(levels) > 1 else 0
    if levels and f["max_level_jump"] >= 3:
        k = int(np.argmax([b - a for a, b in zip(levels, levels[1:])]))
        why["max_level_jump"] = (f"jump from '{chron[k]['title']}' (level {levels[k]}) to '{chron[k + 1]['title']}' "
                                 f"(level {levels[k + 1]}) after {(chron[k + 1]['start'] - chron[0]['start']) / 12:.1f} yrs")

    # --- claimed experience vs timeline
    claim = p["claimed_years"]
    f["has_claim"] = int(claim is not None)
    f["claim_gap_yrs"] = (claim - f["career_span_yrs"]) if claim is not None and jobs else 0.0
    if claim is not None and jobs:
        why["claim_gap_yrs"] = f"claims {claim} years of experience; listed jobs span {f['career_span_yrs']:.1f} years"
    f["edu_to_first_job_yrs"] = (start / 12 - p["edu_year"]) if (start and p["edu_year"]) else 0.0

    # --- duplicated descriptions
    best, pair = 0.0, None
    for a, b in combinations([j for j in jobs if len(j["desc"]) > 80], 2):
        sa, sb = _shingles(a["desc"]), _shingles(b["desc"])
        if sa and sb:
            jac = len(sa & sb) / len(sa | sb)
            if jac > best:
                best, pair = jac, (a, b)
    f["max_desc_jaccard"] = best
    if pair:
        why["max_desc_jaccard"] = f"descriptions of '{pair[0]['title']}' and '{pair[1]['title']}' are {best:.0%} identical"
    f["empty_desc_frac"] = np.mean([len(j["desc"]) < 30 for j in jobs]) if jobs else 1.0

    # --- skills vs experience
    skills = p["skills"]
    exp_text = " ".join(j["desc"] for j in jobs).lower()
    f["n_skills"] = len(skills)
    unsupported = [s for s in skills if not any(w in exp_text for w in re.findall(r"[a-z]{4,}", s))]
    f["skill_unsupported_frac"] = len(unsupported) / len(skills) if skills else 0.0
    f["skill_min_sim"], f["skill_low_sim_n"] = 1.0, 0
    if skill_sim_fn and skills and exp_text:
        sims = skill_sim_fn(skills, exp_text[:3000] if exp_text else text[:3000])
        f["skill_min_sim"] = float(np.min(sims))
        f["skill_mean_sim"] = float(np.mean(sims))
        low = [s for s, v in zip(skills, sims) if v < 0.15]
        f["skill_low_sim_n"] = len(low)
        if low:
            why["skill_low_sim_n"] = "skills unrelated to the described experience: " + ", ".join(low[:6])
    else:
        f["skill_mean_sim"] = 1.0
    return f, why


BUZZ = re.compile(r"\b(leverag\w*|spearhead\w*|foster\w*|dynamic|robust|seamless\w*|ensur\w*|enhanc\w*|innovative|"
                  r"streamlin\w*|driv\w*|passion\w*|proven|track record|exceptional|stakeholders?|strategic|"
                  r"comprehensive|commitment|excellence|optimi[sz]\w*|thriv\w*|collaborat\w*)\b", re.I)


def stylometry(text):
    t = text[:TEXT_CHARS]
    words = re.findall(r"[A-Za-z']+", t)
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\s{3,}", t) if len(s.split()) > 2]
    sl = [len(s.split()) for s in sents] or [0]
    n = max(1, len(words))
    return {
        "sty_mean_sent_len": float(np.mean(sl)),
        "sty_std_sent_len": float(np.std(sl)),
        "sty_ttr": len({w.lower() for w in words}) / n,
        "sty_mean_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "sty_buzz_rate": len(BUZZ.findall(t)) / n,
        "sty_first_person": len(re.findall(r"\b(I|my|me|I'm)\b", t)) / n,
        "sty_digit_rate": len(re.findall(r"\d", t)) / max(1, len(t)),
        "sty_punct_rate": len(re.findall(r"[,;:()/&]", t)) / max(1, len(t)),
        "sty_upper_rate": len(re.findall(r"[A-Z]", t)) / max(1, len(t)),
        "sty_period_end_rate": np.mean([s.strip().endswith(".") for s in sents]) if sents else 0.0,
        "sty_ing_rate": len(re.findall(r"\b\w+ing\b", t)) / n,
    }


# ----------------------------------------------------------------------------- rules-only checker
RULES = [  # (feature, threshold, short name)
    ("max_overlap_mo", 6, "timeline overlap"),
    ("claim_gap_yrs", 5, "experience claim exceeds timeline"),
    ("max_level_jump", 3, "unrealistic title jump"),
    ("max_desc_jaccard", 0.5, "duplicated job description"),
    ("skill_low_sim_n", 3, "skills unrelated to experience"),
]


def rules_fired(f):
    return [(name, feat) for feat, thr, name in RULES if f.get(feat, 0) >= thr]
