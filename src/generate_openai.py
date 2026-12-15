"""Generate fabricated resumes with gpt-4o-mini (OpenAI API). Reads the key from the OPENAI_API_KEY
environment variable. Stops when the estimated cost reaches BUDGET_USD.

Usage: python src/generate_openai.py <n> [model] [tag]
  e.g. python src/generate_openai.py 600                      -> gpt-4o-mini,  data/llm_gpt.csv
       python src/generate_openai.py 300 gpt-5-nano nano      -> gpt-5-nano,   data/llm_nano.csv
"""
import json
import hashlib
import os
import random
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import CURRENT_YM, DATA, RAW_CSV, render_resume, ym_to_str  # noqa: E402

PRICES = {"gpt-4o-mini": (0.15 / 1e6, 0.60 / 1e6), "gpt-5-nano": (0.05 / 1e6, 0.40 / 1e6)}  # USD per token
MODEL = "gpt-4o-mini"
BUDGET_USD = 0.60  # per run; total across both runs stays well under the $2 limit

PROMPT = """Write a realistic, detailed resume for a person whose most recent job title is "{title}" (field: {field}).
They have {n} jobs over about {years} years, most recent first; the most recent job is current (as of mid-2018).
Each job should have {b} achievement bullets of varied length. Do not include names, companies, cities, emails or phone numbers.
Use exactly this plain-text format and nothing else:

SUMMARY: <two to four sentences>
SKILLS: <10 to 15 comma-separated skills>
JOB: <job title> | <start month and year, e.g. Mar 2011> | <end month and year, or Current>
- <achievement>
(repeat bullets, then repeat JOB blocks)
EDUCATION: <degree> : <field> , <graduation year>
"""
DATE = r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{4}|Current|Present)"


def public_source_id(value):
    """Return a stable, non-reversible identifier for grouping generated rows."""
    return "source_" + hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def parse_output(txt):
    summary = re.search(r"SUMMARY:\s*(.+)", txt)
    skills = re.search(r"SKILLS:\s*(.+)", txt)
    edu = re.search(r"EDUCATION:\s*(.+)", txt)
    jobs = []
    for block in re.split(r"\n(?=JOB:)", txt):
        m = re.match(r"JOB:\s*(.+?)\s*\|\s*" + DATE + r"\s*\|\s*" + DATE, block.strip())
        if not m:
            continue
        bullets = [b.strip("-*• ").strip() for b in block.split("\n")[1:] if b.strip().startswith(("-", "*", "•"))]
        if not bullets:
            continue
        norm = lambda d: "Current" if d in ("Current", "Present") else d[:3] + d[-5:]  # noqa: E731
        jobs.append({"title": m.group(1).strip("* "), "start": norm(m.group(2)), "end": norm(m.group(3)), "bullets": bullets})
    if not summary or len(jobs) < 2:
        return None
    sk = [s.strip(" .*") for s in skills.group(1).split(",")] if skills else []
    return summary.group(1).strip(), [s for s in sk if s], jobs, edu.group(1).strip() if edu else ""


def call(prompt, model=None):
    model = model or MODEL
    req_body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if model.startswith("gpt-5"):
        req_body["reasoning_effort"] = "low"  # reasoning models only support the default temperature
    else:
        req_body["temperature"] = 0.9
    body = json.dumps(req_body).encode()
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body, headers={
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.load(r)
    u = out["usage"]
    p_in, p_out = PRICES[model]
    return out["choices"][0]["message"]["content"], u["prompt_tokens"] * p_in + u["completion_tokens"] * p_out


def main():
    n = int(sys.argv[1])
    model = sys.argv[2] if len(sys.argv) > 2 else MODEL
    tag = sys.argv[3] if len(sys.argv) > 3 else "gpt"
    rng = random.Random(2026 if tag == "gpt" else 99)
    real = pd.read_csv(RAW_CSV)
    real["title"] = real.Resume_str.str.strip().str.split(r"\s{3,}|\n").str[0].str.strip().str.title()
    out_path = DATA / f"llm_{tag}.csv"
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    spent = [0.0]
    lock = threading.Lock()
    seeds = real.sample(n * 2, random_state=7 if tag == "gpt" else 11, replace=True).reset_index(drop=True)
    specs = [(r, rng.randint(3, 6), rng.randint(5, 22), rng.randint(4, 7)) for r in seeds.itertuples()]

    def work(spec):
        r, nj, yrs, b = spec
        with lock:
            if len(rows) >= n or spent[0] >= BUDGET_USD:
                return
        try:
            txt, cost = call(PROMPT.format(title=r.title, field=r.Category.lower().replace("-", " "), n=nj, years=yrs, b=b), model)
        except Exception as e:  # noqa: BLE001
            print("error", type(e).__name__, flush=True)
            return
        parsed = parse_output(txt)
        with lock:
            spent[0] += cost
            if parsed is None or len(rows) >= n:
                return
            summary, skills, jobs, edu = parsed
            rows.append({"id": f"{tag}_{len(rows)}", "seed_id": public_source_id(r.ID), "category": r.Category,
                         "text": render_resume(r.title, summary, skills, jobs, edu), "generator": tag})
            if len(rows) % 50 == 0:
                pd.DataFrame(rows).to_csv(out_path, index=False)
                print(f"{len(rows)} kept, ${spent[0]:.3f} spent", flush=True)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(work, specs))
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"done: {len(rows)} resumes, estimated cost ${spent[0]:.3f}")


if __name__ == "__main__":
    main()
