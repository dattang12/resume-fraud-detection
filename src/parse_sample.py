"""Write a random sample of parsed resumes (jobs, dates, skills) for manual parse-quality checking."""
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import RAW_CSV, RESULTS, ym_to_str  # noqa: E402
from parse import parse  # noqa: E402

d = pd.read_csv(RAW_CSV)
rows = []
for i in random.Random(7).sample(range(len(d)), 30):
    p = parse(d.Resume_str[i])
    for k, j in enumerate(p["jobs"]):
        rows.append({"resume_id": d.ID[i], "category": d.Category[i], "job_no": k, "title": j["title"],
                     "start": ym_to_str(j["start"]), "end": ym_to_str(j["end"]), "desc_start": j["desc"][:100],
                     "claimed_years": p["claimed_years"], "skills": "; ".join(p["skills"][:8]),
                     "title_ok(manual)": "", "dates_ok(manual)": "", "desc_ok(manual)": ""})
pd.DataFrame(rows).to_csv(RESULTS / "parse_check_sample.csv", index=False)
print(len(rows), "job entries from 30 resumes")
