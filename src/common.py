"""Shared helpers: paths, date handling and rendering resumes in the dataset's text format."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_CSV = DATA / "raw" / "Resume.csv"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_IDX = {m.lower(): i for i, m in enumerate(MONTHS)}
# The dataset was scraped around 2018-2019; "Current" is mapped to this date.
CURRENT_YM = 2018 * 12 + 6


def ym_to_str(ym: int) -> str:
    return f"{MONTHS[ym % 12]} {ym // 12}"


def render_resume(title, summary, skills, jobs, education):
    """Render structured content using the whitespace conventions of the Kaggle resume text,
    so that formatting alone does not reveal whether a resume is generated."""
    parts = [f"         {title.upper()}         Summary     {summary}         "]
    if skills:
        parts.append("Highlights         " + "  ".join(skills[: max(3, len(skills) // 2)]) + "         ")
    parts.append("Experience      ")
    for j in jobs:
        bullets = "  ".join(b.strip() for b in j["bullets"])
        parts.append(f"{j['title']}     {j['start']}   to   {j['end']}      Company Name   －   City  ,   State     {bullets}         ")
    if education:
        parts.append(f"Education      {education}      University Name   －   City  ,   State     ")
    if skills:
        parts.append("Skills     " + ", ".join(skills))
    return "".join(parts)


def clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()
