"""Generate fully fabricated resumes with a small local open-source LLM.

Usage: python src/generate_llm.py <hf_model_id> <tag> <n> [batch_size]

Small CPU-friendly models cannot follow a whole-resume template, so generation is decomposed into
short single-task prompts: (1) a career path of job titles, (2) a summary, (3) a skills list,
(4) achievement bullets for each job. All prose comes from the LLM; dates are sampled to form a
clean, plausible timeline. Each fake is seeded only by the title/category of a random real resume.
Output: data/llm_<tag>.csv with columns id, seed_id, category, text, generator. `seed_id` is anonymized
before publication; it is used only to group generated examples with their source row.
"""
import random
import hashlib
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import CURRENT_YM, DATA, RAW_CSV, render_resume, ym_to_str  # noqa: E402

DEGREES = ["Bachelor of Science", "Bachelor of Arts", "Associate of Applied Science", "Master of Business Administration",
           "Master of Science", "High School Diploma", "Bachelor of Business Administration"]


def public_source_id(value):
    """Return a stable, non-reversible identifier for grouping generated rows."""
    return "source_" + hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


class Gen:
    def __init__(self, model_id):
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()

    def __call__(self, prompts, max_new_tokens):
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
                 for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.8,
                                      top_p=0.95, repetition_penalty=1.1, pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


def strip_md(s):
    s = re.sub(r"[*#`_]+", "", s)
    s = re.sub(r"^\s*(?:[-•]|\d+[.)])\s*", "", s)
    return s.strip(" :\"'")


def lines(s, min_len=3):
    out = [strip_md(x) for x in s.split("\n")]
    return [x for x in out if len(x) >= min_len and not x.lower().startswith(("here", "sure", "certainly", "note"))]


def first_para(s):
    paras = [strip_md(p) for p in re.split(r"\n\s*\n", s) if len(strip_md(p)) > 40]
    return re.sub(r"\s+", " ", paras[0]) if paras else ""


def main():
    model_id, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    bs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    torch.set_num_threads(8)
    rng = random.Random(sum(map(ord, tag)))
    real = pd.read_csv(RAW_CSV)
    real["title"] = real.Resume_str.str.strip().str.split(r"\s{3,}|\n").str[0].str.strip().str.title()
    gen = Gen(model_id)

    out_path = DATA / f"llm_{tag}.csv"
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    t0 = time.time()
    while len(rows) < n:
        seeds = real.sample(bs, random_state=rng.randint(0, 10**9)).reset_index(drop=True)
        specs = [{"title": r.title, "field": r.Category.lower().replace("-", " "), "n": rng.randint(3, 5),
                  "years": rng.randint(5, 18)} for r in seeds.itertuples()]

        paths = gen([f"List {s['n']} job titles that form a realistic career path ending with \"{s['title']}\" "
                     f"in the {s['field']} field, oldest first. One job title per line, no other text." for s in specs], 60)
        summaries = gen([f"Write a three-sentence professional summary for the resume of a {s['title']} with "
                         f"{s['years']} years of experience. Output only the summary." for s in specs], 110)
        skills = gen([f"List 10 skills for the resume of a {s['title']}, separated by commas, on one line. "
                      f"Output only the list." for s in specs], 70)

        jobs_all, prompts, owners = [], [], []
        for i, s in enumerate(specs):
            titles = [t for t in lines(paths[i]) if len(t) < 60][: s["n"]]
            titles = (titles + [s["title"]])[-s["n"]:] if s["title"] not in titles else titles
            titles = titles[::-1]  # most recent first, like the dataset
            jobs_all.append(titles)
            for t in titles:
                prompts.append(f"Write 4 achievement bullet points for a resume entry as a {t} ({s['field']}). "
                               f"One bullet per line starting with '-'. Output only the bullets.")
                owners.append(i)
        bullets = []
        for k in range(0, len(prompts), bs):
            bullets += gen(prompts[k:k + bs], 170)

        ptr = 0
        for i, s in enumerate(specs):
            titles = jobs_all[i]
            # Clean, non-overlapping timeline that ends at "Current", with small gaps.
            end = CURRENT_YM
            jobs = []
            for t in titles:
                start = end - rng.randint(14, 48)
                bl = [b for b in lines(bullets[ptr], 15)][:5]
                ptr += 1
                jobs.append({"title": t, "start": ym_to_str(start),
                             "end": "Current" if end == CURRENT_YM else ym_to_str(end), "bullets": bl})
                end = start - rng.randint(0, 4)
            summary = first_para(summaries[i])
            sk = [strip_md(x) for x in re.split(r",|\n", skills[i]) if 2 < len(strip_md(x)) < 40][:12]
            if not summary or len(jobs) < 2 or sum(bool(j["bullets"]) for j in jobs) < 2 or len(sk) < 4:
                continue
            jobs = [j for j in jobs if j["bullets"]]
            grad = (end // 12) - rng.randint(0, 2)
            edu = f"{rng.choice(DEGREES)}   :   {s['field'].title()}   ,   {grad}"
            rows.append({"id": f"{tag}_{len(rows)}", "seed_id": public_source_id(seeds.ID[i]), "category": seeds.Category[i],
                         "text": render_resume(s["title"], summary, sk, jobs, edu), "generator": tag})
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"{len(rows)}/{n} kept, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
