"""Diagnostic (not part of the detector): can the *shape* of the text alone separate real from LLM resumes?
Letters -> 'a', digits -> '0'; character/word n-gram TF-IDF + logistic regression, 5-fold GroupKFold.
Writes results/format_leak_check.csv. Re-runs the ad-hoc check from development as a saved script."""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, RESULTS  # noqa: E402


def shape(t, n=2500):
    t = re.sub(r"[A-Za-z]+", "a", t[:n])
    t = re.sub(r"\d+", "0", t)
    return re.sub(r" {2,}", lambda m: " S%d " % min(len(m.group()), 9), t)


def norm(t):
    return re.sub(r"\s+", " ", t.replace("\xa0", " ").replace("－", "-")).strip()


def shape_ws(t):
    t = re.sub(r"[A-Za-z]+", "a", norm(t)[:2000])
    return re.sub(r"\d+", "0", t)


def shape_ws_nopunct(t):
    return re.sub(r"[.,;:]", "", shape_ws(t))


def main():
    df = pd.read_pickle(DATA / "dataset.pkl").reset_index(drop=True)
    d = df[(df.fake_type == "real") | df.fake_type.str.startswith("llm")].reset_index(drop=True)
    y = d.label.values
    cv = GroupKFold(5)
    rows = []

    def run(name, desc, X, vec):
        p = cross_val_predict(make_pipeline(vec, LogisticRegression(max_iter=3000, class_weight="balanced")),
                              X, y, groups=d.group, cv=cv, method="predict_proba")[:, 1]
        rows.append({"check": name, "description": desc, "roc_auc_real_vs_llm": round(roc_auc_score(y, p), 3)})
        print(rows[-1], flush=True)

    run("shape_char_1to4", "letters->a, digits->0, space runs as tokens; char 1-4-grams",
        d.text.map(shape), TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=3))
    run("shape_word_1to3", "same shape text, word 1-3-grams",
        d.text.map(shape), TfidfVectorizer(analyzer="word", ngram_range=(1, 3), min_df=3, token_pattern=r"\S+"))
    run("shape_ws_normalized", "shape after collapsing all whitespace; char 1-5-grams",
        d.text.map(shape_ws), TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3))
    run("shape_ws_and_punct_removed", "as above, also removing . , ; :",
        d.text.map(shape_ws_nopunct), TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=3))
    rows.append({"check": "length_only", "description": "document length (shorter = more likely LLM)",
                 "roc_auc_real_vs_llm": round(roc_auc_score(y, -d.text.str.len()), 3)})
    print(rows[-1])
    pd.DataFrame(rows).to_csv(RESULTS / "format_leak_check.csv", index=False)


if __name__ == "__main__":
    main()
