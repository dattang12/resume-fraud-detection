"""Main experiments. 5-fold cross-validation grouped by source resume (a real resume, its corrupted
copies, and LLM fakes seeded from it always fall in the same fold).

Scenarios (each evaluated on pooled out-of-fold predictions):
  in_dist            train: real + 5 corruption types + 3 LLMs        test: real + same fake types
  holdout_<T>        train: as above minus corruption type T          test: real + type T only
  unseen_<G>         train: as above minus generator G (nano / Qwen)  test: real + G only

Models:
  tfidf_lr     TF-IDF (1-2 grams) + logistic regression (baseline)
  rules        hand-set thresholds on consistency features (baseline, no training)
  anomaly      one-class consistency "surprise" score fitted on real resumes only
  consistency  XGBoost on career-consistency features
  text         P(LLM-written) from frozen DistilBERT embeddings + stylometry (trained on real vs LLM only)
  combined     logistic-regression fusion of text, consistency and anomaly scores (see Models)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, RESULTS  # noqa: E402
from features import RULES, TEXT_CHARS  # noqa: E402

CORR = ["date_overlap", "title_inflation", "skill_mismatch", "dup_description", "claim_inflation"]
LLMS = ["llm_gpt", "llm_nano", "llm_qwen"]  # gpt-4o-mini, gpt-5-nano, Qwen2.5-0.5B (local)
MODELS = ["tfidf_lr", "rules", "anomaly", "consistency", "text", "combined"]
THR = {"anomaly": 0.95}  # anomaly is a percentile among real resumes -> flag the top 5%


def load():
    df = pd.read_pickle(DATA / "dataset.pkl").reset_index(drop=True)
    F = pd.read_pickle(DATA / "features.pkl").reset_index(drop=True)
    emb = np.load(DATA / "distilbert_emb.npy")
    why = F.pop("why")
    F = F.drop(columns=["parse_failed"])  # corruptions require a parsable resume -> would leak the label
    sty_cols = [c for c in F.columns if c.startswith("sty_")]
    con_cols = [c for c in F.columns if c not in sty_cols]
    return df, F.fillna(0), emb, why, con_cols, sty_cols


def xgb(pos_weight):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8,
                         scale_pos_weight=pos_weight, eval_metric="logloss", n_jobs=8, random_state=0)


# consistency features whose extremeness (relative to REAL resumes) is summarized type-agnostically
SURPRISE_FEATS = ["max_overlap_mo", "n_overlaps", "max_gap_mo", "bad_dates", "max_level_jump", "level_vs_span",
                  "latest_level", "claim_gap_yrs", "max_desc_jaccard", "skill_low_sim_n", "skill_unsupported_frac",
                  "edu_to_first_job_yrs"]


def text_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Models:
    """Fits all models on one training set and scores any rows.

    Final design (v3, default):
      text        P(LLM-written): logistic regression on frozen DistilBERT embeddings + stylometry, trained on
                  real vs LLM resumes only (rule-corrupted copies share the real text, so they are excluded)
      consistency supervised XGBoost on career-consistency features (strong on known corruption types)
      anomaly     one-class "surprise" score fitted on REAL training resumes only: for each consistency feature,
                  s_c = -log(1 - percentile among real resumes); anomaly = sum_c s_c, reported as its percentile
                  among real training resumes. Needs no fraud labels, so it can transfer to unseen fraud types.
      combined    low-capacity logistic regression on the three out-of-fold scores
    combiner="xgb" (v2) stacks everything with XGBoost instead; v1=True also trains the text model on all labels.
    drop_groups removes signals from the combiner for ablation: text, consistency, anomaly, stylometry.
    """

    def __init__(self, df, F, emb, con_cols, sty_cols, drop_groups=(), v1=False, combiner="lr"):
        self.df, self.F, self.emb, self.con, self.sty = df, F, emb, con_cols, sty_cols
        self.drop, self.v1 = set(drop_groups), v1
        self.combiner = "xgb" if v1 else combiner
        self.is_text_row = (df.fake_type.values == "real") | df.fake_type.str.startswith("llm").values

    # ---------------------------------------------------------------- building blocks
    def _text_X(self, idx):
        return np.hstack([self.emb[idx], self.F.loc[idx, self.sty].values])

    def _fit_text(self, rows):
        if not self.v1:
            rows = rows[self.is_text_row[rows]]
        return text_model().fit(self._text_X(rows), self.df.label.values[rows])

    def surprise_terms(self, idx):
        """Per-feature surprise -log(1 - percentile among real training resumes)."""
        out = {}
        for c in SURPRISE_FEATS:
            ref = self.ref[c]
            pct = np.searchsorted(ref, self.F.loc[idx, c].values, side="left") / len(ref)
            out[c] = -np.log(np.clip(1 - pct, 1e-3, 1))
        return pd.DataFrame(out, index=idx)

    def anomaly(self, idx):
        raw = self.surprise_terms(idx).sum(axis=1).values
        return np.searchsorted(self.anom_ref, raw, side="left") / len(self.anom_ref)

    def _stack_X(self, idx, ts, cs):
        cols = {}
        if "text" not in self.drop:
            cols["text"] = _logit(ts)
        if "consistency" not in self.drop:
            cols["consistency"] = _logit(cs)
        if "anomaly" not in self.drop:
            cols["anomaly"] = _logit(self.anomaly(idx))
        X = pd.DataFrame(cols, index=idx)
        if self.combiner == "xgb":
            X = pd.concat([X, self.F.loc[idx, self.con]] + ([self.F.loc[idx, self.sty]] if "stylometry" not in self.drop else []), axis=1)
        return X

    # ---------------------------------------------------------------- fit / score
    def fit(self, tr, which=MODELS):
        y = self.df.label.values[tr]
        pw = (y == 0).sum() / max(1, (y == 1).sum())
        self.which = which
        real_tr = tr[y == 0]
        # rules: threshold = max(hand-set floor, 97th percentile among REAL training resumes)
        self.rule_thr = {feat: max(floor, float(np.percentile(self.F.loc[real_tr, feat], 97)) + 1e-9)
                         for feat, floor, _ in RULES}
        self.ref = {c: np.sort(self.F.loc[real_tr, c].values) for c in SURPRISE_FEATS}
        self.anom_ref = np.sort(self.surprise_terms(real_tr).sum(axis=1).values)
        if "tfidf_lr" in which:
            self.tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True),
                                       LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
            self.tfidf.fit(self.df.text.str[:TEXT_CHARS].values[tr], y)
        if "consistency" in which or "combined" in which:
            self.cons = xgb(pw).fit(self.F.loc[tr, self.con], y)
        if "text" in which or "combined" in which:
            self.text = self._fit_text(tr)
        if "combined" in which:
            # out-of-fold text / consistency scores so the combiner does not see overfit scores
            ts, cs = np.zeros(len(tr)), np.zeros(len(tr))
            for a, b in GroupKFold(3).split(tr, y, self.df.group.values[tr]):
                ts[b] = self._fit_text(tr[a]).predict_proba(self._text_X(tr[b]))[:, 1]
                ya = y[a]
                cs[b] = xgb((ya == 0).sum() / max(1, ya.sum())).fit(self.F.loc[tr[a], self.con], ya).predict_proba(self.F.loc[tr[b], self.con])[:, 1]
            X = self._stack_X(tr, ts, cs)
            self.comb = (LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000) if self.combiner == "lr" else xgb(pw)).fit(X, y)
        return self

    def score(self, te):
        out = {}
        if "tfidf_lr" in self.which:
            out["tfidf_lr"] = self.tfidf.predict_proba(self.df.text.str[:TEXT_CHARS].values[te])[:, 1]
        if "rules" in self.which:
            fired = np.zeros(len(te))
            for feat, _, _ in RULES:
                fired += (self.F.loc[te, feat].values >= self.rule_thr[feat])
            out["rules"] = np.minimum(fired, 1.0)
        if "anomaly" in self.which:
            out["anomaly"] = self.anomaly(te)
        cs = ts = None
        if "consistency" in self.which or "combined" in self.which:
            cs = self.cons.predict_proba(self.F.loc[te, self.con])[:, 1]
            out["consistency"] = cs
        if "text" in self.which or "combined" in self.which:
            ts = self.text.predict_proba(self._text_X(te))[:, 1]
            out["text"] = ts
        if "combined" in self.which:
            out["combined"] = self.comb.predict_proba(self._stack_X(te, ts, cs))[:, 1]
        return {k: v for k, v in out.items() if k in self.which}


def metrics(y, s, thr=0.5):
    p = (s >= thr).astype(int)
    r = {"precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
         "f1": f1_score(y, p, zero_division=0), "fpr_real": float(p[y == 0].mean()), "n_fake": int(y.sum()), "n_real": int((y == 0).sum())}
    r["auc"] = roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")
    return r


def scenarios():
    base = CORR + LLMS
    sc = {"in_dist": (base, base)}
    for t in CORR:
        sc[f"holdout_{t}"] = ([x for x in base if x != t], [t])
    for t in LLMS:
        if t != "llm_gpt":  # gpt-4o-mini is always a training generator
            sc[f"unseen_{t}"] = ([x for x in base if x != t], [t])
    return sc  # name -> (fake types allowed in training, fake types in test)


def run(df, F, emb, con, sty, folds, drop_groups=(), which=MODELS, scen=None, v1=False, combiner="lr"):
    """Returns {scenario: {model: scores array aligned with test rows}}, {scenario: test row index}."""
    scen = scen or scenarios()
    ft = df.fake_type.values
    preds, rows = {}, {}
    for name, (train_types, test_types) in scen.items():
        tr_ok = (ft == "real") | np.isin(ft, train_types)
        te_ok = (ft == "real") | np.isin(ft, test_types)
        idx_all, sc_all = [], {}
        for tr, te in folds:
            tr_i, te_i = tr[tr_ok[tr]], te[te_ok[te]]
            m = Models(df, F, emb, con, sty, drop_groups, v1, combiner).fit(tr_i, which)
            for k, v in m.score(te_i).items():
                sc_all.setdefault(k, []).append(v)
            idx_all.append(te_i)
        rows[name] = np.concatenate(idx_all)
        preds[name] = {k: np.concatenate(v) for k, v in sc_all.items()}
        print("done", name, flush=True)
    return preds, rows


def main():
    df, F, emb, why, con, sty = load()
    folds = list(GroupKFold(5).split(df, df.label, df.group))
    preds, rows = run(df, F, emb, con, sty, folds)
    y = df.label.values
    table = []
    for sc, P in preds.items():
        for model, s in P.items():
            table.append({"scenario": sc, "model": model, **metrics(y[rows[sc]], s, THR.get(model, 0.5))})
    res = pd.DataFrame(table)
    res.to_csv(RESULTS / "main_results.csv", index=False)
    for sc in preds:
        np.save(RESULTS / f"oof_{sc}.npy", np.vstack([rows[sc]] + [preds[sc][m] for m in MODELS]))
    with open(RESULTS / "data_summary.json", "w") as f:
        json.dump(df.fake_type.value_counts().to_dict(), f, indent=1)
    pd.set_option("display.width", 200)
    print(res.pivot(index="scenario", columns="model", values="f1").round(3)[MODELS])
    print(res.pivot(index="scenario", columns="model", values="auc").round(3)[MODELS])


if __name__ == "__main__":
    main()
