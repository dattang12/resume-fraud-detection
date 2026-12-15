"""Recompute every number cited in the report from saved data, features and out-of-fold predictions.
No model is trained here. Writes paper/verification/numbers.json and prints a readable log."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import RAW_CSV  # noqa: E402
from experiments import CORR, MODELS, SURPRISE_FEATS, THR, load, scenarios  # noqa: E402
from parse import parse_jobs  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "paper" / "verification"
OUT.mkdir(exist_ok=True)
N = {}


def put(k, v):
    N[k] = v
    print(f"{k}: {v}")


df, F, emb, why, con, sty = load()
y = df.label.values
ft = df.fake_type.values
folds = list(GroupKFold(5).split(df, df.label, df.group))


def oof(sc, v1=False):
    o = np.load(RES / ("v1_oof" if v1 else "") / f"oof_{sc}.npy")
    return o[0].astype(int), dict(zip(MODELS, o[1:]))


def fold_slices(sc):
    """Fold boundaries of the concatenated OOF arrays, rebuilt exactly as experiments.run() built them."""
    tr_types, te_types = scenarios()[sc]
    te_ok = (ft == "real") | np.isin(ft, te_types)
    parts = [te[te_ok[te]] for _, te in folds]
    idx, _ = oof(sc)
    assert np.array_equal(np.concatenate(parts), idx), f"fold reconstruction failed for {sc}"
    b = np.cumsum([0] + [len(p) for p in parts])
    return [slice(b[k], b[k + 1]) for k in range(5)]


def mets(yt, s, thr):
    p = (s >= thr).astype(int)
    return {"precision": precision_score(yt, p, zero_division=0), "recall": recall_score(yt, p, zero_division=0),
            "accuracy": accuracy_score(yt, p), "f1": f1_score(yt, p, zero_division=0), "auc": roc_auc_score(yt, s),
            "fpr": float(p[yt == 0].mean())}


# ---------------------------------------------------------------- dataset
raw = pd.read_csv(RAW_CSV)
put("raw_resumes", len(raw))
put("raw_categories", raw.Category.nunique())
put("real_kept", int((ft == "real").sum()))
put("dropped_short", len(raw) - int((ft == "real").sum()))
put("counts", df.fake_type.value_counts().to_dict())
put("total", len(df))
put("median_chars_real", float(df[ft == "real"].text.str.len().median()))
jobs = [parse_jobs(t) for t in raw.Resume_str]
nj = sum(len(j) for j in jobs)
bad = sum(1 for js in jobs for j in js if len(j["title"]) < 3 or j["title"].endswith("State")
          or "Company Name" in j["title"] or len(j["title"]) > 70)
put("parse_jobs_total", nj)
put("parse_bad_title_frac", round(bad / nj, 4))
put("parse_no_job_frac", round(sum(len(j) == 0 for j in jobs) / len(raw), 4))
put("n_consistency_features", len(con))
put("consistency_features", con)
put("n_stylometry_features", len(sty))
put("text_model_dims", emb.shape[1] + len(sty))
put("anomaly_features", SURPRISE_FEATS)
put("real_overlap_ge6_frac", round(float((F.loc[ft == "real", "max_overlap_mo"] >= 6).mean()), 3))
fs = pd.read_csv(RES / "fold_sizes.csv")
put("fold_train_test_sizes", fs[["train_total", "test_total"]].to_dict("list"))

# ---------------------------------------------------------------- item 7 + 8: in-distribution, all models
idx, S = oof("in_dist")
sl = fold_slices("in_dist")
rows = []
for m in MODELS:
    thr = THR.get(m, .5)
    pooled = mets(y[idx], S[m], thr)
    per = [mets(y[idx][s], S[m][s], thr) for s in sl]
    rows.append({"model": m, **{k: round(v, 3) for k, v in pooled.items()},
                 "f1_fold_mean": round(np.mean([p["f1"] for p in per]), 3), "f1_fold_sd": round(np.std([p["f1"] for p in per], ddof=1), 3),
                 "auc_fold_mean": round(np.mean([p["auc"] for p in per]), 3), "auc_fold_sd": round(np.std([p["auc"] for p in per], ddof=1), 3)})
indist = pd.DataFrame(rows)
indist.to_csv(OUT / "in_distribution_all_metrics.csv", index=False)
print(indist.to_string(index=False))
N["in_dist_table"] = rows
c, x, t = (indist.set_index("model").loc[k] for k in ("combined", "consistency", "tfidf_lr"))
put("f1_combined_minus_tfidf_points", round(100 * (c.f1 - t.f1), 2))
put("f1_combined_minus_xgb_points", round(100 * (c.f1 - x.f1), 2))
put("auc_combined_minus_xgb", round(c.auc - x.auc, 4))
put("unrounded_f1_combined_xgb_tfidf", [mets(y[idx], S[k], .5)["f1"] for k in ("combined", "consistency", "tfidf_lr")])
put("unrounded_auc_combined_xgb", [roc_auc_score(y[idx], S[k]) for k in ("combined", "consistency")])
# per-fold paired comparison combined vs XGBoost
put("per_fold_f1_combined_minus_xgb", [round(mets(y[idx][s], S["combined"][s], .5)["f1"] - mets(y[idx][s], S["consistency"][s], .5)["f1"], 4) for s in sl])
put("per_fold_auc_combined_minus_xgb", [round(roc_auc_score(y[idx][s], S["combined"][s]) - roc_auc_score(y[idx][s], S["consistency"][s]), 4) for s in sl])

# per-type recall (in-dist)
put("recall_by_type_combined", {t_: round(float((S["combined"][ft[idx] == t_] >= .5).mean()), 3) for t_ in CORR + ["llm_gpt", "llm_nano", "llm_qwen"]})
put("recall_by_type_text", {t_: round(float((S["text"][ft[idx] == t_] >= .5).mean()), 4) for t_ in CORR + ["llm_gpt", "llm_nano", "llm_qwen"]})

# ---------------------------------------------------------------- main table (other scenarios)
mr = pd.read_csv(RES / "main_results.csv")
hold = mr[mr.scenario.str.startswith("holdout")]
put("heldout_mean", hold.groupby("model")[["f1", "auc"]].mean().round(3).to_dict())
sup = hold[hold.model.isin(["tfidf_lr", "consistency", "text", "combined"])]
put("heldout_supervised_auc_range", [round(sup.auc.min(), 3), round(sup.auc.max(), 3)])
put("heldout_supervised_auc_min_row", sup.loc[sup.auc.idxmin(), ["scenario", "model", "auc"]].to_dict())
put("heldout_supervised_auc_max_row", sup.loc[sup.auc.idxmax(), ["scenario", "model", "auc"]].to_dict())
put("heldout_auc_anomaly_rules", hold[hold.model.isin(["anomaly", "rules"])].pivot(index="scenario", columns="model", values="auc").round(3).to_dict())
for sc in ["unseen_llm_nano", "unseen_llm_qwen"]:
    put(sc, mr[mr.scenario == sc].set_index("model")[["precision", "recall", "f1", "auc", "fpr_real"]].round(3).to_dict("index"))

# ---------------------------------------------------------------- fold variability for other scenarios (for the text)
for sc in ["unseen_llm_nano"]:
    sl2 = fold_slices(sc)
    i2, S2 = oof(sc)
    put(f"{sc}_text_f1_folds", [round(mets(y[i2][s], S2["text"][s], .5)["f1"], 3) for s in sl2])

# ---------------------------------------------------------------- ablation, safety net, v1
ab = pd.read_csv(RES / "ablation.csv")
ab["g"] = ab.scenario.map(lambda s: "heldout" if s.startswith("holdout") else s)
put("ablation", ab.groupby(["variant", "g"])[["f1", "auc"]].mean().round(3).unstack().to_dict())
sn = pd.read_csv(RES / "safety_net_posthoc.csv")
sn["g"] = sn.scenario.map(lambda s: "heldout" if s.startswith("holdout") else s)
put("safety_net", sn.groupby(["variant", "g"])[["f1", "fpr_real"]].mean().round(3).unstack().to_dict())
v1 = pd.read_csv(RES / "main_results_v1.csv")
put("v1_text_unseen_nano_f1", round(float(v1[(v1.scenario == "unseen_llm_nano") & (v1.model == "text")].f1.iloc[0]), 3))
put("v1_text_in_dist_fpr", round(float(v1[(v1.scenario == "in_dist") & (v1.model == "text")].fpr_real.iloc[0]), 3))

# ---------------------------------------------------------------- other saved results
put("fusion_weights_fold0", pd.read_csv(RES / "fusion_weights.csv", index_col=0).iloc[:, 0].round(3).to_dict())
put("shap_top4_fold0", pd.read_csv(RES / "shap_importance_consistency.csv", index_col=0).iloc[:4, 0].round(3).to_dict())
put("overfit", pd.read_csv(RES / "overfit_train_vs_test_auc.csv", index_col=0).round(3).to_dict("index"))
hz = pd.read_csv(RES / "humanized.csv")
put("humanized_nano", hz[hz.generator == "llm_nano"].pivot(index="model", columns="variant", values=["recall", "auc", "f1"]).round(3).to_dict())
fp = pd.read_csv(RES / "fpr_by_category.csv")
put("fpr_by_category_combined", fp.set_index("category")[["n", "fpr_combined", "fpr_text"]].to_dict("index"))
ex = pd.read_csv(RES / "flagged_30_explanations.csv")
col = "explanation_names_true_cause(auto)"
auto = ex[col].dropna().astype(str).str.lower() == "true"
put("explanations_auto", f"{int(auto.sum())} of {len(auto)} fakes; {int((ex.true_type == 'real').sum())} real in sample of {len(ex)}")
put("explanation_examples", [e for e in ex.explanation.dropna() if "26 years" in e or "Chief Master Teacher" in e or "writing resembles" in e][:4])
put("failure_cases", pd.read_csv(RES / "failure_cases.csv")[["kind", "what_the_features_saw"]].to_dict("records"))
put("data_examples", pd.read_csv(RES / "data_examples.csv")[["type", "real_excerpt", "corrupted_excerpt", "change_log"]].to_dict("records"))

# ---------------------------------------------------------------- n_skills by source (for the "fixed length" claim)
put("n_skills_by_type", F.assign(t=ft).groupby("t").n_skills.describe()[["mean", "std", "min", "50%", "max"]].round(2).to_dict("index"))

# ---------------------------------------------------------------- item 10: why is anomaly AUC 0.13 on GPT-5-nano?
i3, S3 = oof("unseen_llm_nano")
an = S3["anomaly"]
put("anomaly_auc_nano", round(roc_auc_score(y[i3], an), 3))
put("anomaly_pct_median_real_vs_nano", [round(float(np.median(an[ft[i3] == "real"])), 3), round(float(np.median(an[ft[i3] == "llm_nano"])), 3)])
put("anomaly_pct_mean_real_vs_nano", [round(float(an[ft[i3] == "real"].mean()), 3), round(float(an[ft[i3] == "llm_nano"].mean()), 3)])
put("anomaly_frac_ge95_real_vs_nano", [round(float((an[ft[i3] == "real"] >= .95).mean()), 3), round(float((an[ft[i3] == "llm_nano"] >= .95).mean()), 3)])
# per-feature: how often each anomaly feature sits at the floor (its minimum among real resumes)
rows = []
real_vals = F.loc[ft == "real"]
for c in SURPRISE_FEATS:
    lo = real_vals[c].min()
    pct_nano = [float((real_vals[c] < v).mean()) for v in F.loc[ft == "llm_nano", c]]
    pct_real = [float((real_vals[c] < v).mean()) for v in real_vals[c]]
    rows.append({"feature": c, "real_mean": round(real_vals[c].mean(), 3), "nano_mean": round(F.loc[ft == "llm_nano", c].mean(), 3),
                 "real_at_min_frac": round(float((real_vals[c] == lo).mean()), 3),
                 "nano_at_or_below_real_min_frac": round(float((F.loc[ft == "llm_nano", c] <= lo).mean()), 3),
                 "real_mean_pct": round(np.mean(pct_real), 3), "nano_mean_pct": round(np.mean(pct_nano), 3),
                 "single_feature_auc_nano_vs_real": round(roc_auc_score(np.r_[np.zeros(len(real_vals)), np.ones((ft == 'llm_nano').sum())],
                                                                        np.r_[real_vals[c].values, F.loc[ft == "llm_nano", c].values]), 3)})
anom = pd.DataFrame(rows)
anom.to_csv(OUT / "anomaly_nano_investigation.csv", index=False)
print(anom.to_string(index=False))
N["anomaly_investigation"] = rows

json.dump(json.loads(json.dumps({k: (str(v) if isinstance(v, dict) and any(isinstance(kk, tuple) for kk in v) else v) for k, v in N.items()}, default=str)), open(OUT / "numbers.json", "w"), indent=1)
print("saved", OUT / "numbers.json")
