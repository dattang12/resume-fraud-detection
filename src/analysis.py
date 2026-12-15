"""Analysis after experiments.py: figures, per-type recall, ablations, feature importance, explanations
for 30 flagged resumes, false-positive rates by job category, and the humanized-LLM stress test."""
import random
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xgboost
from sklearn.model_selection import GroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import FIG, RESULTS  # noqa: E402
from experiments import CORR, LLMS, MODELS, SURPRISE_FEATS, THR, Models, load, metrics, run, scenarios  # noqa: E402
from features import RULES, consistency_features, stylometry  # noqa: E402

LABEL = {"tfidf_lr": "TF-IDF + LR (baseline)", "rules": "Rules only (baseline)", "anomaly": "Consistency anomaly",
         "consistency": "Consistency XGB", "text": "Text (DistilBERT+style)", "combined": "Combined"}
TYPE_LABEL = {"date_overlap": "Date overlap", "title_inflation": "Title inflation", "skill_mismatch": "Skill mismatch",
              "dup_description": "Duplicated desc.", "claim_inflation": "Claim inflation",
              "llm_qwen": "LLM: Qwen2.5-0.5B", "llm_nano": "LLM: GPT-5-nano", "llm_gpt": "LLM: GPT-4o-mini"}
SCEN_ORDER = ["in_dist"] + [f"holdout_{t}" for t in CORR] + ["unseen_llm_nano", "unseen_llm_qwen"]
SCEN_LABEL = (["In-distribution"] + [f"Held-out:\n{TYPE_LABEL[t]}" for t in CORR]
              + ["Unseen LLM:\nGPT-5-nano", "Unseen LLM:\nQwen (n=31)"])
# which features "should" explain each corruption type (used to check explanations automatically)
EXPECTED = {"date_overlap": {"max_overlap_mo", "n_overlaps"},
            "title_inflation": {"max_level_jump", "latest_level", "level_vs_span", "prior_max_level"},
            "skill_mismatch": {"skill_low_sim_n", "skill_min_sim", "skill_mean_sim", "skill_unsupported_frac", "n_skills"},
            "dup_description": {"max_desc_jaccard"}, "claim_inflation": {"claim_gap_yrs", "has_claim"}}
BLUE = "#257de0"

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2"})


def fig_auc_heatmap(res):
    """Scenarios (rows) x models (columns) ROC-AUC, single-hue sequential scale with values in every cell.
    Drawn at its printed width (6.2 in) so font sizes are the printed sizes."""
    M = res.pivot(index="model", columns="scenario", values="auc").loc[MODELS, SCEN_ORDER].T
    row_lab = (["In-distribution"] + [f"Held-out: {TYPE_LABEL[t].lower()}" for t in CORR]
               + ["Unseen LLM: GPT-5-nano", "Unseen LLM: Qwen (n = 31)"])
    col_lab = {"tfidf_lr": "TF-IDF\n+ LR", "rules": "Rules\nonly", "anomaly": "Anomaly\nscore",
               "consistency": "Consist.\nXGBoost", "text": "Text\nmodel", "combined": "Combined\n(fusion)"}
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#cfe2fb", "#7fb2ef", BLUE, "#0f4f99"])
    ax.imshow(M.values, cmap=cmap, vmin=0.4, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="#ffffff" if v > 0.8 else "#0b0b0b", fontweight="bold" if v == M.values[i, :].max() else None)
    ax.set_xticks(range(M.shape[1]), [col_lab[m] for m in MODELS], fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(M.shape[0]), row_lab, fontsize=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(M.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(M.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_auc_heatmap.png", dpi=300)
    plt.close(fig)


def fig_importance(imp, coefs):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [2.3, 1]})
    top = imp.head(10)[::-1]
    axes[0].barh(top.index, top.values, color=BLUE, height=0.65)
    axes[0].set_xlabel("mean |SHAP| (log-odds), Consistency XGB")
    axes[0].tick_params(axis="y", labelsize=7.5)
    axes[0].grid(axis="x", color="#e7e7e7")
    axes[0].set_axisbelow(True)
    axes[1].barh(list(coefs.index)[::-1], list(coefs.values)[::-1], color=BLUE, height=0.55)
    axes[1].set_xlabel("fusion weight (per logit unit)")
    axes[1].grid(axis="x", color="#e7e7e7")
    axes[1].set_axisbelow(True)
    for i, v in enumerate(list(coefs.values)[::-1]):
        axes[1].text(v, i, f" {v:.2f}", va="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_importance.png", dpi=300)
    plt.close(fig)


def humanize(text, rng):
    """Cheap 'humanizing' attack: replace LLM-typical words, drop some final periods, lowercase some
    sentences and add a few character-swap typos."""
    swaps = {"leveraged": "used", "leveraging": "using", "spearheaded": "led", "fostered": "built", "fostering": "building",
             "ensuring": "making sure", "ensured": "made sure", "enhanced": "improved", "enhancing": "improving",
             "innovative": "new", "streamlined": "simplified", "dynamic": "busy", "robust": "solid", "seamless": "smooth",
             "strategic": "planned", "comprehensive": "full", "stakeholders": "partners", "proven track record": "history",
             "exceptional": "strong", "passionate": "interested", "collaborated": "worked", "optimized": "improved",
             "resulting in": "which gave", "utilized": "used", "facilitated": "ran", "implemented": "put in place"}
    for a, b in swaps.items():
        text = re.sub(rf"\b{a}\b", b, text, flags=re.I)
    out = []
    for s in re.split(r"(?<=\.)  ", text):
        if rng.random() < 0.5:
            s = s.rstrip(".")
        if rng.random() < 0.2:
            s = s.lower()
        if rng.random() < 0.15 and len(s) > 20:
            i = rng.randrange(5, len(s) - 2)
            s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
        out.append(s)
    return "  ".join(out)


def load_oof(sc):
    o = np.load(RESULTS / f"oof_{sc}.npy")
    return o[0].astype(int), dict(zip(MODELS, o[1:]))


def explain(df, F, emb, why, con, sty, ft, folds):
    """Feature importance, fusion weights and explanations for 30 flagged resumes (fold 0, in-distribution)."""
    # ---- importance + explanations from fold 0 of the in-distribution setting
    tr_types = scenarios()["in_dist"][0]
    ok = (ft == "real") | np.isin(ft, tr_types)
    tr, te = folds[0]
    tr, te = tr[ok[tr]], te[ok[te]]
    m = Models(df, F, emb, con, sty).fit(tr, ["combined", "consistency", "text", "anomaly"])
    sc_ = m.score(te)
    contrib = m.cons.get_booster().predict(xgboost.DMatrix(F.loc[te, con]), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(0), index=con).sort_values(ascending=False)
    imp.to_csv(RESULTS / "shap_importance_consistency.csv")
    Xs = m._stack_X(te, sc_["text"], sc_["consistency"])
    coefs = pd.Series(m.comb.coef_[0], index=Xs.columns)
    coefs.to_csv(RESULTS / "fusion_weights.csv")
    fig_importance(imp, coefs.rename({"text": "text (P LLM)", "consistency": "consistency XGB", "anomaly": "anomaly"}))
    surprise = m.surprise_terms(te)
    prob = sc_["combined"]
    pos = {k: i for i, k in enumerate(te)}

    flagged = [r for r in te if prob[pos[r]] >= 0.5]
    rng = random.Random(0)
    by_type = {}
    for r in flagged:
        by_type.setdefault(ft[r], []).append(r)
    pick = []
    for t in ["real"] + CORR + LLMS:  # stratified sample of flagged resumes, incl. false positives
        pick += rng.sample(by_type.get(t, []), min(4 if t != "real" else 5, len(by_type.get(t, []))))
    pick = pick[:30]
    expl = []
    for r in pick:
        i = pos[r]
        parts = Xs.iloc[i] * coefs  # per-signal contribution to the fusion log-odds
        reasons, mentioned = [], set()
        for sig in parts.sort_values(ascending=False).index:
            if parts[sig] <= 0:
                continue
            if sig == "text":
                reasons.append(f"writing resembles LLM-generated text (P={sc_['text'][i]:.2f})")
                mentioned.add("text")
            elif sig == "consistency":
                for j in np.argsort(-contrib[i])[:2]:
                    if contrib[i, j] > 0.3:
                        f_ = con[j]
                        reasons.append(why[r].get(f_, f"{f_} = {F.loc[r, f_]:.2f}"))
                        mentioned.add(f_)
            elif sig == "anomaly":
                for f_ in surprise.loc[r].sort_values(ascending=False).index[:2]:
                    s_val = surprise.loc[r, f_]
                    if s_val >= -np.log(1 - 0.95):
                        pct = 100 * (1 - np.exp(-s_val))
                        base = why[r].get(f_, f"{f_} = {F.loc[r, f_]:.2f}")
                        tag = f" (more extreme than {pct:.0f}% of real resumes)"
                        if base in reasons:  # already given by the supervised model: add the percentile to it
                            reasons[reasons.index(base)] = base + tag
                        else:
                            reasons.append(base + tag)
                        mentioned.add(f_)
        reasons = list(dict.fromkeys(reasons))
        t = ft[r]
        matched = None if t == "real" else (("text" in mentioned) if t.startswith("llm") else bool(mentioned & EXPECTED[t]))
        fired = [n for f_, _, n in RULES if F.loc[r, f_] >= m.rule_thr[f_]]
        # Keep the public report metadata-only. Feature explanations can include
        # fragments of the source resume and must stay in a private analysis copy.
        expl.append({"true_type": t, "risk": round(float(prob[i]), 3),
                     "rules_fired": "; ".join(fired), "explanation_names_true_cause(auto)": matched,
                     "reviewer_judgement(manual)": ""})
    expl = pd.DataFrame(expl)
    expl.to_csv(RESULTS / "flagged_30_explanations.csv", index=False)
    auto = expl["explanation_names_true_cause(auto)"].dropna()
    print(f"explanations naming the true cause (auto-check): {auto.mean():.2f} of {len(auto)} fakes;",
          (expl.true_type == "real").sum(), "false positives in sample")



def main():
    df, F, emb, why, con, sty = load()
    y = df.label.values
    ft = df.fake_type.values
    res = pd.read_csv(RESULTS / "main_results.csv")
    fig_auc_heatmap(res)
    folds = list(GroupKFold(5).split(df, df.label, df.group))
    if "--fig1-only" in sys.argv:  # redraw Figure 1 from saved results only
        fig_auc_heatmap(pd.read_csv(RESULTS / "main_results.csv"))
        return
    explain_only = "--explain-only" in sys.argv

    if explain_only:
        return explain(df, F, emb, why, con, sty, ft, folds)
    # ---- compact main table (F1 / AUC), held-out corruption types averaged
    res["group"] = res.scenario.map(lambda s: "held-out corruption (mean of 5)" if s.startswith("holdout") else s)
    main_tab = res.groupby(["model", "group"])[["precision", "recall", "f1", "auc", "fpr_real"]].mean().round(3)
    main_tab.to_csv(RESULTS / "main_table.csv")
    print(main_tab)

    # ---- recall per fake type (in-distribution; held-out/unseen from their own scenario)
    idx, S = load_oof("in_dist")
    rows = []
    for t in CORR + LLMS:
        m = ft[idx] == t
        rows.append({"fake_type": TYPE_LABEL[t] + " (in-dist.)", **{LABEL[k]: (S[k][m] >= THR.get(k, .5)).mean() for k in MODELS}})
    for sc, t in [(f"holdout_{c}", c) for c in CORR] + [("unseen_llm_nano", "llm_nano"), ("unseen_llm_qwen", "llm_qwen")]:
        ii, SS = load_oof(sc)
        m = ft[ii] == t
        rows.append({"fake_type": TYPE_LABEL[t] + (" (held out)" if sc.startswith("holdout") else " (unseen)"),
                     **{LABEL[k]: (SS[k][m] >= THR.get(k, .5)).mean() for k in MODELS}})
    rows.append({"fake_type": "Real resumes: false-positive rate",
                 **{LABEL[k]: (S[k][ft[idx] == "real"] >= THR.get(k, .5)).mean() for k in MODELS}})
    per_type = pd.DataFrame(rows).set_index("fake_type").round(3)
    per_type.to_csv(RESULTS / "per_type_recall.csv")
    print(per_type.to_string())

    # ---- post-hoc safety net: combined OR anomaly >= 0.97 (computed from saved OOF scores; NOT pre-registered)
    net = []
    for sc in SCEN_ORDER:
        ii, SS = load_oof(sc)
        for name, s in [("combined", SS["combined"]), ("combined OR anomaly>=0.97 (post-hoc)",
                                                      np.maximum(SS["combined"] >= .5, SS["anomaly"] >= .97).astype(float))]:
            net.append({"variant": name, "scenario": sc, **metrics(y[ii], s)})
    net = pd.DataFrame(net)
    net.to_csv(RESULTS / "safety_net_posthoc.csv", index=False)
    print(net.pivot(index="scenario", columns="variant", values="f1").round(3))

    # ---- ablation of the combined model (all scenarios; held-out types averaged)
    abl = []
    variants = [("full model (v3, LR fusion)", (), False, "lr"), ("- text score", ("text",), False, "lr"),
                ("- consistency XGB score", ("consistency",), False, "lr"), ("- anomaly score", ("anomaly",), False, "lr"),
                ("text only via fusion", ("consistency", "anomaly"), False, "lr"),
                ("v2: XGB stacker on all features", (), False, "xgb"),
                ("v1: v2 + text model trained on all labels", (), True, "xgb")]
    for name, drop, v1, comb in variants:
        p, r = run(df, F, emb, con, sty, folds, drop_groups=drop, which=["combined"], v1=v1, combiner=comb)
        for s in p:
            abl.append({"variant": name, "scenario": s, **metrics(y[r[s]], p[s]["combined"])})
    abl = pd.DataFrame(abl)
    abl.to_csv(RESULTS / "ablation.csv", index=False)
    abl["group"] = abl.scenario.map(lambda s: "heldout_mean" if s.startswith("holdout") else s)
    summ = abl.groupby(["variant", "group"])[["f1", "auc"]].mean().unstack().round(3)
    summ = summ.reindex([v[0] for v in variants])
    summ.to_csv(RESULTS / "ablation_summary.csv")
    print(summ.to_string())

    explain(df, F, emb, why, con, sty, ft, folds)
    idx, S = load_oof("in_dist")

    # ---- false-positive rate on REAL resumes by job category (in-distribution OOF)
    rm = ft[idx] == "real"
    cat = pd.DataFrame({"category": df.category.values[idx][rm], "combined": S["combined"][rm] >= .5,
                        "tfidf_lr": S["tfidf_lr"][rm] >= .5, "text": S["text"][rm] >= .5})
    fpr = cat.groupby("category").agg(n=("combined", "size"), fpr_combined=("combined", "mean"),
                                      fpr_text=("text", "mean"), fpr_tfidf=("tfidf_lr", "mean")).round(3)
    fpr.sort_values("fpr_combined", ascending=False).to_csv(RESULTS / "fpr_by_category.csv")
    print(fpr.sort_values("fpr_combined", ascending=False).to_string())

    # ---- stretch goal: humanized LLM resumes, evaluated as an unseen generator
    from extract_features import distilbert_embeddings, make_skill_sim
    llm_idx = np.where(np.isin(ft, ["llm_nano", "llm_qwen"]))[0]
    rngh = random.Random(1)
    htext = [humanize(df.text[i], rngh) for i in llm_idx]
    sim = make_skill_sim()
    hF = []
    for t in htext:
        f, _ = consistency_features(t, sim)
        f.update(stylometry(t))
        hF.append(f)
    hF = pd.DataFrame(hF).reindex(columns=F.columns).fillna(0)
    hemb = distilbert_embeddings(htext)
    df2 = pd.concat([df, df.iloc[llm_idx].assign(text=htext, fake_type=lambda d: d.fake_type + "_humanized")], ignore_index=True)
    F2 = pd.concat([F, hF], ignore_index=True)
    emb2 = np.vstack([emb, hemb])
    n0 = len(df)
    hum = []
    for g in ["llm_nano", "llm_qwen"]:
        for variant in [g, g + "_humanized"]:
            sc = {variant: (scenarios()[f"unseen_{g}"][0], [variant])}
            folds2 = [(tr_, np.concatenate([te_, n0 + np.where(np.isin(df.group.values[llm_idx], df.group.values[te_]))[0]]))
                      for tr_, te_ in folds]
            p, r = run(df2, F2, emb2, con, sty, folds2, which=MODELS, scen=sc)
            for mm in MODELS:
                hum.append({"generator": g, "variant": "humanized" if "humanized" in variant else "original", "model": LABEL[mm],
                            **metrics(df2.label.values[r[variant]], p[variant][mm], THR.get(mm, .5))})
    hum = pd.DataFrame(hum)
    hum.to_csv(RESULTS / "humanized.csv", index=False)
    print(hum.pivot_table(index=["generator", "model"], columns="variant", values=["precision", "recall", "f1", "auc"]).round(3).to_string())


if __name__ == "__main__":
    main()
