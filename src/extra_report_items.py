"""Extra items required by the report guidelines:
ROC/PR curves + confusion matrices, fold sizes, train-vs-test (overfitting) gap, hyperparameter table,
a real-vs-corrupted data example, and qualitative failure cases."""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from analysis import LABEL, TYPE_LABEL, load_oof  # noqa: E402
from common import FIG, RESULTS  # noqa: E402
from experiments import CORR, MODELS, THR, Models, load, scenarios  # noqa: E402

COLORS = {"tfidf_lr": "#257de0", "rules": "#f47230", "anomaly": "#00b894", "consistency": "#f2a600",
          "text": "#ee7fac", "combined": "#0b0b0b"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})


def curves(df):
    """ROC (in-distribution) and precision-recall (in-distribution) for all models; ROC for unseen GPT-5-nano."""
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.75))  # printed width: font sizes are printed sizes
    for ax, sc, kind, title in [(axes[0], "in_dist", "roc", "ROC (in-dist.)"),
                                (axes[1], "in_dist", "pr", "Precision-recall (in-dist.)"),
                                (axes[2], "holdout_title_inflation", "roc", "ROC (held-out title infl.)")]:
        idx, S = load_oof(sc)
        y = df.label.values[idx]
        for m in MODELS:
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, S[m])
                ax.plot(fpr, tpr, color=COLORS[m], lw=1.4 if m == "combined" else 1.1, label=LABEL[m])
                ax.text(0.98, 0.02 + 0.088 * MODELS[::-1].index(m), f"{roc_auc_score(y, S[m]):.2f}", color=COLORS[m],
                        ha="right", fontsize=9.5, transform=ax.transAxes, fontweight="bold")
            else:
                p, r, _ = precision_recall_curve(y, S[m])
                ax.plot(r, p, color=COLORS[m], lw=1.4 if m == "combined" else 1.1, label=LABEL[m])
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=0.8, ls="--")
            ax.set_xlabel("false-positive rate")
            ax.set_ylabel("true-positive rate")
            ax.text(0.98, 0.02 + 0.088 * len(MODELS), "AUC", ha="right", fontsize=9.5, transform=ax.transAxes)
        else:
            ax.set_xlabel("recall")
            ax.set_ylabel("precision")
            ax.axhline(y.mean(), color="#c2c2c2", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#e7e7e7")
        ax.set_axisbelow(True)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, fontsize=10, frameon=False, loc="lower center")
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(FIG / "fig3_roc_pr_curves.png", dpi=300)
    plt.close(fig)


def confusions(df):
    rows = []
    for sc in ["in_dist", "unseen_llm_nano"]:
        idx, S = load_oof(sc)
        y = df.label.values[idx]
        for m in ["combined", "text", "consistency", "tfidf_lr"]:
            tn, fp, fn, tp = confusion_matrix(y, S[m] >= THR.get(m, .5)).ravel()
            rows.append({"scenario": sc, "model": LABEL[m], "TN (real kept)": tn, "FP (real flagged)": fp,
                         "FN (fake missed)": fn, "TP (fake flagged)": tp})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "confusion_matrices.csv", index=False)
    print(out.to_string(index=False))


def fold_sizes(df, folds):
    rows = []
    for k, (tr, te) in enumerate(folds):
        rows.append({"fold": k, "train_total": len(tr), "train_real": int((df.label.values[tr] == 0).sum()),
                     "train_fake": int(df.label.values[tr].sum()), "test_total": len(te),
                     "test_real": int((df.label.values[te] == 0).sum()), "test_fake": int(df.label.values[te].sum()),
                     "test_groups": df.group.values[te].astype(str).size and len(set(df.group.values[te]))})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "fold_sizes.csv", index=False)
    print(out.to_string(index=False))


def overfit_gap(df, F, emb, con, sty, folds):
    """Training-set vs held-out-fold AUC for each model (in-distribution, all 5 folds)."""
    tr_types = scenarios()["in_dist"][0]
    ok = (df.fake_type.values == "real") | np.isin(df.fake_type.values, tr_types)
    rows = []
    for k, (tr, te) in enumerate(folds):
        tr, te = tr[ok[tr]], te[ok[te]]
        m = Models(df, F, emb, con, sty).fit(tr, MODELS)
        s_tr, s_te = m.score(tr), m.score(te)
        for name in MODELS:
            rows.append({"fold": k, "model": LABEL[name], "train_auc": roc_auc_score(df.label.values[tr], s_tr[name]),
                         "test_auc": roc_auc_score(df.label.values[te], s_te[name])})
    out = pd.DataFrame(rows).groupby("model")[["train_auc", "test_auc"]].mean()
    out["gap"] = out.train_auc - out.test_auc
    out = out.round(3)
    out.to_csv(RESULTS / "overfit_train_vs_test_auc.csv")
    print(out.to_string())


def hyperparams():
    rows = [
        ("TF-IDF + LR", "word 1-2-grams, min_df=2, max_features=50,000, sublinear tf; LR C=4, class_weight=balanced; first 2,500 chars",
         "common defaults, not tuned"),
        ("Rules", "5 rules; threshold = max(hand-set floor, 97th percentile of real training resumes); floors: overlap 6 mo, claim gap 5 yr, level jump 3, desc. Jaccard 0.5, low-sim skills 3",
         "floors set by hand before experiments; percentile chosen to cap FPR at a few %"),
        ("Consistency anomaly", "12 features; s_c = -log(1 - pct_c) with pct clipped at 0.999; flag at 95th percentile of real",
         "no labels used; 95% = 5% FPR budget by design"),
        ("Consistency XGB", "300 trees, depth 4, learning rate 0.08, subsample 0.9, colsample 0.8, scale_pos_weight = n_real/n_fake",
         "standard settings, not tuned (no separate validation set)"),
        ("Text model", "frozen distilbert-base-uncased, mean pooling, max 384 tokens of first 2,500 chars + 11 stylometry features; standardized; LR C=0.05, balanced",
         "small C because 779 features vs ~3k rows; not tuned"),
        ("Fusion", "LR (C=1, balanced) on logits of 3 scores; training scores out-of-fold (3-fold GroupKFold inside the training set)",
         "out-of-fold scores avoid stacking on overfit scores"),
        ("Skill similarity", "all-MiniLM-L6-v2 cosine between each skill and best 300-char chunk of experience text; 'low' < 0.15", "set by inspection"),
        ("Protocol", "5-fold GroupKFold by source resume; decision threshold 0.5 (0.95 for anomaly)", "group split prevents leakage"),
    ]
    out = pd.DataFrame(rows, columns=["component", "settings", "how chosen"])
    out.to_csv(RESULTS / "hyperparameters.csv", index=False)


def data_example(df):
    """Write safe metadata about each example type without exporting resume text."""
    rows = []
    for t in CORR:
        r = df[df.fake_type == t].iloc[3]
        rows.append({"type": TYPE_LABEL[t], "change_log": r.note})
    rows.append({"type": "LLM: GPT-4o-mini", "change_log": "fully generated"})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "data_examples.csv", index=False)


def failures(df, F, why):
    """Qualitative failure cases from the in-distribution out-of-fold predictions."""
    idx, S = load_oof("in_dist")
    s = S["combined"]
    ft = df.fake_type.values[idx]
    rows = []
    fp = np.argsort(-np.where(ft == "real", s, -1))[:6]  # most confident false positives
    for i in fp:
        r = idx[i]
        rows.append({"kind": "false positive (real flagged)", "category": df.category[r], "risk": round(s[i], 3),
                     "type": "real"})
    for t in ["date_overlap", "skill_mismatch", "title_inflation"]:  # most confidently missed fakes per type
        cand = np.where(ft == t)[0]
        for i in cand[np.argsort(s[cand])][:2]:
            r = idx[i]
            rows.append({"kind": f"false negative ({TYPE_LABEL[t]})", "category": df.category[r],
                         "risk": round(s[i], 3), "type": t})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "failure_cases.csv", index=False)
    pd.set_option("display.max_colwidth", 160)
    print(out[["kind", "risk", "type"]].to_string(index=False))


def main():
    df, F, emb, why, con, sty = load()
    folds = list(GroupKFold(5).split(df, df.label, df.group))
    curves(df)
    if "--figure-only" in sys.argv:
        return
    confusions(df)
    fold_sizes(df, folds)
    hyperparams()
    data_example(df)
    failures(df, F, why)
    overfit_gap(df, F, emb, con, sty, folds)


if __name__ == "__main__":
    main()
