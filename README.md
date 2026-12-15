# Detecting Fabricated and Inconsistent Resumes

> Research prototype only. Do not use this project to reject, rank, or make employment decisions about people.
> A flag is a prompt for human review, not evidence that a resume or applicant is fraudulent.

Scores resumes for human review by combining three signals: (1) text authorship (P(LLM-written) from frozen
DistilBERT embeddings + stylometry), (2) a supervised career-consistency model (XGBoost), and (3) a one-class
consistency anomaly score fitted on real resumes only. Each flag comes with a plain-language explanation.
The checked-in reports keep metadata only; detailed explanations can contain resume fragments and are not
exported to the public artifacts.

## Pipeline (run from this folder, in order)

| Step | Command | Output |
|---|---|---|
| 1a. LLM fakes via OpenAI (needs `OPENAI_API_KEY` env var) | `python src/generate_openai.py 600`<br>`python src/generate_openai.py 300 gpt-5-nano nano` | `data/llm_gpt.csv`, `data/llm_nano.csv` |
| 1b. LLM fakes, local CPU model (slow) | `python src/generate_llm.py Qwen/Qwen2.5-0.5B-Instruct qwen 31 16` | `data/llm_qwen.csv` |
| 2. Dataset (PII scrub + 5 rule corruptions) | `python src/build_dataset.py` | `data/dataset.pkl` |
| 3. Features + DistilBERT embeddings (~40 min CPU) | `python src/extract_features.py` | `data/features.pkl`, `data/distilbert_emb.npy` |
| 4. Main experiments (5-fold grouped CV, 8 scenarios) | `python src/experiments.py` | `results/main_results.csv`, `results/oof_*.npy` |
| 5. Analysis: tables, ablation, explanations, fairness, humanized test, figures (~30 min) | `python src/analysis.py` | `results/*.csv`, `results/figures/*.png` |
| 6. Parse-quality sample for manual checking | `python src/parse_sample.py` | `results/parse_check_sample.csv` |
| 7. Guideline extras: ROC/PR curves, confusion matrices, fold sizes, overfitting gap, hyperparameters, data examples, failure cases | `python src/extra_report_items.py` | `results/figures/fig3_roc_pr_curves.png` + CSVs |

Data: Kaggle Resume Dataset (2,484 resumes, 24 categories; Hugging Face mirror `Lakshmi12/Resume_Dataset`),
saved locally as `data/raw/Resume.csv`. The raw download is intentionally not included in this repository.
Step 2 removes email addresses, phone numbers, and URLs, but this is not a guarantee of anonymization; inspect
any source data before sharing it.

Source files: `common.py` (paths, rendering), `parse.py` (job/skill/date parser), `corrupt.py` (5 corruption
types), `features.py` (consistency + stylometry features, rules), `experiments.py` (models + protocol),
`analysis.py` (everything downstream).

## Setup

```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Tested with Python 3 on CPU. Download `Resume.csv` from the Kaggle Resume Dataset
(https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) and save it as `data/raw/Resume.csv`.

## What is in this repository

- `src/`: all code (steps above).
- `data/llm_*.csv`: generated synthetic resumes (GPT-4o-mini, GPT-5-nano, Qwen2.5-0.5B), so step 1 can be skipped.
  They include stable anonymized source-group identifiers for reproducible splitting; these are not applicant
  identities. The raw Kaggle data and the large intermediate files (`dataset.pkl`, `features.pkl`,
  `distilbert_emb.npy`) are not included; steps 2-3 recreate them.
- `results/`: all result tables, out-of-fold predictions (`oof_*.npy`) and figures.
- `paper/verify_numbers.py`: recomputes every number cited in the report from the saved results
  (no retraining); output in `paper/verification/`. Needs the outputs of steps 2-3.

## Key results (5-fold CV grouped by source resume)

| Model | In-dist. F1 / AUC | Held-out types F1 / AUC | Unseen GPT-5-nano F1 / AUC |
|---|---|---|---|
| TF-IDF + LR | 0.64 / 0.76 | 0.07 / 0.50 | 0.79 / 1.00 |
| Consistency XGBoost | 0.80 / 0.87 | 0.14 / 0.50 | 0.50 / 0.88 |
| Anomaly score | 0.23 / 0.59 | 0.25 / 0.72 | 0.00 / 0.13 |
| Text model | 0.45 / 0.65 | 0.00 / 0.50 | 0.90 / 1.00 |
| Combined (fusion) | 0.80 / 0.88 | 0.16 / 0.54 | 0.59 / 0.95 |

Caveat: a classifier that sees only the formatting of the text separates real from generated resumes
with AUC 0.99 (real resumes were extracted from PDFs, generated ones were not), so LLM-detection results
are an upper bound. All fraud in this dataset is synthetic.

## Interpretation and limitations

This is a controlled research benchmark made from one public resume dataset, synthetic rule-based corruptions,
and generated resumes. “Fraud” is a dataset label, not a verified real-world outcome. The model has not been
validated for a specific employer, population, language, document format, or hiring workflow.

The headline in-distribution combined score is F1 0.795 and AUC 0.876, but it is not a deployment estimate.
When corruption types are held out, the combined model averages only F1 0.155 and AUC 0.535. On unseen
generators, performance varies substantially: F1 is 0.587 on the 300-row nano set and 0.061 on the 31-row
Qwen set. The Qwen estimate is especially uncertain because its test set is small.

Simple formatting-only features separate real and generated resumes with AUC about 0.99. Therefore the
LLM-detection results should not be read as reliable authorship or deception detection.

The Kaggle dataset remains subject to its original terms and attribution requirements; review those terms before
redistribution or commercial use. The source code in this repository is released under the MIT License; the Kaggle
dataset and downloaded model assets remain subject to their own terms.

## Public-data safety

- Never commit `data/raw/Resume.csv`, `.env`, API keys, model tokens, or downloaded model caches.
- Treat every resume as potentially personal data even after the included scrubber runs. Review new data and
  derived excerpts for names, contact details, URLs, and other identifiers before sharing.
- The OpenAI generation script sends prompt data to the API. Use only data you are authorized to send, and review
  the provider’s current data-use terms before running it.
- Report suspected leaked credentials or personal data privately; see `SECURITY.md`.

## Contributing

Contributions are welcome, but do not submit raw resumes, personal data, API keys, generated model caches, or
unreviewed excerpts. Keep changes reproducible and document any change to the dataset, split protocol, or metric
definitions. The checked-in result tables are reference outputs; changing source code does not automatically update
them.
