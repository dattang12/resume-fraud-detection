"""Compute consistency + stylometry features and frozen DistilBERT embeddings for data/dataset.pkl.
Outputs data/features.pkl and data/distilbert_emb.npy (row-aligned with the dataset)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA  # noqa: E402
from features import TEXT_CHARS, consistency_features, stylometry  # noqa: E402


def make_skill_sim():
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    cache = {}

    def emb(xs):
        new = [x for x in xs if x not in cache]
        if new:
            for x, v in zip(new, st.encode(new, normalize_embeddings=True, batch_size=64)):
                cache[x] = v
        return np.stack([cache[x] for x in xs])

    def sim(skills, exp_text):
        # similarity of each skill to its best-matching chunk of the experience text
        chunks = [exp_text[i:i + 300] for i in range(0, len(exp_text), 300)][:10]
        e_chunks = st.encode(chunks, normalize_embeddings=True)
        return (emb(skills) @ e_chunks.T).max(axis=1)
    return sim


def distilbert_embeddings(texts, bs=16):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased").eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok([t[:TEXT_CHARS] for t in texts[i:i + bs]], truncation=True, max_length=384, padding=True, return_tensors="pt")
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        out.append(((h * m).sum(1) / m.sum(1)).numpy())  # mean pooling
        if i % 800 == 0:
            print("emb", i, flush=True)
    return np.concatenate(out)


def main():
    torch.set_num_threads(4)
    df = pd.read_pickle(DATA / "dataset.pkl")
    sim = make_skill_sim()
    t0 = time.time()
    feats, whys = [], []
    for i, t in enumerate(df.text):
        f, w = consistency_features(t, sim)
        f.update(stylometry(t))
        feats.append(f)
        whys.append(w)
        if i % 1000 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
    F = pd.DataFrame(feats)
    F["why"] = whys
    F.index = df.index
    F.to_pickle(DATA / "features.pkl")
    if "--no-emb" not in sys.argv:
        np.save(DATA / "distilbert_emb.npy", distilbert_embeddings(df.text.tolist()))
    print("done", F.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
