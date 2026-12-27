"""MODEGATE-P0X §3: Amazon content channels (pre-registered, exactly two).

PRIMARY: sentence-embedding of item text (title + description concatenated)
via sentence-transformers/all-MiniLM-L6-v2 (one-pass GPU job).
SECONDARY: TF-IDF over the same text, capped to max_features=5000 -- learned
directly from the id_tags_tf-idf.tsv.bz2 disaster in Probe 2 (178,109
uncapped columns OOM-killed the machine); capping keeps this a plain dense
array exactly like M4A's genres/lyrics TF-IDF channels, no sparse-path needed.

Streams the 2.8GB metadata JSONL rather than loading it whole, and only keeps
text for items that survived 5-core (207,649 of them), keyed by item2id from
preprocess.py's meta.pkl.

Run from repo root. Checks nvidia-smi before the GPU embedding pass.
    conda run -n posthoc-control python probes/p2_amazon/embed_content.py
"""
import os
import sys
import json
import pickle
import subprocess

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
META_JSONL = os.path.join(REPO_ROOT, 'data/amazon2023_raw/meta_jsonl/meta_Beauty_and_Personal_Care.jsonl')
PROCESSED_DIR = os.path.join(REPO_ROOT, 'data/amazon2023_processed/beauty_personal_care')
OUT_DIR = os.path.join(REPO_ROOT, 'data/amazon2023_content/beauty_personal_care')
TFIDF_MAX_FEATURES = 5000
MINILM_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def check_gpu():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                          capture_output=True, text=True)
    procs = [l for l in out.stdout.strip().splitlines() if l.strip()]
    print(f"nvidia-smi compute processes before starting: {procs if procs else 'none (idle)'}")
    return procs


def build_texts(item2id, n_items):
    texts = [''] * (n_items + 1)   # index 0 = pad, unused
    n_found = 0
    with open(META_JSONL, 'r') as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = rec.get('parent_asin')
            if asin is None or asin not in item2id:
                continue
            title = rec.get('title') or ''
            desc = rec.get('description') or []
            if isinstance(desc, list):
                desc = ' '.join(str(d) for d in desc)
            text = f"{title} {desc}".strip()
            texts[item2id[asin]] = text
            n_found += 1
    coverage = n_found / n_items * 100
    print(f"Matched metadata text for {n_found:,}/{n_items:,} items ({coverage:.2f}% coverage)")
    return texts, coverage


def main():
    with open(os.path.join(PROCESSED_DIR, 'meta.pkl'), 'rb') as f:
        meta = pickle.load(f)
    item2id, n_items = meta['item2id'], meta['n_items']

    print("Streaming metadata JSONL for title+description text ...")
    texts, coverage = build_texts(item2id, n_items)
    n_empty = sum(1 for t in texts[1:] if not t)
    print(f"{n_empty:,} items have empty text (no metadata match or blank title/description)")

    os.makedirs(OUT_DIR, exist_ok=True)

    # --- SECONDARY: TF-IDF, capped, CPU ---
    from sklearn.feature_extraction.text import TfidfVectorizer
    print(f"Fitting TF-IDF (max_features={TFIDF_MAX_FEATURES}) ...")
    vec = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)
    tfidf_sparse = vec.fit_transform(texts[1:])       # rows 1..n_items
    tfidf_emb = np.zeros((n_items + 1, TFIDF_MAX_FEATURES), dtype=np.float32)
    tfidf_emb[1:] = tfidf_sparse.toarray().astype(np.float32)
    np.save(os.path.join(OUT_DIR, 'tfidf_emb.npy'), tfidf_emb)
    print(f"Saved TF-IDF embedding {tfidf_emb.shape}")
    del tfidf_sparse, tfidf_emb

    # --- PRIMARY: sentence-transformers, GPU ---
    check_gpu()
    import torch
    from sentence_transformers import SentenceTransformer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading {MINILM_MODEL} on {device} ...")
    model = SentenceTransformer(MINILM_MODEL, device=device)
    print(f"sentence-transformers version: {__import__('sentence_transformers').__version__}, "
          f"model: {MINILM_MODEL}, device: {device}")
    minilm_dim = model.get_sentence_embedding_dimension()
    minilm_emb = np.zeros((n_items + 1, minilm_dim), dtype=np.float32)
    batch_texts = [t if t else ' ' for t in texts[1:]]   # avoid empty-string edge cases in the encoder
    embs = model.encode(batch_texts, batch_size=256, show_progress_bar=True, convert_to_numpy=True)
    minilm_emb[1:] = embs.astype(np.float32)
    np.save(os.path.join(OUT_DIR, 'minilm_emb.npy'), minilm_emb)
    print(f"Saved MiniLM embedding {minilm_emb.shape}")

    with open(os.path.join(OUT_DIR, 'embed_provenance.json'), 'w') as f:
        json.dump({
            'text_coverage_pct': round(coverage, 2),
            'n_empty_text_items': n_empty,
            'primary_model': MINILM_MODEL,
            'primary_dim': minilm_dim,
            'primary_device': device,
            'secondary': 'TfidfVectorizer', 'secondary_max_features': TFIDF_MAX_FEATURES,
            'sklearn_tfidf_vocab_size_actual': len(vec.vocabulary_),
        }, f, indent=2)
    print("Saved embed_provenance.json")


if __name__ == '__main__':
    main()
