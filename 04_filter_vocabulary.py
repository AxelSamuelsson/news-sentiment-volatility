"""Remove surnames and extra stop words, then trim the vocabulary with TF-IDF."""
import argparse
import re
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
parser.add_argument("--table", choices=["articles", "pred_articles"], default="articles",
                    help="articles = topic modelling sample, pred_articles = forecasting sample")
parser.add_argument("--surnames", default="data/namnscb.txt", help="one surname per line")
ARGS = parser.parse_args()

TABLE = ARGS.table
DB_PATH = Path(ARGS.db)
SURNAME_PATH = Path(ARGS.surnames)

SOURCE_COLUMN = "udpipe_lemma_nostop"
TARGET_COLUMN = "trimmed_tokens_uni"

# Keep words above this percentile of global TF-IDF (75 = roughly the top 25%)
TFIDF_CUTOFF_PERCENTILE = 75

# Extra domain-specific stop words
EXTRA_STOPWORDS = {"skola", "dag", "år", "vecka", "idag", "igår", "se", "denna", "gång", "värld", "of"}


def load_surnames(path: Path):
    with path.open(encoding="utf-8") as f:
        return set(line.strip().lower() for line in f if line.strip())


def fetch_texts():
    """Fetch ids and tokens from the database."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(f"""
        SELECT id, {SOURCE_COLUMN}
        FROM {TABLE}
        WHERE {SOURCE_COLUMN} IS NOT NULL
          AND TRIM({SOURCE_COLUMN}) <> ''
    """)
    rows = cur.fetchall()
    conn.close()

    ids = [row[0] for row in rows]
    docs = [row[1].split() for row in rows]
    return ids, docs


def clean_token(t: str):
    """Drop tokens that are only periods and strip leading periods."""
    if re.fullmatch(r'[.\u2026]+', t):
        return None
    cleaned = re.sub(r'^[.\u2026]+', '', t)
    return cleaned if cleaned else None


def main():
    ids, docs = fetch_texts()
    num_docs = len(docs)
    if num_docs == 0:
        print("No documents to process.")
        return

    # Step 1: remove period noise
    docs = [[ct for t in tokens if (ct := clean_token(t))] for tokens in docs]

    # Step 2: remove surnames and single characters
    surnames = load_surnames(SURNAME_PATH)
    print(f"Surnames in list: {len(surnames)}")
    docs = [[t for t in tokens if t.lower() not in surnames] for tokens in docs]
    docs = [[t for t in tokens if len(t) > 1] for tokens in docs]

    # Step 3: remove extra stop words
    docs = [[t for t in tokens if t not in EXTRA_STOPWORDS] for tokens in docs]

    total_tokens_before = sum(len(tokens) for tokens in docs)
    doc_freq = Counter()
    for tokens in docs:
        doc_freq.update(set(tokens))
    print(f"Documents: {num_docs}")
    print(f"Tokens before TF-IDF trimming: {total_tokens_before}")
    print(f"Vocabulary size: {len(doc_freq)}")

    # Step 4: TF-IDF trimming, scoring each word by its maximum over all documents
    vectorizer = TfidfVectorizer(
        tokenizer=lambda s: s.split(),
        preprocessor=None,
        lowercase=False,
        token_pattern=None,
    )
    tfidf_matrix = vectorizer.fit_transform([" ".join(tokens) for tokens in docs])
    feature_names = np.array(vectorizer.get_feature_names_out())
    global_tfidf = tfidf_matrix.max(axis=0).toarray().ravel()

    cutoff = np.percentile(global_tfidf, TFIDF_CUTOFF_PERCENTILE)
    allowed_words = set(feature_names[global_tfidf > cutoff])
    print(f"Vocabulary size after trimming: {len(allowed_words)}")

    trimmed_texts = [" ".join(t for t in tokens if t in allowed_words) for tokens in docs]

    # Step 5: save
    conn = sqlite3.connect(DB_PATH, timeout=10)
    cur = conn.cursor()
    try:
        cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN {TARGET_COLUMN} TEXT;")
        conn.commit()
    except sqlite3.OperationalError:
        pass  # column already exists

    cur.executemany(
        f"UPDATE {TABLE} SET {TARGET_COLUMN} = ? WHERE id = ?;",
        [(txt, art_id) for art_id, txt in zip(ids, trimmed_texts)]
    )
    conn.commit()
    conn.close()
    print(f"Done. Saved in column: {TARGET_COLUMN}")


if __name__ == "__main__":
    main()
