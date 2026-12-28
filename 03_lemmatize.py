import argparse
import sqlite3
from pathlib import Path

import spacy_udpipe
from spacy.lang.sv.stop_words import STOP_WORDS

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
parser.add_argument("--table", choices=["articles", "pred_articles"], default="articles",
                    help="articles = topic modelling sample, pred_articles = forecasting sample")
ARGS = parser.parse_args()
TABLE = ARGS.table

# Configuration
DB_PATH = Path(ARGS.db)
SOURCE_COLUMN = "clean_text"

nlp = spacy_udpipe.load("sv")


def doc_to_lemmas(doc):
    lemmas_all = []
    lemmas_nostop = []
    bigrams_nostop = []

    for sent in doc.sents:
        sent_lemmas_nostop = []

        for token in sent:
            if token.is_space:
                continue
            # Drop proper nouns
            if token.pos_ == "PROPN":
                continue

            lemma = (token.lemma_ or token.text).lower()

            # Drop tokens without letters
            if not any(ch.isalpha() for ch in lemma):
                continue

            lemmas_all.append(lemma)

            # Remove stop words
            if lemma not in STOP_WORDS:
                lemmas_nostop.append(lemma)
                sent_lemmas_nostop.append(lemma)

        # Bigrams within the sentence only
        for w1, w2 in zip(sent_lemmas_nostop, sent_lemmas_nostop[1:]):
            bigrams_nostop.append(f"{w1}_{w2}")

    return (
        " ".join(lemmas_all).strip(),
        " ".join(lemmas_nostop).strip(),
        " ".join(bigrams_nostop).strip(),
    )


def main():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL;")
    cur = conn.cursor()

    # Create the columns if missing
    for col_def in [
        "udpipe_lemma_all TEXT",
        "udpipe_lemma_nostop TEXT",
        "udpipe_bigram_nostop TEXT",
    ]:
        try:
            cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN {col_def};")
            conn.commit()
        except sqlite3.OperationalError:
            pass

    # Fetch rows that have not been lemmatised
    cur.execute(f"""
        SELECT id, {SOURCE_COLUMN}
        FROM {TABLE}
        WHERE {SOURCE_COLUMN} IS NOT NULL
          AND TRIM({SOURCE_COLUMN}) <> ''
          AND (udpipe_lemma_all IS NULL OR TRIM(udpipe_lemma_all) = '')
    """)

    BATCH_SIZE_DB = 500
    BATCH_SIZE_NLP = 32

    while True:
        rows = cur.fetchmany(BATCH_SIZE_DB)
        if not rows:
            break

        ids = [row[0] for row in rows]
        texts = [row[1] for row in rows]

        docs = nlp.pipe(texts, batch_size=BATCH_SIZE_NLP)

        updates = []
        for art_id, doc in zip(ids, docs):
            lemma_all, lemma_nostop, bigram_nostop = doc_to_lemmas(doc)
            updates.append((lemma_all, lemma_nostop, bigram_nostop, art_id))

        cur.executemany(
            f"""
            UPDATE {TABLE}
            SET udpipe_lemma_all = ?,
                udpipe_lemma_nostop = ?,
                udpipe_bigram_nostop = ?
            WHERE id = ?;
            """,
            updates,
        )
        conn.commit()

    conn.close()

    print("Done")


if __name__ == "__main__":
    main()
