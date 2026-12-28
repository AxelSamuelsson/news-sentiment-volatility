import argparse
import sqlite3
import subprocess
from pathlib import Path

import pandas as pd

# Configuration

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
parser.add_argument("--mallet", default="mallet", help="path to the MALLET executable")
parser.add_argument("--model-dir", default="data/model")
ARGS = parser.parse_args()
MODEL_DIR = Path(ARGS.model_dir)

# SQLite database
DB_PATH = Path(ARGS.db)

# MALLET
MALLET_CMD = ARGS.mallet
INFERENCER_PATH = MODEL_DIR / "inferencer.mallet"

# Inference files
DATA_DIR = MODEL_DIR / "inference"
MALLET_INPUT_TXT = DATA_DIR / "mallet_input_test.txt"
MALLET_INPUT_MALLET = DATA_DIR / "mallet_input_test.mallet"
DOC_TOPICS_TEST = DATA_DIR / "doc_topics_test.txt"
MALLET_CORPUS = MODEL_DIR / "corpus.mallet"


# Table and columns
TABLE = "pred_articles"
TRIMMED_COL = "trimmed_tokens_uni"        # tokens the model was trained on
LEMMA_COL = "udpipe_lemma_all"     # tokens stored in score_articles

def build_mallet_input():
    """Write all forecasting-sample articles to a MALLET input file."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    query = f"""
        SELECT id, {TRIMMED_COL}
        FROM {TABLE}
        WHERE {TRIMMED_COL} IS NOT NULL
          AND TRIM({TRIMMED_COL}) <> ''
    """

    rows = cur.execute(query).fetchall()
    conn.close()

    print(f"[1] Found {len(rows)} articles in table {TABLE}.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with MALLET_INPUT_TXT.open("w", encoding="utf-8") as f:
        for art_id, toks in rows:
            toks = (toks or "").replace("\n", " ").strip()
            if not toks:
                continue
            # MALLET import-file format: <id> <label> <text>
            f.write(f"{art_id} {toks}\n")

    print(f"[1] Wrote MALLET input to: {MALLET_INPUT_TXT}")


def run_mallet_inference():
    print("[2] Running mallet import-file with the training corpus pipe...")

    cmd_import = [
        MALLET_CMD,
        "import-file",
        "--input", str(MALLET_INPUT_TXT),
        "--output", str(MALLET_INPUT_MALLET),
        "--keep-sequence",
        "--use-pipe-from", str(MALLET_CORPUS)  # use the training corpus pipe
    ]
    subprocess.run(cmd_import, check=True)
    print(f"[2] Created MALLET file: {MALLET_INPUT_MALLET}")

    print("[3] Running mallet infer-topics...")
    cmd_infer = [
        MALLET_CMD,
        "infer-topics",
        "--inferencer", str(INFERENCER_PATH),
        "--input", str(MALLET_INPUT_MALLET),
        "--output-doc-topics", str(DOC_TOPICS_TEST)
    ]
    subprocess.run(cmd_infer, check=True)
    print(f"[3] Wrote topic weights to: {DOC_TOPICS_TEST}")


def parse_doc_topics(doc_topics_path: Path) -> pd.DataFrame:
    """
    Read a MALLET doc-topics file of the form:
    '#doc name topic proportion ...'
    0 <id> p0 p1 ... pK

    Returns a DataFrame with columns:
    id, topic_0, topic_1, ...
    """
    print(f"[4] Reading doc_topics from: {doc_topics_path}")

    rows = []
    n_topics = None

    with doc_topics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            # at least: index, id, one topic weight
            if len(parts) < 3:
                continue

            doc_id = parts[1]
            try:
                weights = [float(x) for x in parts[2:]]
            except ValueError:
                # skip rows that cannot be parsed
                continue

            if n_topics is None:
                n_topics = len(weights)
            elif len(weights) != n_topics:
                # warn if the number of topics differs between rows
                print(f"Warning: unexpected number of topics for id {doc_id}")

            row = {"id": doc_id}
            for i, w in enumerate(weights):
                row[f"topic_{i}"] = w
            rows.append(row)

    if not rows:
        raise ValueError("The doc_topics file is empty or could not be parsed.")

    df = pd.DataFrame(rows)

    # make sure every topic column exists
    topic_cols = [f"topic_{i}" for i in range(n_topics)]
    for col in topic_cols:
        if col not in df.columns:
            df[col] = 0.0

    df = df[["id"] + topic_cols]

    print(f"[4] Documents: {len(df)}, topics: {n_topics}")
    return df


def build_score_articles(df_topics: pd.DataFrame):
    """
    Join topic weights with article metadata, pick the top article
    per day and topic, and write the score_articles table.
    """
    print("[5] Building the score_articles table...")

    conn = sqlite3.connect(DB_PATH)

    df_meta = pd.read_sql_query(
        f"SELECT id, pub_date, {LEMMA_COL} FROM {TABLE};",
        conn
    )

    df = df_topics.merge(df_meta, on="id", how="inner")

    df["date"] = pd.to_datetime(df["pub_date"]).dt.date

    topic_cols = [c for c in df.columns if c.startswith("topic_")]

    df = df.sort_values(["date"])
    unique_dates = sorted(df["date"].unique())
    result = pd.DataFrame(index=unique_dates)

    for col in topic_cols:
        idx = df.groupby("date")[col].idxmax()
        best = df.loc[idx, ["date", "id", LEMMA_COL]].set_index("date")

        best["cell"] = best.apply(
            lambda r: f"{r['id']}\n{r[LEMMA_COL] if r[LEMMA_COL] is not None else ''}",
            axis=1
        )

        result[col] = best["cell"]

    result = result.reset_index().rename(columns={"index": "date"})

    result.to_sql("score_articles", conn, if_exists="replace", index=False)
    conn.close()

    print("[5] Done. First rows:")
    print(result.head())


def main():
    build_mallet_input()
    run_mallet_inference()
    df_topics = parse_doc_topics(DOC_TOPICS_TEST)
    build_score_articles(df_topics)
    print("All done.")


if __name__ == "__main__":
    main()
