import argparse
import sqlite3
from pathlib import Path
import subprocess

# Configuration
parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
parser.add_argument("--mallet", default="mallet", help="path to the MALLET executable")
parser.add_argument("--model-dir", default="data/model")
parser.add_argument("--topics", type=int, default=60)
parser.add_argument("--iterations", type=int, default=1000)
ARGS = parser.parse_args()

# Database
DB_PATH = Path(ARGS.db)
SOURCE_COLUMN = "trimmed_tokens_uni"   # preprocessed text

# MALLET executable
MALLET_PATH = ARGS.mallet

# Directory for MALLET files
BASE_DIR = Path(ARGS.model_dir)
BASE_DIR.mkdir(parents=True, exist_ok=True)

MALLET_INPUT = BASE_DIR / "mallet_input.txt"
MALLET_CORPUS = BASE_DIR / "corpus.mallet"
TOPIC_KEYS = BASE_DIR / "topic_keys.txt"
DOC_TOPICS = BASE_DIR / "doc_topics.txt"
INFERENCER = BASE_DIR / "inferencer.mallet"


# LDA parameters
NUM_TOPICS = ARGS.topics
NUM_ITER = ARGS.iterations


def export_for_mallet():
    """Step 1: export article tokens to mallet_input.txt."""
    print("Exporting trimmed_tokens to mallet_input.txt...")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(f"""
        SELECT id, {SOURCE_COLUMN}
        FROM articles
        WHERE {SOURCE_COLUMN} IS NOT NULL
          AND TRIM({SOURCE_COLUMN}) <> ''
    """)

    rows = cur.fetchall()
    conn.close()

    with MALLET_INPUT.open("w", encoding="utf-8") as f:
        for art_id, text in rows:
            # Format: <docid><TAB><text>
            f.write(f"{art_id}\t{text}\n")

    print(f"- Wrote {len(rows)} rows to {MALLET_INPUT}")

def run_mallet_import():
    """Step 2: run 'mallet import-file'."""
    print("Running MALLET import-file...")

    cmd = [
        MALLET_PATH,
        "import-file",
        "--input", str(MALLET_INPUT),
        "--output", str(MALLET_CORPUS),
        "--keep-sequence",
        "--token-regex", "\\S+",
        # No --line-regex: use the MALLET default
    ]

    print("Command:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"- Created corpus file: {MALLET_CORPUS}")



def run_mallet_train_topics():
    """Step 3: run 'mallet train-topics'."""
    print("Running MALLET train-topics...")

    cmd = [
        MALLET_PATH,
        "train-topics",
        "--input", str(MALLET_CORPUS),
        "--num-topics", str(NUM_TOPICS),
        "--num-iterations", str(NUM_ITER),
        "--output-topic-keys", str(TOPIC_KEYS),
        "--output-doc-topics", str(DOC_TOPICS),
        "--inferencer-filename", str(INFERENCER),
    ]

    subprocess.run(cmd, check=True)

    print(f"- Wrote topics to: {TOPIC_KEYS}")
    print(f"- Wrote document topics to: {DOC_TOPICS}")
    print(f"- Saved inferencer: {INFERENCER}")


def main():
    export_for_mallet()
    run_mallet_import()
    run_mallet_train_topics()
    print("\nDone. LDA training finished.")


if __name__ == "__main__":
    main()
