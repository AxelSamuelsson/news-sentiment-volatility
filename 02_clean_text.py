import argparse
import sqlite3
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
parser.add_argument("--table", choices=["articles", "pred_articles"], default="articles",
                    help="articles = topic modelling sample, pred_articles = forecasting sample")
ARGS = parser.parse_args()
TABLE = ARGS.table

# Configuration
BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "Data"
DB_PATH = Path(ARGS.db)

# Text cleaning
def clean_text(raw: str | None) -> str:
    if raw is None:
        return ""

    text = raw.replace("<br>", " ").replace("\r", " ")

    # Remove a stray leading "o"
    text = re.sub(r"^o[\s.]", " ", text, flags=re.IGNORECASE)

    # Remove links
    text = re.sub(r"http\S+", " ", text)

    # Keep only letters (including Swedish), periods and whitespace
    text = re.sub(r"[^A-Za-zÅÄÖåäö.\s]", " ", text)

    # Remove digits
    text = re.sub(r"\d+", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Remove web addresses
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)


    return text



def main():
    print(f"Opening database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Add the clean_text column if it does not exist
    try:
        cur.execute(f"ALTER TABLE {TABLE} ADD COLUMN clean_text TEXT;")
        conn.commit()
        print(f"Added column 'clean_text' to table '{TABLE}'.")
    except sqlite3.OperationalError as e:
        # SQLite raises if the column already exists
        if "duplicate column name" in str(e).lower():
            print("Column 'clean_text' already exists, skipping ALTER TABLE.")
        else:
            raise

    # Fetch ids and original text
    cur.execute(f"SELECT id, text FROM {TABLE};")
    rows = cur.fetchall()
    print(f"Fetched {len(rows)} articles from the database.")

    # Clean the text
    updates = []
    for art_id, raw_text in rows:
        cleaned = clean_text(raw_text)
        updates.append((cleaned, art_id))

    # Store the cleaned text in the new column
    cur.executemany(
        f"UPDATE {TABLE} SET clean_text = ? WHERE id = ?;",
        updates
    )
    conn.commit()

    # Sanity check
    count = cur.execute(
        f"SELECT COUNT(*) FROM {TABLE} WHERE clean_text IS NOT NULL;"
    ).fetchone()[0]

    conn.close()
    print(f"Done. Rows with clean_text: {count}")


if __name__ == "__main__":
    main()
