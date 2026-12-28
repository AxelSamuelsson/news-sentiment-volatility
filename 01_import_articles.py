# Parse Retriever news exports into SQLite

import argparse
import re
import sqlite3
import hashlib
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
parser.add_argument("--table", choices=["articles", "pred_articles"], default="articles",
                    help="articles = topic modelling sample, pred_articles = forecasting sample")
parser.add_argument("input", help="Retriever export (.txt) or a folder of exports")
ARGS = parser.parse_args()
TABLE = ARGS.table
SKIPPED = "skipped_articles" if TABLE == "articles" else "pred_skipped_articles"

input_path = Path(ARGS.input)
txt_files = sorted(input_path.glob("*.txt")) if input_path.is_dir() else [input_path]
Path(ARGS.db).parent.mkdir(parents=True, exist_ok=True)

def stable_id(title, source, pub_date):
    """Stable ID to avoid duplicates (MD5 of key fields)."""
    key = f"{title or ''}|{source or ''}|{pub_date or ''}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()

def parse_article(art: str) -> dict | None:
    # Normalise
    art_clean = art.replace("<br>", " ").replace("\r", "")
    lines = [l.strip() for l in art_clean.split("\n") if l.strip()]

    # At least two lines are required
    if len(lines) < 2:
        return None

    # The first line is the title
    title = lines[0]

    # The second line must hold source and date, otherwise it is not an article
    src_line = lines[1]
    m = re.match(r"^(.*?),\s*(\d{4}-\d{2}-\d{2})(?:\s+(\d{2}:\d{2}))?", src_line)

    if not m:
        return None

    source = m.group(1).strip()
    date = m.group(2)
    time = m.group(3) if m.group(3) else None
    pub_date = f"{date} {time}" if time else date

    # The body follows the print/web publication line
    tmatch = re.search(
        r"Publicerat (?:i print|på webb)\.\s*(.*?)(?=©|$)",
        art_clean,
        flags=re.S
    )

    if tmatch:
        text_body = tmatch.group(1).strip()
    else:
        # Fallback if that line is missing
        body = "\n".join(lines[2:])
        body = re.split(r"©", body, maxsplit=1)[0]
        text_body = body.strip() if body else None

    # Skip articles without body text
    if not text_body or text_body.strip() == "":
        return None

    # Remove the picture caption block, if any

    # Cut from "Bildtext:" to "©" or the end
    text_body_no_caption = re.sub(
        r"(?is)\bBildtext:.*?(?:©|$)",  # (?i) = case-insensitive, (?s) = dot matches newlines
        "",
        text_body
    ).strip()

    # Skip if nothing is left after removing the caption
    if not text_body_no_caption:
        return None

    text_body = text_body_no_caption

    # Skip very short texts
    if len(text_body.split()) < 30:
         return None

    return {
        "id": stable_id(title, source, pub_date),
        "pub_date": pub_date,
        "title": title,
        "text": text_body
    }


# Collect parsed and skipped articles
rows = []
skipped = []

for txt_path in txt_files:
    raw = txt_path.read_text(encoding="utf-8")

    # Drop the export header (everything up to the last "Nyheter:")
    parts = raw.split("Nyheter:")
    text = parts[-1] if len(parts) > 1 else raw

    # Articles are separated by a line of "=" characters
    articles = re.split(r"^=+$", text, flags=re.M)
    articles = [a.strip() for a in articles if a.strip()]

    for a in articles:
        rec = parse_article(a)
        if rec:
            rows.append(rec)
        else:
            skipped.append(a)

df = pd.DataFrame(rows)
print("Parsed articles:", len(df))

# Write to SQLite
db_path = ARGS.db
conn = sqlite3.connect(db_path)
cur = conn.cursor()

# Table for parsed articles
cur.execute(f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
  id TEXT PRIMARY KEY,
  pub_date TEXT,
  title TEXT,
  text TEXT
);
""")

# Table for skipped blocks, useful for debugging
cur.execute(f"""
CREATE TABLE IF NOT EXISTS {SKIPPED} (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  reason TEXT,
  preview TEXT,
  full_text TEXT
);
""")

conn.commit()

# Store skipped blocks
for s in skipped:
    cur.execute(
        f"INSERT INTO {SKIPPED} (reason, preview, full_text) VALUES (?, ?, ?)",
        ("no_text_or_invalid", s[:300], s)
    )
conn.commit()

# Index on publication date
cur.execute(f"""
CREATE INDEX IF NOT EXISTS idx_{TABLE}_date 
ON {TABLE}(pub_date);
""")
conn.commit()

# Insert through a temporary table to ignore duplicates
tmp_table = "_import_tmp"
df[["id", "pub_date", "title", "text"]].to_sql(
    tmp_table, conn, if_exists="replace", index=False
)

cur.execute(f"""
INSERT OR IGNORE INTO {TABLE} (id, pub_date, title, text)
SELECT id, pub_date, title, text FROM {tmp_table};
""")
cur.execute(f"DROP TABLE {tmp_table};")
conn.commit()

# Report row counts
count = cur.execute(f"SELECT COUNT(*) FROM {TABLE};").fetchone()[0]
skipped_count = cur.execute(f"SELECT COUNT(*) FROM {SKIPPED};").fetchone()[0]
conn.close()
print(f"Done. Database: {db_path}. Rows in {TABLE}: {count}")
print(f"Skipped blocks (stored in {SKIPPED}): {skipped_count}")
