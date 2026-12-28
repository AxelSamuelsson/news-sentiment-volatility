"""Score the sentiment of the most representative article per topic and day."""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
parser.add_argument("--lexicon", default="data/sensaldo-fullform-v02.txt",
                    help="SenSALDO full-form file from Språkbanken Text")
ARGS = parser.parse_args()

DB_PATH = Path(ARGS.db)
SENSALDO_PATH = Path(ARGS.lexicon)
TABLE_IN = "score_articles"              # date + one "id\ntext" cell per topic
TABLE_OUT = "score_articles_sentiment"


def load_sensaldo_lexicon(path: Path) -> dict:
    """Return {word form: mean polarity over its senses}."""
    lex = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                form, pos, senses = line.split("\t")
            except ValueError:
                continue

            pols = []
            for sense in senses.split("|"):
                try:
                    _, pol = sense.split(":")
                    pols.append(int(pol))
                except ValueError:
                    continue
            if pols:
                lex[form.lower()] = sum(pols) / len(pols)

    print(f"Words in lexicon: {len(lex)}")
    return lex


def article_sentiment(text: str, lex: dict) -> float:
    """Share of positive words minus share of negative words."""
    tokens = text.lower().split()
    if not tokens:
        return 0.0
    positive = sum(1 for token in tokens if lex.get(token, 0) > 0)
    negative = sum(1 for token in tokens if lex.get(token, 0) < 0)
    return positive / len(tokens) - negative / len(tokens)


def split_cell(cell) -> str:
    """Return the article text from an "id\\ntext" cell."""
    if not isinstance(cell, str) or "\n" not in cell.strip():
        return ""
    return cell.strip().split("\n", 1)[1].strip()


def main():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM {TABLE_IN};", conn)
    topic_cols = [c for c in df.columns if c.startswith("topic_")]
    lex = load_sensaldo_lexicon(SENSALDO_PATH)

    result = pd.DataFrame()
    result["date"] = pd.to_datetime(df["date"]).dt.date
    for col in topic_cols:
        result[col] = df[col].apply(lambda cell: article_sentiment(split_cell(cell), lex))

    result.to_sql(TABLE_OUT, conn, if_exists="replace", index=False)
    conn.close()
    print(f"Done. Wrote table {TABLE_OUT}")


if __name__ == "__main__":
    main()
