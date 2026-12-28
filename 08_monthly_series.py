"""Sign-adjust daily topic weights with sentiment and average them per month."""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--db", default="data/artiklar.db")
ARGS = parser.parse_args()

DB_PATH = Path(ARGS.db)
TABLE_X_DAILY = "topic_daily_weights"       # daily topic weights
TABLE_S = "score_articles_sentiment"        # daily topic sentiment
TABLE_SIGNED = "topic_daily_signed"         # sentiment * weight
TABLE_SIGNED_MONTHLY = "topic_monthly_signed"


def load_table(conn, name):
    df = pd.read_sql_query(f"SELECT * FROM {name};", conn)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def build_signed_series(conn):
    weights = load_table(conn, TABLE_X_DAILY)
    sentiment = load_table(conn, TABLE_S)
    merged = weights.merge(sentiment, on="date", suffixes=("_X", "_S"))
    if merged.empty:
        raise SystemExit("No common dates between topic weights and sentiment.")

    def topics(suffix):
        return {int(c.split("_")[1]) for c in merged.columns
                if c.startswith("topic_") and c.endswith(suffix)}

    if topics("_X") != topics("_S"):
        print("Warning: topics differ between the tables, using the intersection.")

    result = pd.DataFrame()
    result["date"] = merged["date"]
    for k in sorted(topics("_X") & topics("_S")):
        result[f"topic_{k}"] = merged[f"topic_{k}_X"] * merged[f"topic_{k}_S"]

    result = result.sort_values("date")
    result.to_sql(TABLE_SIGNED, conn, if_exists="replace", index=False)
    return result


def build_monthly_series(conn, daily):
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    monthly = df.set_index("date").resample("ME").mean().reset_index()
    monthly["year"] = monthly["date"].dt.year
    monthly["month"] = monthly["date"].dt.month
    monthly.to_sql(TABLE_SIGNED_MONTHLY, conn, if_exists="replace", index=False)


def main():
    conn = sqlite3.connect(DB_PATH)
    build_monthly_series(conn, build_signed_series(conn))
    conn.close()
    print(f"Done. Wrote tables {TABLE_SIGNED} and {TABLE_SIGNED_MONTHLY}")


if __name__ == "__main__":
    main()
