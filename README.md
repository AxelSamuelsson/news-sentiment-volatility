# Volatility forecasting using news sentiment

Text processing code from my bachelor's thesis in statistics at Lund University (2026).

The full thesis is available in [`thesis.pdf`](thesis.pdf).

## Research question
Does sentiment from Swedish business news improve out-of-sample volatility forecasts for the OMXS30 index in a GARCH-MIDAS model, compared with a model that uses realised volatility?

## Method
About 450,000 articles from Dagens Industri (1995-2024) were cleaned, lemmatised and modelled with Latent Dirichlet Allocation. Topic-level sentiment was scored with the SenSALDO lexicon, reduced with principal component analysis and used in a GARCH-MIDAS model.

## Result
The specification with three principal components gave the lowest forecast error, but no improvement over the benchmark was statistically significant.

## What is in this repository

| Script | Step |
|---|---|
| `01_import_articles.py` | Parse news exports into SQLite |
| `02_clean_text.py` | Remove links, digits and special characters |
| `03_lemmatize.py` | Lemmatise with UDPipe, remove proper nouns and stop words |
| `04_filter_vocabulary.py` | Remove surnames and extra stop words, then keep the top 25% of words by TF-IDF |
| `05_train_topics.py` | Train the LDA model with MALLET |
| `06_infer_topics.py` | Infer topics for new articles and pick the most representative article per topic and day |
| `07_score_sentiment.py` | Score those articles with the SenSALDO lexicon |
| `08_monthly_series.py` | Weight daily topic frequencies by sentiment and average per month |

The computation of daily topic frequencies (the `topic_daily_weights` table used in step 8) and the principal component analysis are not included.

The GARCH-MIDAS estimation in MATLAB is not included, as it builds on a code skeleton from my supervisor. I am happy to describe the implementation.

## Data
The news articles and market data are licensed (Retriever, Bloomberg) and are not included. Step 4 also needs a list of surnames from Statistics Sweden (SCB), one per line, as `data/namnscb.txt`. The SenSALDO lexicon can be downloaded from [Språkbanken Text](https://spraakbanken.gu.se/en/resources/sensaldo).

## Input format
Step 1 reads plain-text news exports, with articles separated by a line of `=` characters. `sample_export.txt` shows the structure with two made-up articles. The real exports are in Swedish, so the markers the parser looks for (`Nyheter:`, `Sida`, `Publicerat i print.`) are kept in Swedish:

```bash
python 01_import_articles.py sample_export.txt --db data/sample.db
```

## How to run
Requires Python 3.10+ and [MALLET](https://mimno.github.io/Mallet/).

```bash
pip install -r requirements.txt
python -c "import spacy_udpipe; spacy_udpipe.download('sv')"

# Topic modelling sample
python 01_import_articles.py data/train.txt
python 02_clean_text.py
python 03_lemmatize.py
python 04_filter_vocabulary.py
python 05_train_topics.py  # 60 topics, 1000 iterations

# Forecasting sample
python 01_import_articles.py data/forecast.txt --table pred_articles
python 02_clean_text.py --table pred_articles
python 03_lemmatize.py --table pred_articles
python 04_filter_vocabulary.py --table pred_articles
python 06_infer_topics.py
python 07_score_sentiment.py
python 08_monthly_series.py  # needs the topic_daily_weights table
```
