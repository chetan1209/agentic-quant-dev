import os
import hashlib
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timezone
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from .research_spec_models import SentimentAnalysisModel


'''
PENDING:
- FinBERT-based sentiment scoring (V1.1)
- Reddit and X connectors (post V1)
- Event classification (earnings/guidance/litigation/macro) (V1.1)
- Surprise sentiment relative to rolling baseline (V1.1)
- Better publisher trust scoring using a larger curated dictionary (V1.1)

self.raw_articles - raw list of article dicts returned directly by the news API
self.normalized_articles - list of article dicts in the internal normalized schema,
enriched in-place with relevance_score, sentiment_score, sentiment_label,
sentiment_confidence, and event_weight through the pipeline

self.bucket_data - dict keyed by bucket timestamp string, each value is a dict
containing aggregated sentiment signals for that time window

self.summary_metrics - compact dict with coverage stats, source breakdown,
and aggregate sentiment figures for downstream LLM interpretation
'''


# Fixed source trust weights - higher = more signal weight
SOURCE_WEIGHTS = {
    "reuters": 1.0,
    "bloomberg": 1.0,
    "wsj": 1.0,
    "financial times": 0.9,
    "ft": 0.9,
    "cnbc": 0.8,
    "marketwatch": 0.75,
    "seekingalpha": 0.6,
    "benzinga": 0.6,
    "yahoo finance": 0.55,
    "motley fool": 0.5,
}
DEFAULT_SOURCE_WEIGHT = 0.5  # applied when publisher is not in the above list


class SentimentAnalysis:

    def __init__(
        self,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        bucket_freq: str = "5min",
        df: pd.DataFrame = None,  # optional - market dataframe for timeline alignment
        api_key: str = None,
        aliases: list = None,
        freshness_decay_k: float = 0.05,  # exponential decay rate per minute
    ):
        self.symbol = symbol.upper()
        self.start_time = start_time.replace(tzinfo=timezone.utc) if start_time.tzinfo is None else start_time.astimezone(timezone.utc)
        self.end_time = end_time.replace(tzinfo=timezone.utc) if end_time.tzinfo is None else end_time.astimezone(timezone.utc)
        self.bucket_freq = bucket_freq
        self.market_df = df.copy() if df is not None else None
        self.api_key = api_key or os.getenv("FINNHUB_API_KEY")
        self.aliases = [a.lower() for a in aliases] if aliases else []
        self.freshness_decay_k = freshness_decay_k

        self._vader = SentimentIntensityAnalyzer()

        self.raw_articles = []
        self.normalized_articles = []
        self.bucket_data = {}
        self.summary_metrics = {}

    def _fetch_news(self):
        if not self.api_key:
            raise ValueError("No API key provided. Set FINNHUB_API_KEY in your .env or pass api_key to the constructor.")

        # Finnhub company news endpoint - free tier supports this for US equities
        start_str = self.start_time.strftime("%Y-%m-%d")
        end_str = self.end_time.strftime("%Y-%m-%d")
        url = (
            f"https://finnhub.io/api/v1/company-news"
            f"?symbol={self.symbol}&from={start_str}&to={end_str}&token={self.api_key}"
        )
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        self.raw_articles = response.json()

    def _normalize_records(self):
        # Finnhub fields: id, category, datetime (unix ts), headline, image, related, source, summary, url
        normalized = []
        for raw in self.raw_articles:
            ts = raw.get("datetime")
            published_at = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else None

            normalized.append({
                "source": "finnhub",
                "source_id": str(raw.get("id", "")),
                "publisher": raw.get("source", ""),
                "symbol": self.symbol,
                "headline": raw.get("headline", ""),
                "summary": raw.get("summary", ""),
                "body": None,  # not available on Finnhub free tier
                "url": raw.get("url", ""),
                "published_at": published_at,
                "author": None,
                "metadata": {
                    "category": raw.get("category", ""),
                    "related": raw.get("related", ""),
                },
            })
        self.normalized_articles = normalized

    def _clean_and_filter(self):
        seen_urls = set()
        seen_ids = set()
        seen_headline_hashes = set()
        cleaned = []

        for article in self.normalized_articles:
            # drop missing or out-of-range timestamps
            if article["published_at"] is None:
                continue
            if article["published_at"] < self.start_time or article["published_at"] > self.end_time:
                continue

            # drop articles with very short or empty text
            text = (article["headline"] or "") + " " + (article["summary"] or "")
            if len(text.strip()) < 20:
                continue

            # deduplicate by URL
            if article["url"]:
                if article["url"] in seen_urls:
                    continue
                seen_urls.add(article["url"])

            # deduplicate by source_id
            if article["source_id"]:
                if article["source_id"] in seen_ids:
                    continue
                seen_ids.add(article["source_id"])

            # deduplicate by normalized headline hash
            headline_hash = hashlib.md5(article["headline"].strip().lower().encode()).hexdigest()
            if headline_hash in seen_headline_hashes:
                continue
            seen_headline_hashes.add(headline_hash)

            cleaned.append(article)

        self.normalized_articles = cleaned

    def _score_relevance(self):
        symbol_lower = self.symbol.lower()

        for article in self.normalized_articles:
            headline = (article["headline"] or "").lower()
            summary = (article["summary"] or "").lower()
            related = (article["metadata"].get("related") or "").lower()

            score = 0.0

            # exact ticker in headline is the strongest signal
            if symbol_lower in headline:
                score += 0.5

            # company name/alias in headline
            if any(alias in headline for alias in self.aliases):
                score += 0.3

            # ticker appears in summary
            if symbol_lower in summary:
                score += 0.1

            # alias appears in summary
            if any(alias in summary for alias in self.aliases):
                score += 0.1

            # article explicitly tagged for this security in the related field
            if symbol_lower in related:
                score += 0.1

            article["relevance_score"] = min(score, 1.0)

    def _score_sentiment(self):
        # VADER compound score: -1 (most negative) to +1 (most positive)
        # threshold: >=0.05 = bullish, <=-0.05 = bearish, else neutral
        for article in self.normalized_articles:
            text = ((article["headline"] or "") + ". " + (article["summary"] or "")).strip()
            scores = self._vader.polarity_scores(text)
            compound = scores["compound"]

            if compound >= 0.05:
                label = "bullish"
            elif compound <= -0.05:
                label = "bearish"
            else:
                label = "neutral"

            article["sentiment_score"] = compound
            article["sentiment_label"] = label
            article["sentiment_confidence"] = max(scores["pos"], scores["neg"])

    def _assign_event_weights(self):
        # weight_i = source_weight * relevance_score * freshness_weight
        for article in self.normalized_articles:
            publisher_lower = (article["publisher"] or "").lower()
            source_weight = SOURCE_WEIGHTS.get(publisher_lower, DEFAULT_SOURCE_WEIGHT)

            relevance_weight = article.get("relevance_score", 0.0)

            age_minutes = (self.end_time - article["published_at"]).total_seconds() / 60.0
            freshness_weight = np.exp(-self.freshness_decay_k * age_minutes)

            article["event_weight"] = source_weight * relevance_weight * freshness_weight

    def _aggregate_by_time_bucket(self):
        bucket_index = pd.date_range(start=self.start_time, end=self.end_time, freq=self.bucket_freq)

        if not self.normalized_articles:
            self.bucket_data = {
                str(ts): {
                    "bucket_timestamp": str(ts),
                    "article_count": 0,
                    "bullish_count": 0,
                    "bearish_count": 0,
                    "neutral_count": 0,
                    "mean_sentiment": 0.0,
                    "weighted_sentiment": 0.0,
                    "sentiment_momentum": None,
                    "mean_relevance": 0.0,
                    "mean_confidence": 0.0,
                }
                for ts in bucket_index
            }
            return

        rows = []
        for article in self.normalized_articles:
            rows.append({
                "published_at": article["published_at"],
                "sentiment_score": article.get("sentiment_score", 0.0),
                "sentiment_label": article.get("sentiment_label", "neutral"),
                "relevance_score": article.get("relevance_score", 0.0),
                "sentiment_confidence": article.get("sentiment_confidence", 0.0),
                "event_weight": article.get("event_weight", 0.0),
            })
        events_df = pd.DataFrame(rows)
        events_df["bucket"] = events_df["published_at"].dt.floor(self.bucket_freq)

        result = {}
        for bucket_ts in bucket_index:
            bucket_events = events_df[events_df["bucket"] == bucket_ts]

            if len(bucket_events) == 0:
                result[str(bucket_ts)] = {
                    "bucket_timestamp": str(bucket_ts),
                    "article_count": 0,
                    "bullish_count": 0,
                    "bearish_count": 0,
                    "neutral_count": 0,
                    "mean_sentiment": 0.0,
                    "weighted_sentiment": 0.0,
                    "sentiment_momentum": None,
                    "mean_relevance": 0.0,
                    "mean_confidence": 0.0,
                }
            else:
                total_weight = bucket_events["event_weight"].sum()
                weighted_sentiment = (
                    (bucket_events["sentiment_score"] * bucket_events["event_weight"]).sum() / total_weight
                    if total_weight > 0 else 0.0
                )
                result[str(bucket_ts)] = {
                    "bucket_timestamp": str(bucket_ts),
                    "article_count": len(bucket_events),
                    "bullish_count": int((bucket_events["sentiment_label"] == "bullish").sum()),
                    "bearish_count": int((bucket_events["sentiment_label"] == "bearish").sum()),
                    "neutral_count": int((bucket_events["sentiment_label"] == "neutral").sum()),
                    "mean_sentiment": bucket_events["sentiment_score"].mean(),
                    "weighted_sentiment": weighted_sentiment,
                    "sentiment_momentum": None,  # filled in the next pass below
                    "mean_relevance": bucket_events["relevance_score"].mean(),
                    "mean_confidence": bucket_events["sentiment_confidence"].mean(),
                }

        # sentiment_momentum = first-order diff of weighted_sentiment across buckets
        bucket_keys = [str(ts) for ts in bucket_index]
        for i in range(1, len(bucket_keys)):
            prev_ws = result[bucket_keys[i - 1]]["weighted_sentiment"]
            curr_ws = result[bucket_keys[i]]["weighted_sentiment"]
            result[bucket_keys[i]]["sentiment_momentum"] = curr_ws - prev_ws

        self.bucket_data = result

    def _align_to_market_timeline(self):
        # restrict bucket_data to timestamps that appear in the market dataframe
        if self.market_df is None or not self.bucket_data:
            return

        market_timestamps = set(
            pd.to_datetime(self.market_df["timestamp"]).dt.floor(self.bucket_freq).astype(str).tolist()
        )
        self.bucket_data = {k: v for k, v in self.bucket_data.items() if k in market_timestamps}

    def _build_summary_metrics(self):
        total_fetched = len(self.raw_articles)
        total_filtered = len(self.normalized_articles)
        buckets_with_news = sum(1 for b in self.bucket_data.values() if b["article_count"] > 0)

        sentiments = [a.get("sentiment_score", 0.0) for a in self.normalized_articles]
        weighted_sentiments = [
            b["weighted_sentiment"] for b in self.bucket_data.values() if b["article_count"] > 0
        ]
        articles_per_bucket = [b["article_count"] for b in self.bucket_data.values() if b["article_count"] > 0]

        publisher_counts = {}
        for article in self.normalized_articles:
            pub = article.get("publisher") or "unknown"
            publisher_counts[pub] = publisher_counts.get(pub, 0) + 1

        self.summary_metrics = {
            "total_articles_fetched": total_fetched,
            "total_articles_after_filtering": total_filtered,
            "number_of_buckets_with_news": buckets_with_news,
            "average_sentiment": float(np.mean(sentiments)) if sentiments else 0.0,
            "average_weighted_sentiment": float(np.mean(weighted_sentiments)) if weighted_sentiments else 0.0,
            "average_articles_per_bucket": float(np.mean(articles_per_bucket)) if articles_per_bucket else 0.0,
            "most_active_publishers": sorted(publisher_counts, key=publisher_counts.get, reverse=True)[:5],
            "article_count_by_publisher": publisher_counts,
        }

    def _build_article_level_output(self):
        output = []
        for article in self.normalized_articles:
            output.append({
                "source": article["source"],
                "publisher": article["publisher"],
                "symbol": article["symbol"],
                "published_at": str(article["published_at"]),
                "headline": article["headline"],
                "summary": article["summary"],
                "url": article["url"],
                "relevance_score": article.get("relevance_score"),
                "sentiment_score": article.get("sentiment_score"),
                "sentiment_label": article.get("sentiment_label"),
                "event_weight": article.get("event_weight"),
            })
        return output

    def run(self) -> SentimentAnalysisModel:
        self._fetch_news()
        self._normalize_records()
        self._clean_and_filter()
        self._score_relevance()
        self._score_sentiment()
        self._assign_event_weights()
        self._aggregate_by_time_bucket()
        self._align_to_market_timeline()
        self._build_summary_metrics()

        return SentimentAnalysisModel(
            article_level_sentiment=self._build_article_level_output(),
            time_bucket_sentiment=self.bucket_data,
            summary_metrics=self.summary_metrics,
        )
