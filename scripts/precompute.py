"""Generates the runtime data artifacts the Node dashboard serves.

Run once with the repository's Python environment:

    python3 scripts/precompute.py

It writes, next to the app's own data files:

- server/data/reviews-scored.csv      the reviews dataset with the VADER
  compound score and sentiment label the Python app computes at startup
- server/data/booking-model.json      the fitted booking pipeline: the
  OneHotEncoder categories and every Random Forest tree, stored so the
  Node app can score bookings without scikit-learn
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "server" / "data"

CATEGORICAL_FEATURES = [
    "sales_channel",
    "trip_type",
    "flight_day",
    "route",
    "booking_origin",
]
NUMERIC_FEATURES = [
    "num_passengers",
    "purchase_lead",
    "length_of_stay",
    "flight_hour",
    "wants_extra_baggage",
    "wants_preferred_seat",
    "wants_in_flight_meals",
    "flight_duration",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def classify_sentiment(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def build_reviews() -> None:
    reviews_path = ROOT / "Task1" / "data" / "BA_reviews.csv"
    frame = pd.read_csv(reviews_path, usecols=["reviews"])
    frame["reviews"] = frame["reviews"].fillna("").astype(str)
    analyzer = SentimentIntensityAnalyzer()
    frame["sentiment_score"] = frame["reviews"].map(
        lambda text: analyzer.polarity_scores(text)["compound"]
    )
    frame["sentiment"] = frame["sentiment_score"].map(classify_sentiment)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        OUT / "reviews-scored.csv",
        columns=["reviews", "sentiment_score", "sentiment"],
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )
    print(f"reviews-scored.csv: {len(frame)} rows")


def build_model() -> None:
    bookings_path = ROOT / "Task2" / "data" / "customer_booking.csv"
    frame = pd.read_csv(bookings_path, encoding="ISO-8859-1")
    transformer = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", min_frequency=2),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = Pipeline(
        [
            ("features", transformer),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=16,
                    min_samples_leaf=8,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(frame[FEATURES], frame["booking_complete"])

    encoder = model.named_steps["features"].named_transformers_["categorical"]
    forest = model.named_steps["classifier"]

    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        value = tree.value  # shape (n_nodes, 1, n_classes), class-weighted counts
        total = value[:, 0, :].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            positive = np.where(total > 0, value[:, 0, 1] / total, 0.0)
        trees.append(
            {
                "feature": tree.feature.tolist(),
                "threshold": tree.threshold.tolist(),
                "left": tree.children_left.tolist(),
                "right": tree.children_right.tolist(),
                "positive": [round(float(p), 10) for p in positive],
            }
        )

    payload = {
        "categories": [list(c) for c in encoder.categories_],
        "trees": trees,
    }
    target = OUT / "booking-model.json"
    target.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"booking-model.json: {len(trees)} trees, {target.stat().st_size} bytes")

    # Sanity check: score one row end to end through the exported artifacts.
    encoded = encoder.transform(frame[CATEGORICAL_FEATURES].head(1))
    numeric = frame[NUMERIC_FEATURES].head(1).to_numpy(dtype=float)
    vector = np.concatenate([encoded.toarray()[0], numeric[0]])
    votes = []
    for estimator, stored in zip(forest.estimators_, trees):
        node = 0
        lookup = stored
        while lookup["left"][node] != -1:
            feature = int(lookup["feature"][node])
            if vector[feature] <= lookup["threshold"][node]:
                node = lookup["left"][node]
            else:
                node = lookup["right"][node]
        votes.append(lookup["positive"][node])
    reference = float(model.predict_proba(frame[FEATURES].head(1))[0][1])
    print(f"sanity check: exported={np.mean(votes):.10f} sklearn={reference:.10f}")


if __name__ == "__main__":
    build_reviews()
    build_model()
