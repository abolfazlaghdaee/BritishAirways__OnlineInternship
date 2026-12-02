from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


ROOT = Path(__file__).resolve().parents[1]
REVIEWS_PATH = ROOT / "Task1" / "data" / "BA_reviews.csv"
BOOKINGS_PATH = ROOT / "Task2" / "data" / "customer_booking.csv"
STATIC_PATH = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="British Airways Customer Intelligence",
    description="Review analysis and booking insights from the internship project datasets.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_PATH), name="static")

analyzer = SentimentIntensityAnalyzer()
MODEL_LOCK = Lock()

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


@lru_cache(maxsize=1)
def get_reviews() -> pd.DataFrame:
    if not REVIEWS_PATH.is_file():
        raise RuntimeError(f"Reviews dataset not found: {REVIEWS_PATH}")
    frame = pd.read_csv(REVIEWS_PATH, usecols=["reviews"])
    frame["reviews"] = frame["reviews"].fillna("").astype(str)
    frame["sentiment_score"] = frame["reviews"].map(
        lambda text: analyzer.polarity_scores(text)["compound"]
    )
    frame["sentiment"] = frame["sentiment_score"].map(classify_sentiment)
    return frame


@lru_cache(maxsize=1)
def get_bookings() -> pd.DataFrame:
    if not BOOKINGS_PATH.is_file():
        raise RuntimeError(f"Booking dataset not found: {BOOKINGS_PATH}")
    frame = pd.read_csv(BOOKINGS_PATH, encoding="ISO-8859-1")
    missing = set(FEATURES + ["booking_complete"]) - set(frame.columns)
    if missing:
        raise RuntimeError(f"Booking dataset is missing columns: {', '.join(sorted(missing))}")
    return frame


def classify_sentiment(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def grouped_conversion(frame: pd.DataFrame, column: str, limit: int = 12) -> list[dict]:
    grouped = (
        frame.groupby(column, dropna=False)["booking_complete"]
        .agg(["size", "mean"])
        .sort_values("size", ascending=False)
        .head(limit)
    )
    return [
        {"label": str(label), "count": int(row["size"]), "rate": round(float(row["mean"]) * 100, 1)}
        for label, row in grouped.iterrows()
    ]


@lru_cache(maxsize=1)
def get_booking_model() -> Pipeline:
    with MODEL_LOCK:
        frame = get_bookings()
        transformer = ColumnTransformer(
            transformers=[
                ("categorical", OneHotEncoder(handle_unknown="ignore", min_frequency=2), CATEGORICAL_FEATURES),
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
        return model


class BookingRequest(BaseModel):
    num_passengers: int = Field(ge=1, le=9)
    sales_channel: Literal["Internet", "Mobile"]
    trip_type: Literal["RoundTrip", "OneWay", "CircleTrip"]
    purchase_lead: int = Field(ge=0, le=1000)
    length_of_stay: int = Field(ge=0, le=800)
    flight_hour: int = Field(ge=0, le=23)
    flight_day: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    route: str = Field(min_length=2, max_length=12)
    booking_origin: str = Field(min_length=2, max_length=80)
    wants_extra_baggage: int = Field(ge=0, le=1)
    wants_preferred_seat: int = Field(ge=0, le=1)
    wants_in_flight_meals: int = Field(ge=0, le=1)
    flight_duration: float = Field(ge=0, le=24)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_PATH / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/overview")
def overview() -> dict:
    reviews = get_reviews()
    bookings = get_bookings()
    sentiments = reviews["sentiment"].value_counts()
    sentiment_counts = {
        label: int(sentiments.get(label, 0)) for label in ("Positive", "Neutral", "Negative")
    }
    total_reviews = len(reviews)
    overall_rate = float(bookings["booking_complete"].mean()) * 100
    return {
        "reviews": {
            "total": total_reviews,
            "sentiment": sentiment_counts,
            "sentiment_percent": {
                key: round(value / total_reviews * 100, 1) if total_reviews else 0
                for key, value in sentiment_counts.items()
            },
            "featured": reviews.nlargest(3, "sentiment_score")["reviews"].tolist(),
            "critical": reviews.nsmallest(3, "sentiment_score")["reviews"].tolist(),
        },
        "bookings": {
            "total": len(bookings),
            "completed": int(bookings["booking_complete"].sum()),
            "conversion_rate": round(overall_rate, 1),
            "non_conversion_rate": round(100 - overall_rate, 1),
            "channel": grouped_conversion(bookings, "sales_channel", 5),
            "flight_day": grouped_conversion(bookings, "flight_day", 7),
            "origin": grouped_conversion(bookings, "booking_origin", 8),
            "feature_rates": {
                feature: [
                    {"label": "Yes" if int(value) else "No", "rate": round(float(group["booking_complete"].mean()) * 100, 1)}
                    for value, group in bookings.groupby(feature)
                ]
                for feature in (
                    "wants_extra_baggage",
                    "wants_preferred_seat",
                    "wants_in_flight_meals",
                )
            },
        },
        "options": {
            "routes": bookings["route"].value_counts().head(30).index.tolist(),
            "origins": sorted(bookings["booking_origin"].dropna().unique().tolist()),
            "flight_days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            "flight_duration": round(float(bookings["flight_duration"].median()), 1),
        },
    }


@app.get("/api/reviews")
def reviews(
    search: str = Query(default="", max_length=200),
    sentiment: Literal["All", "Positive", "Neutral", "Negative"] = "All",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=8, ge=1, le=24),
) -> dict:
    frame = get_reviews()
    if sentiment != "All":
        frame = frame[frame["sentiment"] == sentiment]
    if search.strip():
        frame = frame[frame["reviews"].str.contains(search.strip(), case=False, regex=False)]
    total = len(frame)
    start = (page - 1) * page_size
    records = frame.iloc[start : start + page_size]
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [
            {
                "text": row["reviews"],
                "sentiment": row["sentiment"],
                "score": round(float(row["sentiment_score"]), 3),
            }
            for _, row in records.iterrows()
        ],
    }


@app.post("/api/predict")
def predict_booking(request: BookingRequest) -> dict:
    booking = pd.DataFrame([request.model_dump()], columns=FEATURES)
    try:
        probability = float(get_booking_model().predict_proba(booking)[0][1])
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=f"Could not generate booking estimate: {error}") from error
    return {
        "probability": round(probability * 100, 1),
        "model": "Random Forest",
        "training_rows": len(get_bookings()),
        "interpretation": (
            "Higher likelihood in this sample"
            if probability >= 0.5
            else "Lower likelihood in this sample"
        ),
    }
