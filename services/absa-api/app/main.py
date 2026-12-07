"""
FastAPI ABSA — API d'analyse de sentiment par aspect.
Expose /analyze pour le consumer Java et /metrics pour Prometheus.
"""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator
from app.absa_service import load_models, analyze_review

logging.basicConfig(level=logging.INFO, format="%(asctime)s [FASTAPI] %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield


app = FastAPI(
    title="OmniSentiment ABSA API",
    description="Aspect-Based Sentiment Analysis avec DistilBERT",
    version="1.0.0",
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics")


class AnalyzeRequest(BaseModel):
    text: str
    review_id: str | None = None
    product_id: str | None = None
    product_title: str | None = None


class AnalyzeBatchRequest(BaseModel):
    reviews: list[AnalyzeRequest]


@app.get("/health")
def health():
    return {"status": "ok", "model": "absa-distilbert"}


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Le champ 'text' est requis.")
    result = analyze_review(request.text)
    result["review_id"] = request.review_id
    result["product_id"] = request.product_id
    result["product_title"] = request.product_title
    return result


@app.post("/analyze/batch")
def analyze_batch(request: AnalyzeBatchRequest):
    results = []
    for review in request.reviews:
        r = analyze_review(review.text)
        r["review_id"] = review.review_id
        r["product_id"] = review.product_id
        r["product_title"] = review.product_title
        results.append(r)
    return {"results": results}
