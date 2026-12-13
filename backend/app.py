import os
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool
from transformers import pipeline

load_dotenv()

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
)
MAX_TEXT_LENGTH = 5_000
classifier = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global classifier

    if not os.getenv("API_KEY"):
        raise RuntimeError("API_KEY ortam değişkeni tanımlanmalıdır.")

    classifier = pipeline(
        "text-classification",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        top_k=None,
        truncation=True,
        max_length=512,
    )
    yield
    classifier = None


app = FastAPI(
    title="Müşteri Yorum Analiz API",
    description="DistilBERT ile müşteri yorumlarının duygu analizini yapar.",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


class AnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Yorum boş olamaz.")
        return value


class AnalysisResponse(BaseModel):
    sentiment: str
    confidence: float
    scores: dict[str, float]


async def require_api_key(
    supplied_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    expected_key = os.getenv("API_KEY")
    if (
        not expected_key
        or not supplied_key
        or not secrets.compare_digest(supplied_key, expected_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Geçersiz veya eksik API anahtarı.",
        )


@app.get("/health")
async def health() -> dict[str, bool]:
    return {"ok": classifier is not None}


@app.post(
    "/analyze",
    response_model=AnalysisResponse,
    dependencies=[Depends(require_api_key)],
)
async def analyze(request: AnalysisRequest) -> AnalysisResponse:
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model henüz hazır değil.",
        )

    predictions = await run_in_threadpool(classifier, request.text)
    score_rows = predictions[0]
    scores = {
        row["label"].lower(): float(row["score"])
        for row in score_rows
    }
    sentiment = max(scores, key=scores.get)

    return AnalysisResponse(
        sentiment=sentiment,
        confidence=scores[sentiment],
        scores=scores,
    )
