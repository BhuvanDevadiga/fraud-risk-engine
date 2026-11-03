

from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models.predict import FraudPredictor
from src.services.online_prediction import OnlineFraudService
from uuid import UUID

from fastapi import Depends
from sqlalchemy.orm import Session

from src.db.database import get_db

@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = FraudPredictor()
    app.state.predictor = predictor
    app.state.online_fraud_service = OnlineFraudService(predictor)

    yield


app = FastAPI(
    title="Fraud Risk Engine",
    description="Initial API for transaction fraud-risk scoring.",
    version="0.1.0",
    lifespan=lifespan,
)


class TransactionFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    TX_AMOUNT: float = Field(gt=0, allow_inf_nan=False)
    TX_HOUR: int = Field(ge=0, le=23)
    TX_DAY_OF_WEEK: int = Field(ge=0, le=6)
    TX_IS_WEEKEND: int = Field(ge=0, le=1)

    CUSTOMER_PREV_TX_COUNT: int = Field(ge=0)
    CUSTOMER_PREV_AMOUNT_MEAN: float = Field(ge=0, allow_inf_nan=False)
    CUSTOMER_SECONDS_SINCE_PREV_TX: float = Field(
        allow_inf_nan=False
    )

    TERMINAL_PREV_TX_COUNT: int = Field(ge=0)
    TERMINAL_PREV_AMOUNT_MEAN: float = Field(ge=0, allow_inf_nan=False)
    TERMINAL_SECONDS_SINCE_PREV_TX: float = Field(
        allow_inf_nan=False
    )

class RawTransaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    TRANSACTION_ID: UUID
    CUSTOMER_ID: int
    TERMINAL_ID: int
    TX_AMOUNT: float = Field(gt=0, allow_inf_nan=False)
    TX_DATETIME: datetime

    @field_validator("TX_DATETIME")
    @classmethod
    def validate_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("TX_DATETIME must include a timezone.")
        return value


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: TransactionFeatures):
    predictor = getattr(app.state, "predictor", None)

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded.",
        )

    try:
        return predictor.predict_one(features.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/predict-online")
def predict_online(
    transaction: RawTransaction,
    db: Session = Depends(get_db),
):
    service = getattr(app.state, "online_fraud_service", None)

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Online prediction service is not initialized.",
        )

    try:
        return service.predict(transaction.model_dump(), db)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
