from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    step: int = Field(..., ge=1)
    amount: float = Field(..., gt=0)
    oldbalanceOrg: float = Field(..., ge=0)
    newbalanceOrig: float = Field(..., ge=0)
    oldbalanceDest: float = Field(..., ge=0)
    newbalanceDest: float = Field(..., ge=0)
    type_CASH_OUT: int = Field(0, ge=0, le=1)
    type_DEBIT: int = Field(0, ge=0, le=1)
    type_PAYMENT: int = Field(0, ge=0, le=1)
    type_TRANSFER: int = Field(0, ge=0, le=1)


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud_pred: int
    top_factors: list[dict[str, float]]
