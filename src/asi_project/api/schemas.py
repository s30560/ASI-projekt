from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Input features matching the online_shoppers data contract."""

    model_config = ConfigDict(extra="forbid")

    Administrative: int = Field(..., ge=0)
    Administrative_Duration: float = Field(..., ge=0.0)
    Informational: int = Field(..., ge=0)
    Informational_Duration: float = Field(..., ge=0.0)
    ProductRelated: int = Field(..., ge=0)
    ProductRelated_Duration: float = Field(..., ge=0.0)
    BounceRates: float = Field(..., ge=0.0, le=1.0)
    ExitRates: float = Field(..., ge=0.0, le=1.0)
    SpecialDay: float = Field(..., ge=0.0, le=1.0)
    Month: str = Field(..., min_length=1)
    OperatingSystems: int
    Browser: int
    Region: int
    TrafficType: int
    VisitorType: str = Field(..., min_length=1)
    Weekend: bool


class PredictResponse(BaseModel):
    """Prediction response returned by POST /predict."""

    prediction: int
    probability: float
    model_version: str


class HealthResponse(BaseModel):
    """Service health and active configuration status."""

    status: str
    model_version: str
    persistence: str
