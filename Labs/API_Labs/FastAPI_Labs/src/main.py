import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from data import SPECIES
from predict import load_model, predict_proba
from train import METRICS_PATH

# Upper bound for any measurement. Real iris parts are under 8 cm, so anything
# past this is almost surely a unit mistake (mm instead of cm) or bad input.
MAX_CM = 50
MAX_BATCH = 100


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model at startup so a missing model fails fast, not on first request.
    load_model()
    yield


app = FastAPI(title="Iris classifier", lifespan=lifespan)


class IrisData(BaseModel):
    """
    Pydantic BaseModel representing iris flower measurements, in centimeters.
    Every value must be positive and below MAX_CM, or FastAPI returns 422.
    """
    sepal_length: float = Field(gt=0, lt=MAX_CM)
    sepal_width: float = Field(gt=0, lt=MAX_CM)
    petal_length: float = Field(gt=0, lt=MAX_CM)
    petal_width: float = Field(gt=0, lt=MAX_CM)

    def as_row(self):
        # Column order must match the training data from load_iris().
        return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]


class IrisResponse(BaseModel):
    response: int  # class index, kept from the original lab
    species: str
    confidence: float


class IrisBatch(BaseModel):
    flowers: list[IrisData] = Field(min_length=1, max_length=MAX_BATCH)


class IrisBatchResponse(BaseModel):
    predictions: list[IrisResponse]


def _predict(rows):
    try:
        probs = predict_proba(rows)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return [
        IrisResponse(
            response=int(p.argmax()),
            species=SPECIES[int(p.argmax())],
            confidence=round(float(p.max()), 4),
        )
        for p in probs
    ]


@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    """Health check."""
    return {"status": "healthy"}


@app.get("/model/info")
async def model_info():
    """Return the metrics saved by train.py (test accuracy, per-class scores)."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="No metrics found. Run `python train.py`.")
    return json.loads(METRICS_PATH.read_text())


@app.post("/predict", response_model=IrisResponse)
async def predict_iris(iris_features: IrisData):
    """
    Predict the iris species for one flower.
    Example:
        POST /predict
        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
        Response:
        {"response": 0, "species": "setosa", "confidence": 1.0}
    """
    return _predict([iris_features.as_row()])[0]


@app.post("/predict/batch", response_model=IrisBatchResponse)
async def predict_iris_batch(batch: IrisBatch):
    """Predict the species for up to MAX_BATCH flowers in one request."""
    return IrisBatchResponse(predictions=_predict([f.as_row() for f in batch.flowers]))
