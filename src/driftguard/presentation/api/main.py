"""DriftGuard inference API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from driftguard.application.prediction_service import PredictionService
from driftguard.infrastructure.model_registry import ModelRegistry

app = FastAPI(
    title="DriftGuard API",
    version="0.2.0",
    description="Inference and model metadata for DriftGuard",
)


class PredictRequest(BaseModel):
    dataset: str = Field(..., examples=["student_score"])
    task_type: Optional[str] = Field(
        default=None, examples=["regression", "classification"]
    )
    instances: List[Dict[str, Any]] = Field(
        ...,
        examples=[
            [
                {
                    "study_hours": 4,
                    "attendance": 80,
                    "sleep_hours": 7,
                    "practice_tests": 3,
                    "previous_score": 70,
                }
            ]
        ],
    )


class PredictResponse(BaseModel):
    dataset: str
    task_type: str
    model_version: Optional[str] = None
    n_predictions: int
    predictions: List[Any]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> Dict[str, Any]:
    """Ready if process is up; optionally note registry availability."""
    try:
        ModelRegistry()
        return {"status": "ready"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"not ready: {exc}") from exc


@app.get("/models/current")
def current_model(
    dataset: str = Query(..., description="Dataset name, e.g. iris or student_score"),
) -> Dict[str, Any]:
    reg = ModelRegistry()
    current = reg.get_current(dataset=dataset)
    if not current:
        raise HTTPException(
            status_code=404,
            detail=f"No current model for dataset '{dataset}'",
        )
    # Avoid returning huge blobs
    safe = {
        k: v
        for k, v in current.items()
        if k not in {"model", "artifact_bytes"}
    }
    return safe


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    try:
        result = PredictionService().predict(
            dataset=body.dataset,
            instances=body.instances,
            task_type=body.task_type,
        )
        return PredictResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc