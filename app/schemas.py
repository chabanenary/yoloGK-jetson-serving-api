"""Pydantic models for API request/response validation."""

from pydantic import BaseModel


class Detection(BaseModel):
    bbox: list[float]
    confidence: float
    class_id: int


class ClassificationResponse(BaseModel):
    filename: str
    classification: str
    confidence: float
    detections: list[Detection]


class BatchSummary(BaseModel):
    total: int
    safe: int
    sensitive: int


class BatchResponse(BaseModel):
    results: list[dict]
    summary: BatchSummary
