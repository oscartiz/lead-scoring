"""
Minimal lead-scoring API (Milestone 7).
=======================================

Exposes the trained model over HTTP so other systems (a CRM, a marketing tool) can
request a score. Run locally with:

    uvicorn src.api:app --reload

then POST a lead to http://127.0.0.1:8000/score (interactive docs at /docs).
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from score import LeadScorer

app = FastAPI(title="Lead Scoring API", version="1.0")
scorer = LeadScorer()  # loads the model once at startup


class Lead(BaseModel):
    """Schema for an incoming lead (matches the training feature set)."""
    traffic_source: str = Field(examples=["paid_search"])
    device: str = Field(examples=["desktop"])
    region: str = Field(examples=["West"])
    practice_specialty: str = Field(examples=["dental"])
    submit_day: str = Field(examples=["Tue"])
    submit_hour: int = Field(examples=[14])
    time_on_site_sec: int = Field(examples=[420])
    pages_viewed: int = Field(examples=[7])
    form_fields_completed: int = Field(examples=[8])
    campaign_id: int = Field(examples=[1042])
    requested_callback: bool = Field(examples=[True])
    returning_visitor: bool = Field(examples=[True])
    browser: str = Field(examples=["chrome"])
    screen_resolution: str = Field(examples=["1920x1080"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/score")
def score_lead(lead: Lead) -> dict:
    """Return a 0-100 score, tier, and the top reasons for one lead."""
    return scorer.score(lead.model_dump())
