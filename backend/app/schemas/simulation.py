"""Pydantic schemas for simulation metadata responses."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class FactorWeightsResponse(BaseModel):
    """Variance weights allocated across market, sector, and company factors."""

    model_config = ConfigDict(extra="ignore")

    market: float
    sector: float
    company: float


class CompanySnapshotResponse(BaseModel):
    """Compact snapshot of a company profile used during a simulation run."""

    model_config = ConfigDict(extra="ignore")

    ticker: str
    sector: str
    base_price: float
    volatility: float


class SimulationResponse(BaseModel):
    """Metadata response schema for a single synthetic market simulation run."""

    model_config = ConfigDict(extra="ignore")

    simulation_id: str
    random_seed: int
    trading_days: int
    company_count: int
    companies: Optional[List[CompanySnapshotResponse]] = None
    annual_log_drift: float
    factor_weights: FactorWeightsResponse
    phi_market: float
    phi_sector: float
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    price_document_count: Optional[int] = None
    error_message: Optional[str] = None
    cleanup_error: Optional[str] = None


class SimulationListResponse(BaseModel):
    """Response schema for listing multiple simulation metadata records."""

    model_config = ConfigDict(extra="ignore")

    count: int
    simulations: List[SimulationResponse]

