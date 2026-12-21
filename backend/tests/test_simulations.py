"""Unit tests for simulation retrieval endpoints and services."""

import sys
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

# Mock app.database before app modules are imported to prevent live Atlas connection in tests
mock_db_module = MagicMock()
mock_default_db = MagicMock()
mock_db_module.database = mock_default_db
if "app.database" not in sys.modules:
    sys.modules["app.database"] = mock_db_module

from fastapi import HTTPException
import pytest
from pymongo.errors import ConnectionFailure, PyMongoError

from app.api.routes.simulations import get_simulation, list_simulations
from app.main import app
from app.schemas.simulation import (
    CompanySnapshotResponse,
    FactorWeightsResponse,
    SimulationListResponse,
    SimulationResponse,
)
from app.services.simulation_service import (
    get_all_simulations,
    get_simulation_by_id,
)


@pytest.fixture
def sample_simulation_doc() -> dict:
    """Fixture providing a mock simulation_runs document matching MongoDB structure."""
    return {
        "simulation_id": "sim_initial_2026_11_01_001",
        "random_seed": 42,
        "trading_days": 252,
        "company_count": 21,
        "companies": [
            {
                "ticker": "TECH01",
                "sector": "Technology",
                "base_price": 100.0,
                "volatility": 0.025,
            },
            {
                "ticker": "HLTH01",
                "sector": "Healthcare",
                "base_price": 50.0,
                "volatility": 0.015,
            },
        ],
        "annual_log_drift": 0.08,
        "factor_weights": {
            "market": 0.35,
            "sector": 0.35,
            "company": 0.30,
        },
        "phi_market": 0.10,
        "phi_sector": 0.08,
        "status": "COMPLETED",
        "created_at": datetime(2026, 11, 1, 10, 0, 0, tzinfo=timezone.utc),
        "completed_at": datetime(2026, 11, 1, 10, 0, 5, tzinfo=timezone.utc),
        "price_document_count": 5313,
    }


@pytest.fixture
def mock_db() -> MagicMock:
    """Fixture providing a mock MongoDB Database."""
    db = MagicMock()
    db.simulation_runs = MagicMock()
    return db


# ---------------------------------------------------------------------------
# 1. Service Layer Tests
# ---------------------------------------------------------------------------


def test_service_get_all_simulations_success(
    mock_db: MagicMock, sample_simulation_doc: dict
) -> None:
    """Service returns list of SimulationResponse with _id excluded from query."""
    mock_db.simulation_runs.find.return_value = [sample_simulation_doc]

    simulations = get_all_simulations(mock_db)

    # Verify query and projection
    mock_db.simulation_runs.find.assert_called_once_with({}, {"_id": 0})
    assert len(simulations) == 1
    sim = simulations[0]
    assert isinstance(sim, SimulationResponse)
    assert sim.simulation_id == "sim_initial_2026_11_01_001"
    assert sim.random_seed == 42
    assert sim.company_count == 21
    assert sim.status == "COMPLETED"
    assert sim.price_document_count == 5313
    assert len(sim.companies) == 2
    assert sim.companies[0].ticker == "TECH01"


def test_service_get_all_simulations_empty(mock_db: MagicMock) -> None:
    """Service returns empty list when collection has no documents."""
    mock_db.simulation_runs.find.return_value = []

    simulations = get_all_simulations(mock_db)

    mock_db.simulation_runs.find.assert_called_once_with({}, {"_id": 0})
    assert simulations == []


def test_service_get_simulation_by_id_found(
    mock_db: MagicMock, sample_simulation_doc: dict
) -> None:
    """Service returns SimulationResponse when matching document is found."""
    mock_db.simulation_runs.find_one.return_value = sample_simulation_doc

    sim = get_simulation_by_id("sim_initial_2026_11_01_001", mock_db)

    mock_db.simulation_runs.find_one.assert_called_once_with(
        {"simulation_id": "sim_initial_2026_11_01_001"},
        {"_id": 0},
    )
    assert sim is not None
    assert sim.simulation_id == "sim_initial_2026_11_01_001"
    assert sim.trading_days == 252
    assert sim.factor_weights.market == 0.35


def test_service_get_simulation_by_id_not_found(mock_db: MagicMock) -> None:
    """Service returns None when document is not found."""
    mock_db.simulation_runs.find_one.return_value = None

    sim = get_simulation_by_id("non_existent_id", mock_db)

    mock_db.simulation_runs.find_one.assert_called_once_with(
        {"simulation_id": "non_existent_id"},
        {"_id": 0},
    )
    assert sim is None


# ---------------------------------------------------------------------------
# 2. Route Layer Tests (HTTP status codes & responses)
# ---------------------------------------------------------------------------


def test_route_list_simulations_success(sample_simulation_doc: dict) -> None:
    """GET /simulations/ returns 200 with total count and records."""
    sample_response = SimulationResponse.model_validate(sample_simulation_doc)

    with patch(
        "app.api.routes.simulations.get_all_simulations",
        return_value=[sample_response],
    ):
        result = list_simulations()

    assert isinstance(result, SimulationListResponse)
    assert result.count == 1
    assert len(result.simulations) == 1
    assert result.simulations[0].simulation_id == "sim_initial_2026_11_01_001"


def test_route_list_simulations_empty() -> None:
    """GET /simulations/ returns 200 with count=0 and empty list when no simulations exist."""
    with patch(
        "app.api.routes.simulations.get_all_simulations",
        return_value=[],
    ):
        result = list_simulations()

    assert isinstance(result, SimulationListResponse)
    assert result.count == 0
    assert result.simulations == []


def test_route_list_simulations_database_error() -> None:
    """GET /simulations/ returns HTTP 500 when database operation fails."""
    with patch(
        "app.api.routes.simulations.get_all_simulations",
        side_effect=ConnectionFailure("MongoDB cluster unavailable"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            list_simulations()

        assert exc_info.value.status_code == 500
        assert "Database error occurred" in exc_info.value.detail
        assert "MongoDB cluster unavailable" in exc_info.value.detail


def test_route_get_simulation_success(sample_simulation_doc: dict) -> None:
    """GET /simulations/{simulation_id} returns HTTP 200 when simulation exists."""
    sample_response = SimulationResponse.model_validate(sample_simulation_doc)

    with patch(
        "app.api.routes.simulations.get_simulation_by_id",
        return_value=sample_response,
    ) as mock_get:
        result = get_simulation("sim_initial_2026_11_01_001")

        mock_get.assert_called_once_with("sim_initial_2026_11_01_001")
        assert isinstance(result, SimulationResponse)
        assert result.simulation_id == "sim_initial_2026_11_01_001"
        assert result.status == "COMPLETED"


def test_route_get_simulation_not_found() -> None:
    """GET /simulations/{simulation_id} returns HTTP 404 when simulation does not exist."""
    with patch(
        "app.api.routes.simulations.get_simulation_by_id",
        return_value=None,
    ) as mock_get:
        with pytest.raises(HTTPException) as exc_info:
            get_simulation("missing_sim_999")

        mock_get.assert_called_once_with("missing_sim_999")
        assert exc_info.value.status_code == 404
        assert "missing_sim_999" in exc_info.value.detail


def test_route_get_simulation_database_error() -> None:
    """GET /simulations/{simulation_id} returns HTTP 500 when database fails."""
    with patch(
        "app.api.routes.simulations.get_simulation_by_id",
        side_effect=PyMongoError("Read timed out"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            get_simulation("sim_initial_2026_11_01_001")

        assert exc_info.value.status_code == 500
        assert "Database error occurred" in exc_info.value.detail
        assert "Read timed out" in exc_info.value.detail


# ---------------------------------------------------------------------------
# 3. Schema & JSON Serialization Tests
# ---------------------------------------------------------------------------


def test_simulation_schema_datetime_json_serialization(
    sample_simulation_doc: dict,
) -> None:
    """Pydantic model correctly serializes datetime fields to ISO 8601 strings and ignores _id."""
    doc_with_id = {**sample_simulation_doc, "_id": "mongo_object_id_12345"}
    sim = SimulationResponse.model_validate(doc_with_id)

    # Convert to JSON-compatible dict (simulating FastAPI response serialization)
    json_data = sim.model_dump(mode="json")

    # Internal _id must not be exposed
    assert "_id" not in json_data

    # Datetimes must be serialized to ISO 8601 strings
    assert isinstance(json_data["created_at"], str)
    assert json_data["created_at"].startswith("2026-11-01T10:00:00")
    assert isinstance(json_data["completed_at"], str)
    assert json_data["completed_at"].startswith("2026-11-01T10:00:05")

    # Values must remain accurate
    assert json_data["simulation_id"] == "sim_initial_2026_11_01_001"
    assert json_data["random_seed"] == 42
    assert json_data["company_count"] == 21
    assert json_data["status"] == "COMPLETED"


def test_simulation_list_schema_json_serialization(
    sample_simulation_doc: dict,
) -> None:
    """SimulationListResponse structures count and simulations correctly in JSON."""
    sim = SimulationResponse.model_validate(sample_simulation_doc)
    list_response = SimulationListResponse(count=1, simulations=[sim])

    json_data = list_response.model_dump(mode="json")

    assert json_data["count"] == 1
    assert isinstance(json_data["simulations"], list)
    assert len(json_data["simulations"]) == 1
    assert json_data["simulations"][0]["simulation_id"] == "sim_initial_2026_11_01_001"


# ---------------------------------------------------------------------------
# 4. Route Registration Tests in FastAPI App
# ---------------------------------------------------------------------------


def test_simulations_routes_registered_in_app() -> None:
    """FastAPI app has the simulations routes registered."""
    openapi_paths = app.openapi()["paths"]
    assert "/simulations/" in openapi_paths
    assert "get" in openapi_paths["/simulations/"]
    assert "/simulations/{simulation_id}" in openapi_paths
    assert "get" in openapi_paths["/simulations/{simulation_id}"]
