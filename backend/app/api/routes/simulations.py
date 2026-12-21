"""API routes for retrieving simulation run metadata."""

from fastapi import APIRouter, HTTPException, status
from pymongo.errors import PyMongoError

from app.schemas.simulation import SimulationListResponse, SimulationResponse
from app.services.simulation_service import (
    get_all_simulations,
    get_simulation_by_id,
)

router = APIRouter(
    prefix="/simulations",
    tags=["Simulations"]
)


@router.get("/", response_model=SimulationListResponse)
@router.get("", response_model=SimulationListResponse, include_in_schema=False)
def list_simulations() -> SimulationListResponse:
    """Retrieve saved simulation metadata from `simulation_runs`."""
    try:
        simulations = get_all_simulations()
        return SimulationListResponse(
            count=len(simulations),
            simulations=simulations
        )
    except PyMongoError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database error occurred: {str(err)}"
        )


@router.get("/{simulation_id}", response_model=SimulationResponse)
def get_simulation(simulation_id: str) -> SimulationResponse:
    """Retrieve one simulation using its `simulation_id`."""
    try:
        simulation = get_simulation_by_id(simulation_id)
        if simulation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Simulation with ID '{simulation_id}' not found"
            )
        return simulation
    except HTTPException:
        raise
    except PyMongoError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database error occurred: {str(err)}"
        )

