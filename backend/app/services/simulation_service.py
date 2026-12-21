"""Service layer for querying simulation run metadata from MongoDB."""

from typing import List, Optional

from pymongo.database import Database

from app.database import database
from app.schemas.simulation import SimulationResponse


def get_all_simulations(db: Optional[Database] = None) -> List[SimulationResponse]:
    """Retrieve all simulation run metadata records from MongoDB.

    MongoDB internal `_id` field is excluded from projection.
    """
    target_db = db if db is not None else database
    documents = target_db.simulation_runs.find({}, {"_id": 0})
    return [
        SimulationResponse.model_validate(document)
        for document in documents
    ]


def get_simulation_by_id(
    simulation_id: str,
    db: Optional[Database] = None
) -> Optional[SimulationResponse]:
    """Retrieve a single simulation run metadata record by its simulation_id.

    MongoDB internal `_id` field is excluded from projection.
    Returns None if no matching simulation run is found.
    """
    target_db = db if db is not None else database
    document = target_db.simulation_runs.find_one(
        {"simulation_id": simulation_id},
        {"_id": 0}
    )
    if document is None:
        return None
    return SimulationResponse.model_validate(document)
