"""Data models for the ferry operations system."""

from molslinjen.models.vehicle import Vehicle, VehicleType
from molslinjen.models.departure import Departure, DepartureStatus
from molslinjen.models.ferry import Ferry, FerryDeck

__all__ = [
    "Vehicle",
    "VehicleType",
    "Departure",
    "DepartureStatus",
    "Ferry",
    "FerryDeck",
]
