"""
Molslinjen Dynamic Pricing System

AI-driven vehicle forecasting and dynamic pricing for ferry operations.
"""

__version__ = "0.1.0"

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
