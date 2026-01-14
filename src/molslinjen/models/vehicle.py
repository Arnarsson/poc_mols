"""Vehicle models for ferry operations."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class VehicleType(str, Enum):
    """Classification of vehicle types for ferry transport."""

    CAR = "car"
    MOTORCYCLE = "motorcycle"
    TRUCK_SMALL = "truck_small"  # < 7.5 tons
    TRUCK_LARGE = "truck_large"  # >= 7.5 tons
    BUS = "bus"
    CARAVAN = "caravan"
    BICYCLE = "bicycle"
    PEDESTRIAN = "pedestrian"  # Walk-on passengers (no vehicle)


class VehicleSpecs(BaseModel):
    """Physical specifications for each vehicle type."""

    length_meters: float = Field(ge=0, description="Vehicle length in meters")
    width_meters: float = Field(ge=0, description="Vehicle width in meters")
    height_meters: float = Field(ge=0, description="Vehicle height in meters")
    weight_tons: float = Field(ge=0, description="Vehicle weight in tons")
    lane_meters: float = Field(ge=0, description="Lane meters occupied")


# Default specifications for each vehicle type
VEHICLE_SPECS: dict[VehicleType, VehicleSpecs] = {
    VehicleType.CAR: VehicleSpecs(
        length_meters=4.5, width_meters=1.8, height_meters=1.5, weight_tons=1.5, lane_meters=5.0
    ),
    VehicleType.MOTORCYCLE: VehicleSpecs(
        length_meters=2.2, width_meters=0.8, height_meters=1.2, weight_tons=0.3, lane_meters=2.5
    ),
    VehicleType.TRUCK_SMALL: VehicleSpecs(
        length_meters=8.0, width_meters=2.5, height_meters=3.0, weight_tons=7.0, lane_meters=9.0
    ),
    VehicleType.TRUCK_LARGE: VehicleSpecs(
        length_meters=16.5, width_meters=2.6, height_meters=4.0, weight_tons=25.0, lane_meters=18.0
    ),
    VehicleType.BUS: VehicleSpecs(
        length_meters=12.0, width_meters=2.5, height_meters=3.5, weight_tons=15.0, lane_meters=13.0
    ),
    VehicleType.CARAVAN: VehicleSpecs(
        length_meters=10.0, width_meters=2.3, height_meters=2.8, weight_tons=3.5, lane_meters=11.0
    ),
    VehicleType.BICYCLE: VehicleSpecs(
        length_meters=1.8, width_meters=0.6, height_meters=1.0, weight_tons=0.02, lane_meters=1.0
    ),
    VehicleType.PEDESTRIAN: VehicleSpecs(
        length_meters=0.0, width_meters=0.0, height_meters=0.0, weight_tons=0.08, lane_meters=0.0
    ),
}


class Vehicle(BaseModel):
    """Represents a vehicle booking for ferry transport."""

    id: str = Field(description="Unique vehicle/booking identifier")
    vehicle_type: VehicleType
    booking_time: datetime = Field(description="When the booking was made")
    departure_id: str = Field(description="Associated departure ID")

    # Optional override specs (for non-standard vehicles)
    custom_length: Optional[float] = Field(default=None, ge=0)
    custom_weight: Optional[float] = Field(default=None, ge=0)

    # Pricing
    base_price: float = Field(ge=0, description="Base price in DKK")
    final_price: Optional[float] = Field(default=None, ge=0, description="Final price after dynamic adjustment")

    # Status
    checked_in: bool = Field(default=False)
    loaded: bool = Field(default=False)
    deck_assignment: Optional[str] = Field(default=None)
    lane_assignment: Optional[int] = Field(default=None)

    @property
    def specs(self) -> VehicleSpecs:
        """Get vehicle specifications, using custom values if provided."""
        base_specs = VEHICLE_SPECS[self.vehicle_type]
        return VehicleSpecs(
            length_meters=self.custom_length or base_specs.length_meters,
            width_meters=base_specs.width_meters,
            height_meters=base_specs.height_meters,
            weight_tons=self.custom_weight or base_specs.weight_tons,
            lane_meters=self.custom_length or base_specs.lane_meters,
        )

    @property
    def lane_meters(self) -> float:
        """Get lane meters this vehicle occupies."""
        return self.specs.lane_meters

    @property
    def weight_tons(self) -> float:
        """Get weight in tons."""
        return self.specs.weight_tons


class VehicleCount(BaseModel):
    """Aggregated count of vehicles by type."""

    vehicle_type: VehicleType
    count: int = Field(ge=0)
    total_lane_meters: float = Field(ge=0)
    total_weight_tons: float = Field(ge=0)

    @classmethod
    def from_vehicles(cls, vehicle_type: VehicleType, vehicles: list[Vehicle]) -> "VehicleCount":
        """Create a count from a list of vehicles of the same type."""
        filtered = [v for v in vehicles if v.vehicle_type == vehicle_type]
        return cls(
            vehicle_type=vehicle_type,
            count=len(filtered),
            total_lane_meters=sum(v.lane_meters for v in filtered),
            total_weight_tons=sum(v.weight_tons for v in filtered),
        )
