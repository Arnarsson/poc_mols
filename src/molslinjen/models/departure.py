"""Departure models for ferry scheduling."""

from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field

from molslinjen.models.vehicle import Vehicle, VehicleType, VehicleCount


class DepartureStatus(str, Enum):
    """Status of a departure."""

    SCHEDULED = "scheduled"  # Future departure, bookings open
    BOARDING = "boarding"  # Currently loading vehicles
    DEPARTED = "departed"  # En route
    ARRIVED = "arrived"  # Completed
    CANCELLED = "cancelled"


class Route(BaseModel):
    """Ferry route definition."""

    id: str
    name: str
    origin_port: str
    destination_port: str
    distance_nautical_miles: float = Field(ge=0)
    typical_duration_minutes: int = Field(ge=0)

    @property
    def typical_duration(self) -> timedelta:
        return timedelta(minutes=self.typical_duration_minutes)


class Departure(BaseModel):
    """Represents a single ferry departure."""

    id: str = Field(description="Unique departure identifier")
    route_id: str
    ferry_id: str
    scheduled_time: datetime
    estimated_arrival: Optional[datetime] = None
    actual_departure: Optional[datetime] = None
    actual_arrival: Optional[datetime] = None

    status: DepartureStatus = Field(default=DepartureStatus.SCHEDULED)

    # Capacity and bookings
    total_lane_meters: float = Field(ge=0, description="Total available lane meters")
    booked_lane_meters: float = Field(default=0, ge=0)

    # Vehicle bookings
    vehicles: list[Vehicle] = Field(default_factory=list)

    # Pricing state
    base_price_multiplier: float = Field(default=1.0, ge=0)
    current_price_multiplier: float = Field(default=1.0, ge=0)

    # Weather and conditions
    weather_condition: str = Field(default="normal")
    sea_state: int = Field(default=2, ge=0, le=9)  # Beaufort scale

    @computed_field
    @property
    def available_lane_meters(self) -> float:
        """Remaining lane meter capacity."""
        return max(0, self.total_lane_meters - self.booked_lane_meters)

    @computed_field
    @property
    def capacity_utilization(self) -> float:
        """Current capacity utilization as percentage."""
        if self.total_lane_meters == 0:
            return 0.0
        return (self.booked_lane_meters / self.total_lane_meters) * 100

    @computed_field
    @property
    def vehicle_count(self) -> int:
        """Total number of vehicles booked."""
        return len(self.vehicles)

    @property
    def hours_until_departure(self) -> float:
        """Hours remaining until scheduled departure."""
        delta = self.scheduled_time - datetime.now()
        return max(0, delta.total_seconds() / 3600)

    @property
    def is_bookable(self) -> bool:
        """Check if departure can still accept bookings."""
        return (
            self.status == DepartureStatus.SCHEDULED
            and self.hours_until_departure > 0.5  # 30 min cutoff
            and self.available_lane_meters > 0
        )

    def get_vehicle_counts(self) -> list[VehicleCount]:
        """Get aggregated vehicle counts by type."""
        counts = []
        for vehicle_type in VehicleType:
            count = VehicleCount.from_vehicles(vehicle_type, self.vehicles)
            if count.count > 0:
                counts.append(count)
        return counts

    def add_vehicle(self, vehicle: Vehicle) -> bool:
        """Attempt to add a vehicle to this departure."""
        if not self.is_bookable:
            return False
        if vehicle.lane_meters > self.available_lane_meters:
            return False
        self.vehicles.append(vehicle)
        self.booked_lane_meters += vehicle.lane_meters
        return True

    def get_total_weight(self) -> float:
        """Get total weight of all booked vehicles in tons."""
        return sum(v.weight_tons for v in self.vehicles)

    def get_delay_minutes(self) -> Optional[int]:
        """Calculate delay if departed, otherwise None."""
        if self.actual_departure is None:
            return None
        delta = self.actual_departure - self.scheduled_time
        return int(delta.total_seconds() / 60)


class DepartureMetrics(BaseModel):
    """Performance metrics for a departure."""

    departure_id: str
    capacity_utilization: float
    vehicle_count: int
    total_revenue: float
    delay_minutes: int
    fuel_efficiency_score: float  # 0-100, based on loading optimization

    # Predictions vs actuals (for model evaluation)
    predicted_vehicles: Optional[int] = None
    actual_vehicles: Optional[int] = None
    prediction_error: Optional[float] = None

    @classmethod
    def from_departure(
        cls,
        departure: Departure,
        total_revenue: float,
        fuel_efficiency_score: float,
        predicted_vehicles: Optional[int] = None,
    ) -> "DepartureMetrics":
        """Create metrics from a completed departure."""
        actual_vehicles = departure.vehicle_count
        prediction_error = None
        if predicted_vehicles is not None:
            prediction_error = abs(actual_vehicles - predicted_vehicles) / max(1, actual_vehicles)

        return cls(
            departure_id=departure.id,
            capacity_utilization=departure.capacity_utilization,
            vehicle_count=actual_vehicles,
            total_revenue=total_revenue,
            delay_minutes=departure.get_delay_minutes() or 0,
            fuel_efficiency_score=fuel_efficiency_score,
            predicted_vehicles=predicted_vehicles,
            actual_vehicles=actual_vehicles,
            prediction_error=prediction_error,
        )
