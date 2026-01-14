"""Synthetic data generation for testing and demonstration."""

import random
import uuid
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from molslinjen.models.vehicle import Vehicle, VehicleType, VEHICLE_SPECS
from molslinjen.models.departure import Departure, DepartureStatus, Route
from molslinjen.models.ferry import Ferry, create_standard_ferry, create_large_ferry


# Import BASE_PRICES from pricing module for vehicle base prices
BASE_PRICES = {
    VehicleType.CAR: 450.0,
    VehicleType.MOTORCYCLE: 200.0,
    VehicleType.TRUCK_SMALL: 1200.0,
    VehicleType.TRUCK_LARGE: 2500.0,
    VehicleType.BUS: 3000.0,
    VehicleType.CARAVAN: 800.0,
    VehicleType.BICYCLE: 50.0,
    VehicleType.PEDESTRIAN: 150.0,
}


class DataGenerator:
    """
    Generates synthetic ferry operation data for testing and demos.

    Creates realistic patterns including:
    - Seasonal variations
    - Day-of-week patterns
    - Holiday peaks
    - Weather effects
    """

    def __init__(self, seed: int = 42):
        """Initialize generator with random seed for reproducibility."""
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

        # Default routes
        self.routes = self._create_default_routes()
        self.ferries = self._create_default_ferries()

    def _create_default_routes(self) -> list[Route]:
        """Create default Molslinjen-style routes."""
        return [
            Route(
                id="route_odden_aarhus",
                name="Odden - Aarhus",
                origin_port="Odden",
                destination_port="Aarhus",
                distance_nautical_miles=45,
                typical_duration_minutes=65,
            ),
            Route(
                id="route_spodsbjerg_tars",
                name="Spodsbjerg - Tårs",
                origin_port="Spodsbjerg",
                destination_port="Tårs",
                distance_nautical_miles=8,
                typical_duration_minutes=45,
            ),
            Route(
                id="route_bornholm",
                name="Ystad - Rønne",
                origin_port="Ystad",
                destination_port="Rønne",
                distance_nautical_miles=45,
                typical_duration_minutes=80,
            ),
        ]

    def _create_default_ferries(self) -> list[Ferry]:
        """Create default ferry fleet."""
        return [
            create_large_ferry("ferry_express1", "Express 1", "route_odden_aarhus"),
            create_large_ferry("ferry_express2", "Express 2", "route_odden_aarhus"),
            create_standard_ferry("ferry_standard1", "Standard 1", "route_spodsbjerg_tars"),
            create_standard_ferry("ferry_bornholm", "Bornholm Ferry", "route_bornholm"),
        ]

    def generate_vehicles(
        self,
        departure_id: str,
        count: int,
        departure_time: datetime,
    ) -> list[Vehicle]:
        """
        Generate a list of vehicles for a departure.

        Args:
            departure_id: Associated departure ID
            count: Number of vehicles to generate
            departure_time: Departure time (affects vehicle mix)

        Returns:
            List of generated vehicles
        """
        vehicles = []

        # Determine vehicle type distribution based on time
        distribution = self._get_vehicle_distribution(departure_time)

        for _ in range(count):
            # Select vehicle type based on distribution
            vtype = random.choices(
                list(distribution.keys()),
                weights=list(distribution.values()),
                k=1
            )[0]

            # Generate booking time (1 hour to 30 days before departure)
            booking_offset = timedelta(
                hours=random.uniform(1, 720)  # 1 hour to 30 days
            )
            booking_time = departure_time - booking_offset

            vehicle = Vehicle(
                id=f"v_{uuid.uuid4().hex[:12]}",
                vehicle_type=vtype,
                booking_time=booking_time,
                departure_id=departure_id,
                base_price=BASE_PRICES.get(vtype, 450.0),
            )
            vehicles.append(vehicle)

        return vehicles

    def _get_vehicle_distribution(self, dt: datetime) -> dict[VehicleType, float]:
        """Get vehicle type distribution based on time patterns."""
        # Base distribution
        distribution = {
            VehicleType.CAR: 0.65,
            VehicleType.MOTORCYCLE: 0.05,
            VehicleType.TRUCK_SMALL: 0.10,
            VehicleType.TRUCK_LARGE: 0.06,
            VehicleType.BUS: 0.02,
            VehicleType.CARAVAN: 0.06,
            VehicleType.BICYCLE: 0.04,
            VehicleType.PEDESTRIAN: 0.02,
        }

        # Adjust for weekday/weekend
        if dt.weekday() >= 5:  # Weekend
            distribution[VehicleType.CAR] += 0.10
            distribution[VehicleType.CARAVAN] += 0.05
            distribution[VehicleType.TRUCK_LARGE] -= 0.04
            distribution[VehicleType.TRUCK_SMALL] -= 0.06

        # Adjust for summer (more leisure traffic)
        if dt.month in (6, 7, 8):
            distribution[VehicleType.CARAVAN] += 0.05
            distribution[VehicleType.MOTORCYCLE] += 0.03
            distribution[VehicleType.BICYCLE] += 0.02

        # Normalize
        total = sum(distribution.values())
        return {k: v / total for k, v in distribution.items()}

    def generate_departure(
        self,
        route: Route,
        ferry: Ferry,
        scheduled_time: datetime,
        base_demand: int = 150,
    ) -> Departure:
        """
        Generate a departure with realistic booking patterns.

        Args:
            route: Route for this departure
            ferry: Ferry vessel
            scheduled_time: Scheduled departure time
            base_demand: Base expected vehicle count

        Returns:
            Generated Departure with vehicles
        """
        # Calculate actual demand with patterns
        demand = self._calculate_demand(scheduled_time, base_demand)

        departure = Departure(
            id=f"dep_{route.id}_{scheduled_time.strftime('%Y%m%d_%H%M')}",
            route_id=route.id,
            ferry_id=ferry.id,
            scheduled_time=scheduled_time,
            estimated_arrival=scheduled_time + route.typical_duration,
            total_lane_meters=ferry.total_lane_meters,
            status=DepartureStatus.SCHEDULED,
        )

        # Generate and add vehicles directly (bypassing is_bookable check for historical data)
        vehicles = self.generate_vehicles(departure.id, demand, scheduled_time)
        for vehicle in vehicles:
            # Direct assignment instead of add_vehicle to support historical dates
            departure.vehicles.append(vehicle)
            departure.booked_lane_meters += vehicle.lane_meters

        return departure

    def _calculate_demand(self, dt: datetime, base_demand: int) -> int:
        """Calculate demand based on temporal patterns."""
        demand = base_demand

        # Day of week pattern
        dow_factors = [0.7, 0.65, 0.7, 0.8, 1.2, 1.4, 1.3]  # Mon-Sun
        demand *= dow_factors[dt.weekday()]

        # Hour of day pattern
        if 6 <= dt.hour <= 9:
            demand *= 1.2  # Morning peak
        elif 16 <= dt.hour <= 19:
            demand *= 1.3  # Evening peak
        elif dt.hour < 6 or dt.hour > 22:
            demand *= 0.5  # Off-peak

        # Monthly seasonality
        month_factors = [0.6, 0.6, 0.7, 0.8, 0.9, 1.2, 1.5, 1.4, 0.9, 0.7, 0.6, 0.8]
        demand *= month_factors[dt.month - 1]

        # Add some noise
        demand *= np.random.uniform(0.85, 1.15)

        return max(10, int(round(demand)))

    def generate_historical_data(
        self,
        route: Route,
        ferry: Ferry,
        start_date: datetime,
        end_date: datetime,
        departures_per_day: int = 8,
    ) -> pd.DataFrame:
        """
        Generate historical departure data for ML training.

        Args:
            route: Route to generate data for
            ferry: Ferry vessel
            start_date: Start of historical period
            end_date: End of historical period
            departures_per_day: Number of departures per day

        Returns:
            DataFrame with historical departure data
        """
        data = []
        current_date = start_date

        # Generate departure times (evenly spaced through the day)
        departure_hours = np.linspace(6, 22, departures_per_day).astype(int)

        while current_date <= end_date:
            for hour in departure_hours:
                scheduled_time = current_date.replace(hour=hour, minute=0, second=0)

                departure = self.generate_departure(
                    route=route,
                    ferry=ferry,
                    scheduled_time=scheduled_time,
                    base_demand=150,
                )

                # Record departure metrics
                data.append({
                    "departure_id": departure.id,
                    "route_id": departure.route_id,
                    "ferry_id": departure.ferry_id,
                    "scheduled_time": departure.scheduled_time,
                    "vehicle_count": departure.vehicle_count,
                    "booked_lane_meters": departure.booked_lane_meters,
                    "capacity_utilization": departure.capacity_utilization,
                    "car_count": len([v for v in departure.vehicles if v.vehicle_type == VehicleType.CAR]),
                    "truck_count": len([v for v in departure.vehicles if v.vehicle_type in (VehicleType.TRUCK_SMALL, VehicleType.TRUCK_LARGE)]),
                    "motorcycle_count": len([v for v in departure.vehicles if v.vehicle_type == VehicleType.MOTORCYCLE]),
                    "caravan_count": len([v for v in departure.vehicles if v.vehicle_type == VehicleType.CARAVAN]),
                    "total_weight_tons": departure.get_total_weight(),
                })

            current_date += timedelta(days=1)

        return pd.DataFrame(data)

    def generate_future_departures(
        self,
        route: Route,
        ferry: Ferry,
        start_date: datetime,
        days_ahead: int = 7,
        departures_per_day: int = 8,
    ) -> list[Departure]:
        """
        Generate future departures for pricing and forecasting.

        Args:
            route: Route for departures
            ferry: Ferry vessel
            start_date: Start date
            days_ahead: Number of days to generate
            departures_per_day: Departures per day

        Returns:
            List of future departures (without vehicles - for prediction)
        """
        departures = []
        departure_hours = np.linspace(6, 22, departures_per_day).astype(int)

        for day_offset in range(days_ahead):
            current_date = start_date + timedelta(days=day_offset)

            for hour in departure_hours:
                scheduled_time = current_date.replace(hour=hour, minute=0, second=0)

                departure = Departure(
                    id=f"dep_{route.id}_{scheduled_time.strftime('%Y%m%d_%H%M')}",
                    route_id=route.id,
                    ferry_id=ferry.id,
                    scheduled_time=scheduled_time,
                    estimated_arrival=scheduled_time + route.typical_duration,
                    total_lane_meters=ferry.total_lane_meters,
                    status=DepartureStatus.SCHEDULED,
                )
                departures.append(departure)

        return departures

    def simulate_real_time_arrivals(
        self,
        departure: Departure,
        prediction_accuracy: float = 0.9,
    ) -> Departure:
        """
        Simulate real-time vehicle arrivals (actual vs predicted).

        Args:
            departure: Departure with predicted vehicles
            prediction_accuracy: How close actual should be to predicted (0-1)

        Returns:
            Updated departure with simulated actual arrivals
        """
        predicted_count = departure.vehicle_count

        # Add some realistic variance
        actual_count = int(predicted_count * np.random.uniform(
            prediction_accuracy,
            2 - prediction_accuracy,
        ))

        # Generate actual vehicles
        vehicles = self.generate_vehicles(
            departure.id,
            actual_count,
            departure.scheduled_time,
        )

        # Update departure
        departure.vehicles = []
        departure.booked_lane_meters = 0
        for vehicle in vehicles:
            departure.add_vehicle(vehicle)

        return departure
