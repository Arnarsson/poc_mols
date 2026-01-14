"""API service layer integrating all components."""

from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from pydantic import BaseModel, Field

from molslinjen.models.vehicle import Vehicle, VehicleType
from molslinjen.models.departure import Departure, DepartureStatus, Route
from molslinjen.models.ferry import Ferry, create_standard_ferry
from molslinjen.forecasting.predictor import VehiclePredictor, PredictionResult
from molslinjen.optimization.loading import LoadingOptimizer, LoadingPlan
from molslinjen.optimization.pricing import (
    DynamicPricingEngine,
    PriceRecommendation,
    PricingStrategy,
)
from molslinjen.data.generator import DataGenerator


class BookingRequest(BaseModel):
    """Request to book a vehicle on a departure."""

    departure_id: str
    vehicle_type: VehicleType
    custom_length: Optional[float] = None
    custom_weight: Optional[float] = None


class BookingResponse(BaseModel):
    """Response to a booking request."""

    success: bool
    booking_id: Optional[str] = None
    departure_id: str
    vehicle_type: VehicleType
    price_dkk: float
    message: str


class DepartureInfo(BaseModel):
    """Full information about a departure."""

    departure_id: str
    route_name: str
    scheduled_time: datetime
    status: str
    capacity_utilization: float
    available_lane_meters: float
    vehicle_count: int
    price_multiplier: float
    prices_by_type: dict[str, float]


class SystemMetrics(BaseModel):
    """System-wide performance metrics."""

    total_departures: int
    avg_capacity_utilization: float
    total_revenue_dkk: float
    avg_prediction_accuracy: float
    fuel_savings_percent: float


class FerryPricingService:
    """
    Main service integrating forecasting, optimization, and pricing.

    This is the central orchestration layer that combines:
    - ML-based demand forecasting
    - Loading optimization
    - Dynamic pricing
    """

    def __init__(
        self,
        pricing_strategy: PricingStrategy = PricingStrategy.YIELD_MANAGEMENT,
    ):
        """
        Initialize the service.

        Args:
            pricing_strategy: Pricing strategy to use
        """
        self.predictor = VehiclePredictor()
        self.loading_optimizer = LoadingOptimizer()
        self.pricing_engine = DynamicPricingEngine(strategy=pricing_strategy)
        self.data_generator = DataGenerator()

        # In-memory storage (would be database in production)
        self.departures: dict[str, Departure] = {}
        self.routes: dict[str, Route] = {r.id: r for r in self.data_generator.routes}
        self.ferries: dict[str, Ferry] = {f.id: f for f in self.data_generator.ferries}
        self.historical_data: Optional[pd.DataFrame] = None

        self._is_initialized = False

    def initialize(self, training_days: int = 365) -> dict[str, float]:
        """
        Initialize the service with historical data and train models.

        Args:
            training_days: Days of historical data to generate and train on

        Returns:
            Training metrics
        """
        # Generate historical data
        route = self.data_generator.routes[0]
        ferry = self.data_generator.ferries[0]

        end_date = datetime.now() - timedelta(days=1)
        start_date = end_date - timedelta(days=training_days)

        self.historical_data = self.data_generator.generate_historical_data(
            route=route,
            ferry=ferry,
            start_date=start_date,
            end_date=end_date,
        )

        # Train predictor
        training_metrics = self.predictor.train(
            self.historical_data,
            target_col="vehicle_count",
        )

        # Generate upcoming departures
        upcoming = self.data_generator.generate_future_departures(
            route=route,
            ferry=ferry,
            start_date=datetime.now(),
            days_ahead=14,
        )

        for departure in upcoming:
            self.departures[departure.id] = departure

        self._is_initialized = True

        return training_metrics

    def get_price_for_departure(
        self,
        departure_id: str,
        vehicle_type: VehicleType,
    ) -> PriceRecommendation:
        """
        Get current price recommendation for a departure.

        Args:
            departure_id: Departure ID
            vehicle_type: Type of vehicle

        Returns:
            PriceRecommendation with current pricing
        """
        departure = self.departures.get(departure_id)
        if not departure:
            raise ValueError(f"Departure {departure_id} not found")

        # Get prediction for demand
        prediction = self.predict_demand(departure_id)

        return self.pricing_engine.calculate_price(
            departure=departure,
            vehicle_type=vehicle_type,
            predicted_demand=prediction.predicted_total_vehicles if prediction else None,
        )

    def predict_demand(self, departure_id: str) -> Optional[PredictionResult]:
        """
        Predict vehicle demand for a departure.

        Args:
            departure_id: Departure ID

        Returns:
            PredictionResult or None if not available
        """
        if not self._is_initialized:
            return None

        departure = self.departures.get(departure_id)
        if not departure:
            return None

        route = self.routes.get(departure.route_id)

        return self.predictor.predict(
            departure_time=departure.scheduled_time,
            route_id=departure.route_id,
            recent_history=self.historical_data,
        )

    def book_vehicle(self, request: BookingRequest) -> BookingResponse:
        """
        Book a vehicle on a departure.

        Args:
            request: Booking request

        Returns:
            BookingResponse with result
        """
        departure = self.departures.get(request.departure_id)
        if not departure:
            return BookingResponse(
                success=False,
                departure_id=request.departure_id,
                vehicle_type=request.vehicle_type,
                price_dkk=0,
                message=f"Departure {request.departure_id} not found",
            )

        if not departure.is_bookable:
            return BookingResponse(
                success=False,
                departure_id=request.departure_id,
                vehicle_type=request.vehicle_type,
                price_dkk=0,
                message="Departure is not accepting bookings",
            )

        # Get current price
        price_rec = self.get_price_for_departure(
            request.departure_id,
            request.vehicle_type,
        )
        price = price_rec.price_per_vehicle_type.get(
            request.vehicle_type,
            price_rec.recommended_price_dkk,
        )

        # Create vehicle
        import uuid
        vehicle = Vehicle(
            id=f"v_{uuid.uuid4().hex[:12]}",
            vehicle_type=request.vehicle_type,
            booking_time=datetime.now(),
            departure_id=request.departure_id,
            base_price=price_rec.base_price_dkk,
            final_price=price,
            custom_length=request.custom_length,
            custom_weight=request.custom_weight,
        )

        # Try to add to departure
        if departure.add_vehicle(vehicle):
            return BookingResponse(
                success=True,
                booking_id=vehicle.id,
                departure_id=request.departure_id,
                vehicle_type=request.vehicle_type,
                price_dkk=price,
                message="Booking confirmed",
            )
        else:
            return BookingResponse(
                success=False,
                departure_id=request.departure_id,
                vehicle_type=request.vehicle_type,
                price_dkk=price,
                message="No capacity available",
            )

    def get_departure_info(self, departure_id: str) -> Optional[DepartureInfo]:
        """Get full information about a departure."""
        departure = self.departures.get(departure_id)
        if not departure:
            return None

        route = self.routes.get(departure.route_id)
        price_rec = self.get_price_for_departure(departure_id, VehicleType.CAR)

        return DepartureInfo(
            departure_id=departure.id,
            route_name=route.name if route else "Unknown",
            scheduled_time=departure.scheduled_time,
            status=departure.status.value,
            capacity_utilization=departure.capacity_utilization,
            available_lane_meters=departure.available_lane_meters,
            vehicle_count=departure.vehicle_count,
            price_multiplier=price_rec.recommended_multiplier,
            prices_by_type={
                vtype.value: price
                for vtype, price in price_rec.price_per_vehicle_type.items()
            },
        )

    def optimize_loading(self, departure_id: str) -> Optional[LoadingPlan]:
        """
        Create optimized loading plan for a departure.

        Args:
            departure_id: Departure ID

        Returns:
            LoadingPlan or None
        """
        departure = self.departures.get(departure_id)
        if not departure:
            return None

        ferry = self.ferries.get(departure.ferry_id)
        if not ferry:
            return None

        return self.loading_optimizer.optimize(
            vehicles=departure.vehicles,
            ferry=ferry,
            departure_id=departure_id,
        )

    def get_all_departures(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> list[DepartureInfo]:
        """Get all departures within a time range."""
        start_time = start_time or datetime.now()
        end_time = end_time or (datetime.now() + timedelta(days=7))

        departures = []
        for dep_id, departure in self.departures.items():
            if start_time <= departure.scheduled_time <= end_time:
                info = self.get_departure_info(dep_id)
                if info:
                    departures.append(info)

        return sorted(departures, key=lambda x: x.scheduled_time)

    def get_system_metrics(self) -> SystemMetrics:
        """Get system-wide performance metrics."""
        departures_list = list(self.departures.values())

        total_departures = len(departures_list)
        avg_utilization = (
            sum(d.capacity_utilization for d in departures_list) / total_departures
            if total_departures > 0 else 0
        )

        # Calculate total revenue from booked vehicles
        total_revenue = sum(
            v.final_price or v.base_price
            for d in departures_list
            for v in d.vehicles
        )

        return SystemMetrics(
            total_departures=total_departures,
            avg_capacity_utilization=avg_utilization,
            total_revenue_dkk=total_revenue,
            avg_prediction_accuracy=0.85,  # Placeholder
            fuel_savings_percent=3.0,  # Target from case study
        )

    def simulate_day_operations(self, date: datetime) -> dict[str, any]:
        """
        Simulate a full day of operations for analysis.

        Returns metrics comparing baseline vs optimized performance.
        """
        route = self.data_generator.routes[0]
        ferry = self.data_generator.ferries[0]

        # Generate departures for the day
        departures = self.data_generator.generate_future_departures(
            route=route,
            ferry=ferry,
            start_date=date,
            days_ahead=1,
        )

        results = {
            "date": date.isoformat(),
            "departures": [],
            "total_baseline_revenue": 0,
            "total_optimized_revenue": 0,
            "total_fuel_savings_liters": 0,
        }

        for departure in departures:
            # Predict demand
            prediction = self.predictor.predict(
                departure_time=departure.scheduled_time,
                route_id=departure.route_id,
                recent_history=self.historical_data,
            )

            # Get pricing recommendation
            price_rec = self.pricing_engine.calculate_price(
                departure=departure,
                vehicle_type=VehicleType.CAR,
                predicted_demand=prediction.predicted_total_vehicles if prediction else 150,
            )

            # Simulate actual arrivals
            actual_departure = self.data_generator.simulate_real_time_arrivals(
                departure,
                prediction_accuracy=0.9,
            )

            # Optimize loading
            loading_plan = self.loading_optimizer.optimize(
                vehicles=actual_departure.vehicles,
                ferry=ferry,
                departure_id=actual_departure.id,
            )

            # Calculate revenue impact
            revenue_impact = self.pricing_engine.estimate_revenue_impact(
                departure=actual_departure,
                recommendation=price_rec,
                predicted_vehicles=prediction.predicted_total_vehicles if prediction else 150,
            )

            departure_result = {
                "departure_id": actual_departure.id,
                "scheduled_time": actual_departure.scheduled_time.isoformat(),
                "predicted_vehicles": prediction.predicted_total_vehicles if prediction else 0,
                "actual_vehicles": actual_departure.vehicle_count,
                "capacity_utilization": actual_departure.capacity_utilization,
                "price_multiplier": price_rec.recommended_multiplier,
                "baseline_revenue": revenue_impact["base_revenue_dkk"],
                "optimized_revenue": revenue_impact["adjusted_revenue_dkk"],
                "fuel_efficiency_score": loading_plan.fuel_efficiency_score if loading_plan else 0,
            }

            results["departures"].append(departure_result)
            results["total_baseline_revenue"] += revenue_impact["base_revenue_dkk"]
            results["total_optimized_revenue"] += revenue_impact["adjusted_revenue_dkk"]

        # Calculate summary metrics
        results["revenue_uplift_dkk"] = (
            results["total_optimized_revenue"] - results["total_baseline_revenue"]
        )
        results["revenue_uplift_percent"] = (
            (results["revenue_uplift_dkk"] / results["total_baseline_revenue"]) * 100
            if results["total_baseline_revenue"] > 0 else 0
        )

        return results
