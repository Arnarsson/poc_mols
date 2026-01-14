"""Dynamic pricing engine for ferry operations."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from molslinjen.models.vehicle import VehicleType
from molslinjen.models.departure import Departure


class PricingStrategy(str, Enum):
    """Available pricing strategies."""

    YIELD_MANAGEMENT = "yield_management"  # Maximize revenue
    LOAD_BALANCING = "load_balancing"  # Spread demand across departures
    COMPETITIVE = "competitive"  # Match competitor pricing
    PROMOTIONAL = "promotional"  # Attract customers


@dataclass
class PriceRecommendation:
    """Price recommendation for a departure."""

    departure_id: str
    base_price_dkk: float
    recommended_multiplier: float
    recommended_price_dkk: float
    price_per_vehicle_type: dict[VehicleType, float]
    confidence: float
    reasoning: str
    valid_until: datetime


class PriceElasticity(BaseModel):
    """Price elasticity model for demand sensitivity."""

    vehicle_type: VehicleType
    elasticity_coefficient: float = Field(
        default=-1.2,
        description="Price elasticity (% change in demand per % change in price)"
    )
    max_price_multiplier: float = Field(default=2.5)
    min_price_multiplier: float = Field(default=0.5)


# Default elasticity by vehicle type
DEFAULT_ELASTICITY: dict[VehicleType, PriceElasticity] = {
    VehicleType.CAR: PriceElasticity(
        vehicle_type=VehicleType.CAR,
        elasticity_coefficient=-1.3,  # More price sensitive
        max_price_multiplier=2.0,
        min_price_multiplier=0.6,
    ),
    VehicleType.TRUCK_LARGE: PriceElasticity(
        vehicle_type=VehicleType.TRUCK_LARGE,
        elasticity_coefficient=-0.5,  # Less price sensitive (business)
        max_price_multiplier=3.0,
        min_price_multiplier=0.8,
    ),
    VehicleType.TRUCK_SMALL: PriceElasticity(
        vehicle_type=VehicleType.TRUCK_SMALL,
        elasticity_coefficient=-0.7,
        max_price_multiplier=2.5,
        min_price_multiplier=0.7,
    ),
    VehicleType.BUS: PriceElasticity(
        vehicle_type=VehicleType.BUS,
        elasticity_coefficient=-0.4,  # Very inelastic (scheduled tours)
        max_price_multiplier=2.0,
        min_price_multiplier=0.9,
    ),
    VehicleType.MOTORCYCLE: PriceElasticity(
        vehicle_type=VehicleType.MOTORCYCLE,
        elasticity_coefficient=-1.5,  # Very price sensitive
        max_price_multiplier=1.8,
        min_price_multiplier=0.5,
    ),
    VehicleType.CARAVAN: PriceElasticity(
        vehicle_type=VehicleType.CARAVAN,
        elasticity_coefficient=-1.0,
        max_price_multiplier=2.0,
        min_price_multiplier=0.6,
    ),
    VehicleType.BICYCLE: PriceElasticity(
        vehicle_type=VehicleType.BICYCLE,
        elasticity_coefficient=-2.0,  # Highly price sensitive
        max_price_multiplier=1.5,
        min_price_multiplier=0.4,
    ),
    VehicleType.PEDESTRIAN: PriceElasticity(
        vehicle_type=VehicleType.PEDESTRIAN,
        elasticity_coefficient=-1.8,
        max_price_multiplier=1.5,
        min_price_multiplier=0.5,
    ),
}


# Base prices by vehicle type (DKK)
BASE_PRICES: dict[VehicleType, float] = {
    VehicleType.CAR: 450.0,
    VehicleType.MOTORCYCLE: 200.0,
    VehicleType.TRUCK_SMALL: 1200.0,
    VehicleType.TRUCK_LARGE: 2500.0,
    VehicleType.BUS: 3000.0,
    VehicleType.CARAVAN: 800.0,
    VehicleType.BICYCLE: 50.0,
    VehicleType.PEDESTRIAN: 150.0,
}


class DynamicPricingEngine:
    """
    Dynamic pricing engine for ferry departures.

    Implements yield management algorithms to optimize revenue
    while balancing capacity utilization across departures.
    """

    def __init__(
        self,
        strategy: PricingStrategy = PricingStrategy.YIELD_MANAGEMENT,
        elasticity_model: Optional[dict[VehicleType, PriceElasticity]] = None,
    ):
        """
        Initialize pricing engine.

        Args:
            strategy: Primary pricing strategy
            elasticity_model: Custom price elasticity model
        """
        self.strategy = strategy
        self.elasticity = elasticity_model or DEFAULT_ELASTICITY
        self.base_prices = BASE_PRICES.copy()

        # Revenue optimization parameters
        self.target_utilization = 0.85  # Target 85% capacity
        self.price_update_interval_hours = 1.0
        self.min_booking_window_hours = 0.5

    def calculate_price(
        self,
        departure: Departure,
        vehicle_type: VehicleType,
        predicted_demand: Optional[int] = None,
        competitor_price: Optional[float] = None,
    ) -> PriceRecommendation:
        """
        Calculate recommended price for a vehicle type on a departure.

        Args:
            departure: Departure to price
            vehicle_type: Type of vehicle
            predicted_demand: ML-predicted vehicle count
            competitor_price: Current competitor price (if available)

        Returns:
            PriceRecommendation with optimal pricing
        """
        base_price = self.base_prices[vehicle_type]
        elasticity = self.elasticity.get(vehicle_type, DEFAULT_ELASTICITY[VehicleType.CAR])

        # Calculate multiplier based on multiple factors
        multiplier = 1.0
        reasoning_parts = []

        # 1. Capacity-based pricing
        capacity_multiplier = self._calculate_capacity_multiplier(departure)
        multiplier *= capacity_multiplier
        reasoning_parts.append(f"Capacity factor: {capacity_multiplier:.2f}")

        # 2. Time-to-departure pricing
        time_multiplier = self._calculate_time_multiplier(departure)
        multiplier *= time_multiplier
        reasoning_parts.append(f"Time factor: {time_multiplier:.2f}")

        # 3. Demand prediction adjustment
        if predicted_demand is not None:
            demand_multiplier = self._calculate_demand_multiplier(
                departure, predicted_demand
            )
            multiplier *= demand_multiplier
            reasoning_parts.append(f"Demand factor: {demand_multiplier:.2f}")

        # 4. Temporal pattern adjustment
        temporal_multiplier = self._calculate_temporal_multiplier(departure)
        multiplier *= temporal_multiplier
        reasoning_parts.append(f"Temporal factor: {temporal_multiplier:.2f}")

        # 5. Competitor price adjustment (if available)
        if competitor_price and self.strategy == PricingStrategy.COMPETITIVE:
            comp_multiplier = self._calculate_competitor_multiplier(
                base_price, competitor_price
            )
            multiplier *= comp_multiplier
            reasoning_parts.append(f"Competitor factor: {comp_multiplier:.2f}")

        # Apply elasticity constraints
        multiplier = np.clip(
            multiplier,
            elasticity.min_price_multiplier,
            elasticity.max_price_multiplier,
        )

        # Calculate final price
        recommended_price = round(base_price * multiplier, 2)

        # Calculate prices for all vehicle types
        price_per_type = self._calculate_all_type_prices(multiplier)

        return PriceRecommendation(
            departure_id=departure.id,
            base_price_dkk=base_price,
            recommended_multiplier=multiplier,
            recommended_price_dkk=recommended_price,
            price_per_vehicle_type=price_per_type,
            confidence=self._calculate_price_confidence(departure, predicted_demand),
            reasoning="; ".join(reasoning_parts),
            valid_until=datetime.now() + timedelta(hours=self.price_update_interval_hours),
        )

    def _calculate_capacity_multiplier(self, departure: Departure) -> float:
        """Calculate price multiplier based on capacity utilization."""
        utilization = departure.capacity_utilization / 100

        if utilization >= 0.95:
            # Near full - maximum premium
            return 1.8
        elif utilization >= 0.85:
            # High demand - significant premium
            return 1.0 + (utilization - 0.85) * 4
        elif utilization >= 0.70:
            # Good demand - moderate premium
            return 1.0 + (utilization - 0.70) * 1.5
        elif utilization >= 0.50:
            # Moderate demand - standard pricing
            return 1.0
        elif utilization >= 0.30:
            # Low demand - discount to fill
            return 0.9 + (utilization - 0.30) * 0.5
        else:
            # Very low demand - significant discount
            return 0.7 + utilization

    def _calculate_time_multiplier(self, departure: Departure) -> float:
        """Calculate price multiplier based on time until departure."""
        hours_until = departure.hours_until_departure

        if hours_until <= 2:
            # Last minute - premium pricing
            return 1.3
        elif hours_until <= 6:
            # Same day - slight premium
            return 1.15
        elif hours_until <= 24:
            # Next day - standard
            return 1.0
        elif hours_until <= 72:
            # 2-3 days ahead - slight discount for early booking
            return 0.95
        elif hours_until <= 168:
            # Week ahead - early bird discount
            return 0.90
        else:
            # Far in advance - promotional pricing
            return 0.85

    def _calculate_demand_multiplier(
        self,
        departure: Departure,
        predicted_demand: int,
    ) -> float:
        """Calculate multiplier based on predicted demand vs capacity."""
        capacity_vehicles = departure.total_lane_meters / 5  # Approx vehicles
        demand_ratio = predicted_demand / max(1, capacity_vehicles)

        if demand_ratio >= 1.2:
            # Predicted overflow - premium pricing
            return 1.25
        elif demand_ratio >= 1.0:
            # Expected full - moderate premium
            return 1.1
        elif demand_ratio >= 0.8:
            # Good demand - standard
            return 1.0
        elif demand_ratio >= 0.6:
            # Below target - discount
            return 0.9
        else:
            # Low predicted demand - significant discount
            return 0.8

    def _calculate_temporal_multiplier(self, departure: Departure) -> float:
        """Calculate multiplier based on day/time patterns."""
        dt = departure.scheduled_time
        multiplier = 1.0

        # Weekend premium
        if dt.weekday() >= 5:
            multiplier *= 1.15

        # Summer season premium (June-August)
        if dt.month in (6, 7, 8):
            multiplier *= 1.2

        # Holiday premium
        if dt.month == 12 and dt.day >= 20:
            multiplier *= 1.25

        # Off-peak discount (early morning, late night)
        if dt.hour < 6 or dt.hour > 22:
            multiplier *= 0.85

        return multiplier

    def _calculate_competitor_multiplier(
        self,
        base_price: float,
        competitor_price: float,
    ) -> float:
        """Adjust pricing relative to competitor."""
        price_ratio = competitor_price / base_price

        # Stay competitive but don't race to the bottom
        if price_ratio > 1.2:
            # Competitor is expensive - we can charge more
            return min(1.15, price_ratio * 0.9)
        elif price_ratio < 0.8:
            # Competitor is cheap - match but not undercut too much
            return max(0.85, price_ratio * 1.05)
        else:
            # Similar pricing - stay close
            return 1.0

    def _calculate_all_type_prices(self, base_multiplier: float) -> dict[VehicleType, float]:
        """Calculate prices for all vehicle types."""
        prices = {}
        for vtype, base_price in self.base_prices.items():
            elasticity = self.elasticity.get(vtype, DEFAULT_ELASTICITY[VehicleType.CAR])

            # Adjust multiplier based on vehicle type elasticity
            type_multiplier = base_multiplier

            # Less elastic = can apply higher multiplier
            elasticity_factor = 1 + (1 + elasticity.elasticity_coefficient) * 0.1
            type_multiplier *= elasticity_factor

            # Apply type-specific bounds
            type_multiplier = np.clip(
                type_multiplier,
                elasticity.min_price_multiplier,
                elasticity.max_price_multiplier,
            )

            prices[vtype] = round(base_price * type_multiplier, 2)

        return prices

    def _calculate_price_confidence(
        self,
        departure: Departure,
        predicted_demand: Optional[int],
    ) -> float:
        """Calculate confidence in the price recommendation."""
        confidence = 0.7  # Base confidence

        # Higher confidence with demand prediction
        if predicted_demand is not None:
            confidence += 0.15

        # Higher confidence closer to departure
        if departure.hours_until_departure < 24:
            confidence += 0.1

        # Lower confidence for unusual times
        dt = departure.scheduled_time
        if dt.hour < 6 or dt.hour > 22:
            confidence -= 0.1

        return max(0.3, min(0.95, confidence))

    def optimize_departure_portfolio(
        self,
        departures: list[Departure],
        predicted_demands: Optional[dict[str, int]] = None,
    ) -> list[PriceRecommendation]:
        """
        Optimize pricing across multiple departures to balance load.

        Args:
            departures: List of departures to price
            predicted_demands: Predicted demand per departure ID

        Returns:
            List of price recommendations
        """
        predicted_demands = predicted_demands or {}
        recommendations = []

        # Calculate base prices for all departures
        for departure in departures:
            predicted = predicted_demands.get(departure.id)
            rec = self.calculate_price(
                departure,
                VehicleType.CAR,  # Use car as baseline
                predicted_demand=predicted,
            )
            recommendations.append(rec)

        # Load balancing: adjust prices to shift demand from full to empty departures
        if self.strategy == PricingStrategy.LOAD_BALANCING:
            recommendations = self._balance_load_prices(departures, recommendations)

        return recommendations

    def _balance_load_prices(
        self,
        departures: list[Departure],
        recommendations: list[PriceRecommendation],
    ) -> list[PriceRecommendation]:
        """Adjust prices to balance load across departures."""
        utilizations = [d.capacity_utilization for d in departures]
        avg_utilization = np.mean(utilizations) if utilizations else 50

        balanced_recommendations = []
        for departure, rec in zip(departures, recommendations):
            deviation = departure.capacity_utilization - avg_utilization

            # Increase price for high-utilization departures
            # Decrease price for low-utilization departures
            balance_factor = 1 + (deviation / 100) * 0.2

            new_multiplier = rec.recommended_multiplier * balance_factor
            new_price = round(rec.base_price_dkk * new_multiplier, 2)
            new_prices = {
                vtype: round(price * balance_factor, 2)
                for vtype, price in rec.price_per_vehicle_type.items()
            }

            balanced_recommendations.append(PriceRecommendation(
                departure_id=rec.departure_id,
                base_price_dkk=rec.base_price_dkk,
                recommended_multiplier=new_multiplier,
                recommended_price_dkk=new_price,
                price_per_vehicle_type=new_prices,
                confidence=rec.confidence,
                reasoning=f"{rec.reasoning}; Load balance factor: {balance_factor:.2f}",
                valid_until=rec.valid_until,
            ))

        return balanced_recommendations

    def estimate_revenue_impact(
        self,
        departure: Departure,
        recommendation: PriceRecommendation,
        predicted_vehicles: int,
    ) -> dict[str, float]:
        """
        Estimate revenue impact of a pricing decision.

        Returns:
            Dictionary with revenue metrics
        """
        # Base revenue at standard pricing
        base_revenue = sum(
            self.base_prices[vtype] * count
            for vtype, count in self._estimate_vehicle_mix(predicted_vehicles).items()
        )

        # Revenue with dynamic pricing
        dynamic_revenue = sum(
            recommendation.price_per_vehicle_type[vtype] * count
            for vtype, count in self._estimate_vehicle_mix(predicted_vehicles).items()
        )

        # Estimate demand change due to pricing
        avg_elasticity = -1.0
        price_change_pct = (recommendation.recommended_multiplier - 1) * 100
        demand_change_pct = avg_elasticity * price_change_pct

        adjusted_vehicles = int(predicted_vehicles * (1 + demand_change_pct / 100))
        adjusted_revenue = sum(
            recommendation.price_per_vehicle_type[vtype] * count
            for vtype, count in self._estimate_vehicle_mix(adjusted_vehicles).items()
        )

        return {
            "base_revenue_dkk": base_revenue,
            "dynamic_revenue_dkk": dynamic_revenue,
            "adjusted_revenue_dkk": adjusted_revenue,
            "revenue_uplift_dkk": adjusted_revenue - base_revenue,
            "revenue_uplift_percent": ((adjusted_revenue - base_revenue) / base_revenue) * 100 if base_revenue > 0 else 0,
            "predicted_vehicles": predicted_vehicles,
            "adjusted_vehicles": adjusted_vehicles,
        }

    def _estimate_vehicle_mix(self, total_vehicles: int) -> dict[VehicleType, int]:
        """Estimate vehicle mix from total count."""
        mix = {
            VehicleType.CAR: int(total_vehicles * 0.70),
            VehicleType.MOTORCYCLE: int(total_vehicles * 0.05),
            VehicleType.TRUCK_SMALL: int(total_vehicles * 0.08),
            VehicleType.TRUCK_LARGE: int(total_vehicles * 0.05),
            VehicleType.BUS: int(total_vehicles * 0.02),
            VehicleType.CARAVAN: int(total_vehicles * 0.05),
            VehicleType.BICYCLE: int(total_vehicles * 0.03),
            VehicleType.PEDESTRIAN: int(total_vehicles * 0.02),
        }
        return mix
