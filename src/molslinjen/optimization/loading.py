"""Loading optimization for ferry vehicle placement."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from molslinjen.models.vehicle import Vehicle, VehicleType, VEHICLE_SPECS
from molslinjen.models.ferry import Ferry, FerryDeck, DeckType


@dataclass
class VehiclePlacement:
    """Placement of a vehicle on the ferry."""

    vehicle_id: str
    deck_id: str
    lane: int
    position_meters: float  # Position along the lane
    vehicle_type: VehicleType


@dataclass
class LoadingPlan:
    """Complete loading plan for a departure."""

    departure_id: str
    placements: list[VehiclePlacement] = field(default_factory=list)
    estimated_loading_time_minutes: int = 0
    weight_distribution_score: float = 0.0  # 0-100, higher is better balanced
    space_efficiency_score: float = 0.0  # 0-100, higher is better packed
    fuel_efficiency_score: float = 0.0  # 0-100, combined score

    def add_placement(self, placement: VehiclePlacement) -> None:
        """Add a vehicle placement to the plan."""
        self.placements.append(placement)

    @property
    def total_vehicles(self) -> int:
        """Total number of vehicles in the plan."""
        return len(self.placements)


class LoadingOptimizer:
    """
    Optimizes vehicle loading for ferry departures.

    Goals:
    - Maximize space utilization
    - Balance weight distribution (for fuel efficiency and stability)
    - Minimize loading time
    - Ensure safety constraints are met
    """

    def __init__(self, weight_balance_priority: float = 0.4, speed_priority: float = 0.3):
        """
        Initialize optimizer.

        Args:
            weight_balance_priority: Priority for weight balancing (0-1)
            speed_priority: Priority for loading speed (0-1)
        """
        self.weight_balance_priority = weight_balance_priority
        self.speed_priority = speed_priority
        self.space_priority = 1.0 - weight_balance_priority - speed_priority

    def optimize(
        self,
        vehicles: list[Vehicle],
        ferry: Ferry,
        departure_id: str,
    ) -> LoadingPlan:
        """
        Create an optimized loading plan for the given vehicles.

        Args:
            vehicles: List of vehicles to load
            ferry: Ferry vessel with deck configurations
            departure_id: Associated departure ID

        Returns:
            Optimized LoadingPlan
        """
        # Reset ferry decks
        ferry.reset_all_decks()

        plan = LoadingPlan(departure_id=departure_id)

        # Sort vehicles by priority (heavy vehicles first for bottom-heavy stability)
        sorted_vehicles = self._sort_vehicles_for_loading(vehicles)

        # Track deck usage for balancing
        deck_weights: dict[str, float] = {deck.id: 0.0 for deck in ferry.decks}
        deck_positions: dict[str, dict[int, float]] = {
            deck.id: {lane: 0.0 for lane in range(deck.num_lanes)}
            for deck in ferry.decks
        }

        for vehicle in sorted_vehicles:
            placement = self._find_optimal_placement(
                vehicle, ferry, deck_weights, deck_positions
            )
            if placement:
                plan.add_placement(placement)
                deck_weights[placement.deck_id] += vehicle.weight_tons
                deck_positions[placement.deck_id][placement.lane] += vehicle.lane_meters

        # Calculate plan metrics
        plan.weight_distribution_score = self._calculate_weight_balance_score(ferry)
        plan.space_efficiency_score = self._calculate_space_efficiency_score(ferry)
        plan.fuel_efficiency_score = (
            plan.weight_distribution_score * 0.6 + plan.space_efficiency_score * 0.4
        )
        plan.estimated_loading_time_minutes = self._estimate_loading_time(plan)

        return plan

    def _sort_vehicles_for_loading(self, vehicles: list[Vehicle]) -> list[Vehicle]:
        """
        Sort vehicles for optimal loading order.

        Priority:
        1. Heavy trucks (lower decks, loaded first)
        2. Buses
        3. Regular trucks
        4. Cars with caravans
        5. Cars
        6. Motorcycles/Bicycles
        """
        priority_order = {
            VehicleType.TRUCK_LARGE: 1,
            VehicleType.BUS: 2,
            VehicleType.TRUCK_SMALL: 3,
            VehicleType.CARAVAN: 4,
            VehicleType.CAR: 5,
            VehicleType.MOTORCYCLE: 6,
            VehicleType.BICYCLE: 7,
            VehicleType.PEDESTRIAN: 8,
        }

        return sorted(
            vehicles,
            key=lambda v: (priority_order.get(v.vehicle_type, 99), -v.weight_tons)
        )

    def _find_optimal_placement(
        self,
        vehicle: Vehicle,
        ferry: Ferry,
        deck_weights: dict[str, float],
        deck_positions: dict[str, dict[int, float]],
    ) -> Optional[VehiclePlacement]:
        """Find the best placement for a vehicle."""
        specs = vehicle.specs
        best_placement = None
        best_score = -float('inf')

        # Determine suitable deck types based on vehicle
        suitable_deck_types = self._get_suitable_deck_types(vehicle)

        for deck in ferry.decks:
            if deck.deck_type not in suitable_deck_types:
                continue

            if not deck.can_fit_vehicle(
                specs.lane_meters, specs.weight_tons, specs.height_meters
            ):
                continue

            # Find best lane on this deck
            for lane in range(deck.num_lanes):
                current_position = deck_positions[deck.id][lane]
                available_length = (deck.total_lane_meters / deck.num_lanes) - current_position

                if available_length >= specs.lane_meters:
                    score = self._calculate_placement_score(
                        deck, lane, current_position, vehicle, deck_weights
                    )
                    if score > best_score:
                        best_score = score
                        best_placement = VehiclePlacement(
                            vehicle_id=vehicle.id,
                            deck_id=deck.id,
                            lane=lane,
                            position_meters=current_position,
                            vehicle_type=vehicle.vehicle_type,
                        )

        # Apply placement to ferry if found
        if best_placement:
            deck = ferry.get_deck(best_placement.deck_id)
            if deck:
                deck.load_vehicle(specs.lane_meters, specs.weight_tons)

        return best_placement

    def _get_suitable_deck_types(self, vehicle: Vehicle) -> list[DeckType]:
        """Determine which deck types are suitable for a vehicle."""
        specs = vehicle.specs

        if vehicle.vehicle_type in (VehicleType.TRUCK_LARGE, VehicleType.BUS):
            # Large vehicles need main or lower decks
            return [DeckType.MAIN, DeckType.LOWER]

        if vehicle.vehicle_type == VehicleType.TRUCK_SMALL:
            return [DeckType.MAIN, DeckType.LOWER]

        if specs.height_meters <= 2.0:
            # Low vehicles can use all decks
            return [DeckType.MAIN, DeckType.UPPER, DeckType.LOWER, DeckType.MEZZANINE]

        if specs.height_meters <= 2.5:
            return [DeckType.MAIN, DeckType.UPPER, DeckType.LOWER]

        return [DeckType.MAIN, DeckType.LOWER]

    def _calculate_placement_score(
        self,
        deck: FerryDeck,
        lane: int,
        position: float,
        vehicle: Vehicle,
        deck_weights: dict[str, float],
    ) -> float:
        """
        Calculate a score for placing a vehicle at a specific location.

        Higher score = better placement.
        """
        score = 0.0

        # Favor lower decks for heavy vehicles (stability)
        if vehicle.vehicle_type in (VehicleType.TRUCK_LARGE, VehicleType.BUS):
            if deck.deck_type == DeckType.LOWER:
                score += 20
            elif deck.deck_type == DeckType.MAIN:
                score += 10

        # Balance weight across decks
        current_deck_weight = deck_weights[deck.id]
        avg_weight = np.mean(list(deck_weights.values())) if deck_weights else 0
        weight_deviation = abs(current_deck_weight - avg_weight)
        score -= weight_deviation * 0.5  # Penalize unbalanced loading

        # Prefer filling lanes completely (space efficiency)
        lane_fill_ratio = position / (deck.total_lane_meters / deck.num_lanes)
        score += lane_fill_ratio * 5  # Bonus for using partially filled lanes

        # Prefer center lanes for heavy vehicles (roll stability)
        if vehicle.weight_tons > 5:
            center_lane = deck.num_lanes / 2
            distance_from_center = abs(lane - center_lane)
            score -= distance_from_center * 2

        return score

    def _calculate_weight_balance_score(self, ferry: Ferry) -> float:
        """Calculate how well-balanced the weight distribution is."""
        if not ferry.decks:
            return 100.0

        deck_weights = [deck.current_weight_tons for deck in ferry.decks]
        if not any(deck_weights):
            return 100.0

        # Calculate coefficient of variation (lower = more balanced)
        mean_weight = np.mean(deck_weights)
        std_weight = np.std(deck_weights)

        if mean_weight == 0:
            return 100.0

        cv = std_weight / mean_weight
        # Convert to 0-100 score (0 CV = 100 score, 1 CV = 0 score)
        score = max(0, 100 * (1 - cv))

        # Bonus for bottom-heavy loading
        lower_deck_weight = sum(
            d.current_weight_tons for d in ferry.decks
            if d.deck_type in (DeckType.LOWER, DeckType.MAIN)
        )
        upper_deck_weight = sum(
            d.current_weight_tons for d in ferry.decks
            if d.deck_type in (DeckType.UPPER, DeckType.MEZZANINE)
        )

        if lower_deck_weight >= upper_deck_weight:
            score = min(100, score + 10)

        return score

    def _calculate_space_efficiency_score(self, ferry: Ferry) -> float:
        """Calculate how efficiently space is utilized."""
        if ferry.total_lane_meters == 0:
            return 0.0

        utilization = ferry.utilization_percent
        return min(100, utilization)

    def _estimate_loading_time(self, plan: LoadingPlan) -> int:
        """Estimate loading time in minutes based on the plan."""
        if not plan.placements:
            return 0

        # Base time per vehicle type (minutes)
        time_per_type = {
            VehicleType.CAR: 0.5,
            VehicleType.MOTORCYCLE: 0.3,
            VehicleType.TRUCK_SMALL: 1.5,
            VehicleType.TRUCK_LARGE: 2.5,
            VehicleType.BUS: 2.0,
            VehicleType.CARAVAN: 1.0,
            VehicleType.BICYCLE: 0.2,
            VehicleType.PEDESTRIAN: 0.1,
        }

        total_time = sum(
            time_per_type.get(p.vehicle_type, 0.5)
            for p in plan.placements
        )

        # Add setup time
        total_time += 5  # Base setup

        return int(np.ceil(total_time))


class LoadingSimulator:
    """Simulates the loading process for analysis."""

    def simulate_loading(
        self,
        plan: LoadingPlan,
        ferry: Ferry,
    ) -> dict[str, float]:
        """
        Simulate the loading process and return metrics.

        Returns:
            Dictionary with simulation metrics
        """
        # Calculate theoretical fuel savings from optimized loading
        base_fuel_per_voyage = ferry.fuel_consumption_liters_per_hour * 2  # Assume 2hr voyage

        # Weight distribution affects fuel consumption
        # Better balance = lower consumption (up to 5% savings)
        weight_bonus = (plan.weight_distribution_score / 100) * 0.05

        # Space efficiency affects fuel per passenger-km
        space_bonus = (plan.space_efficiency_score / 100) * 0.02

        optimized_fuel = base_fuel_per_voyage * (1 - weight_bonus - space_bonus)
        fuel_savings = base_fuel_per_voyage - optimized_fuel

        return {
            "base_fuel_liters": base_fuel_per_voyage,
            "optimized_fuel_liters": optimized_fuel,
            "fuel_savings_liters": fuel_savings,
            "fuel_savings_percent": (fuel_savings / base_fuel_per_voyage) * 100,
            "loading_time_minutes": plan.estimated_loading_time_minutes,
            "vehicles_loaded": plan.total_vehicles,
        }
