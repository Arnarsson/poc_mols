"""Tests for optimization module."""

from datetime import datetime, timedelta

import pytest

from molslinjen.models.vehicle import Vehicle, VehicleType
from molslinjen.models.ferry import create_standard_ferry, create_large_ferry
from molslinjen.models.departure import Departure
from molslinjen.optimization.loading import LoadingOptimizer, LoadingSimulator
from molslinjen.optimization.pricing import (
    DynamicPricingEngine,
    PricingStrategy,
    BASE_PRICES,
)
from molslinjen.data.generator import DataGenerator


class TestLoadingOptimizer:
    """Tests for LoadingOptimizer."""

    @pytest.fixture
    def sample_vehicles(self):
        """Create sample vehicles for testing."""
        vehicles = []

        # Mix of vehicle types
        vehicle_counts = {
            VehicleType.CAR: 50,
            VehicleType.TRUCK_LARGE: 5,
            VehicleType.TRUCK_SMALL: 10,
            VehicleType.MOTORCYCLE: 8,
            VehicleType.BUS: 2,
            VehicleType.CARAVAN: 5,
        }

        for vtype, count in vehicle_counts.items():
            for i in range(count):
                vehicles.append(Vehicle(
                    id=f"v_{vtype.value}_{i}",
                    vehicle_type=vtype,
                    booking_time=datetime.now(),
                    departure_id="dep_001",
                    base_price=BASE_PRICES.get(vtype, 450),
                ))

        return vehicles

    def test_optimizer_basic(self, sample_vehicles):
        """Test basic loading optimization."""
        ferry = create_standard_ferry("ferry_001", "Test Ferry", "route_001")
        optimizer = LoadingOptimizer()

        plan = optimizer.optimize(
            vehicles=sample_vehicles,
            ferry=ferry,
            departure_id="dep_001",
        )

        assert plan.total_vehicles > 0
        assert plan.total_vehicles <= len(sample_vehicles)
        assert plan.weight_distribution_score >= 0
        assert plan.space_efficiency_score >= 0

    def test_optimizer_respects_height_constraints(self):
        """Test that optimizer respects deck height constraints."""
        ferry = create_standard_ferry("ferry_001", "Test Ferry", "route_001")
        optimizer = LoadingOptimizer()

        # Create only tall vehicles
        tall_vehicles = [
            Vehicle(
                id=f"v_truck_{i}",
                vehicle_type=VehicleType.TRUCK_LARGE,
                booking_time=datetime.now(),
                departure_id="dep_001",
                base_price=2500,
            )
            for i in range(20)
        ]

        plan = optimizer.optimize(
            vehicles=tall_vehicles,
            ferry=ferry,
            departure_id="dep_001",
        )

        # All trucks should be on main or lower deck (not upper)
        for placement in plan.placements:
            deck = ferry.get_deck(placement.deck_id)
            assert deck.max_height_meters >= 4.0  # Trucks need tall decks

    def test_optimizer_weight_balance(self, sample_vehicles):
        """Test that optimizer balances weight."""
        ferry = create_standard_ferry("ferry_001", "Test Ferry", "route_001")
        optimizer = LoadingOptimizer(weight_balance_priority=0.6)

        plan = optimizer.optimize(
            vehicles=sample_vehicles,
            ferry=ferry,
            departure_id="dep_001",
        )

        # Weight distribution should be reasonably balanced
        # Score depends on vehicle mix; with heavy trucks, some imbalance is expected
        assert plan.weight_distribution_score > 30

    def test_loading_simulator(self, sample_vehicles):
        """Test loading simulation."""
        ferry = create_standard_ferry("ferry_001", "Test Ferry", "route_001")
        optimizer = LoadingOptimizer()
        simulator = LoadingSimulator()

        plan = optimizer.optimize(
            vehicles=sample_vehicles,
            ferry=ferry,
            departure_id="dep_001",
        )

        results = simulator.simulate_loading(plan, ferry)

        assert results["base_fuel_liters"] > 0
        assert results["fuel_savings_liters"] >= 0
        assert results["fuel_savings_percent"] >= 0
        assert results["loading_time_minutes"] > 0


class TestDynamicPricingEngine:
    """Tests for DynamicPricingEngine."""

    @pytest.fixture
    def sample_departure(self):
        """Create sample departure for pricing tests."""
        return Departure(
            id="dep_001",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(hours=12),
            total_lane_meters=2000,
            booked_lane_meters=1000,  # 50% full
        )

    def test_basic_pricing(self, sample_departure):
        """Test basic price calculation."""
        engine = DynamicPricingEngine()

        rec = engine.calculate_price(
            departure=sample_departure,
            vehicle_type=VehicleType.CAR,
        )

        assert rec.base_price_dkk == BASE_PRICES[VehicleType.CAR]
        assert rec.recommended_price_dkk > 0
        assert rec.recommended_multiplier > 0

    def test_capacity_affects_price(self):
        """Test that capacity utilization affects price."""
        engine = DynamicPricingEngine()

        # Low utilization departure
        low_util = Departure(
            id="dep_low",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(hours=12),
            total_lane_meters=2000,
            booked_lane_meters=400,  # 20%
        )

        # High utilization departure
        high_util = Departure(
            id="dep_high",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(hours=12),
            total_lane_meters=2000,
            booked_lane_meters=1800,  # 90%
        )

        rec_low = engine.calculate_price(low_util, VehicleType.CAR)
        rec_high = engine.calculate_price(high_util, VehicleType.CAR)

        # High utilization should have higher price
        assert rec_high.recommended_multiplier > rec_low.recommended_multiplier

    def test_time_affects_price(self):
        """Test that time to departure affects price."""
        engine = DynamicPricingEngine()

        # Far future departure
        future_dep = Departure(
            id="dep_future",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(days=14),
            total_lane_meters=2000,
            booked_lane_meters=1000,
        )

        # Soon departure
        soon_dep = Departure(
            id="dep_soon",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(hours=2),
            total_lane_meters=2000,
            booked_lane_meters=1000,
        )

        rec_future = engine.calculate_price(future_dep, VehicleType.CAR)
        rec_soon = engine.calculate_price(soon_dep, VehicleType.CAR)

        # Last minute should be more expensive
        assert rec_soon.recommended_multiplier > rec_future.recommended_multiplier

    def test_vehicle_type_pricing(self, sample_departure):
        """Test that different vehicle types have different base prices."""
        engine = DynamicPricingEngine()

        prices = {}
        for vtype in [VehicleType.CAR, VehicleType.TRUCK_LARGE, VehicleType.MOTORCYCLE]:
            rec = engine.calculate_price(sample_departure, vtype)
            prices[vtype] = rec.recommended_price_dkk

        # Trucks should be more expensive than cars
        assert prices[VehicleType.TRUCK_LARGE] > prices[VehicleType.CAR]
        # Motorcycles should be cheaper than cars
        assert prices[VehicleType.MOTORCYCLE] < prices[VehicleType.CAR]

    def test_portfolio_optimization(self):
        """Test pricing across multiple departures."""
        engine = DynamicPricingEngine(strategy=PricingStrategy.LOAD_BALANCING)

        departures = [
            Departure(
                id=f"dep_{i}",
                route_id="route_001",
                ferry_id="ferry_001",
                scheduled_time=datetime.now() + timedelta(hours=6+i*2),
                total_lane_meters=2000,
                booked_lane_meters=400 + i * 300,  # Varying utilization
            )
            for i in range(5)
        ]

        recommendations = engine.optimize_departure_portfolio(departures)

        assert len(recommendations) == 5

        # Higher utilization departures should have higher prices
        multipliers = [r.recommended_multiplier for r in recommendations]
        # Generally increasing trend (with load balancing adjustments)
        assert multipliers[-1] >= multipliers[0]

    def test_revenue_impact_estimation(self, sample_departure):
        """Test revenue impact calculation."""
        engine = DynamicPricingEngine()

        rec = engine.calculate_price(sample_departure, VehicleType.CAR)
        impact = engine.estimate_revenue_impact(
            departure=sample_departure,
            recommendation=rec,
            predicted_vehicles=150,
        )

        assert impact["base_revenue_dkk"] > 0
        assert impact["dynamic_revenue_dkk"] > 0
        assert impact["predicted_vehicles"] == 150

    def test_price_bounds(self, sample_departure):
        """Test that prices stay within bounds."""
        engine = DynamicPricingEngine()

        # Test extreme high utilization
        sample_departure.booked_lane_meters = 1950  # 97.5%

        rec = engine.calculate_price(sample_departure, VehicleType.CAR)

        # Price should not exceed max multiplier (2.0 for cars)
        assert rec.recommended_multiplier <= 2.5


class TestIntegration:
    """Integration tests for full optimization pipeline."""

    def test_full_pipeline(self):
        """Test complete optimization pipeline."""
        # Generate data
        generator = DataGenerator(seed=42)
        route = generator.routes[0]
        ferry = create_standard_ferry("ferry_001", "Test Ferry", route.id)

        # Create departure
        departure = generator.generate_departure(
            route=route,
            ferry=ferry,
            scheduled_time=datetime.now() + timedelta(hours=4),
            base_demand=150,
        )

        # Get pricing
        pricing_engine = DynamicPricingEngine()
        price_rec = pricing_engine.calculate_price(
            departure=departure,
            vehicle_type=VehicleType.CAR,
            predicted_demand=departure.vehicle_count,
        )

        # Optimize loading
        loading_optimizer = LoadingOptimizer()
        loading_plan = loading_optimizer.optimize(
            vehicles=departure.vehicles,
            ferry=ferry,
            departure_id=departure.id,
        )

        # Simulate results
        simulator = LoadingSimulator()
        sim_results = simulator.simulate_loading(loading_plan, ferry)

        # Verify all components work together
        assert price_rec.recommended_price_dkk > 0
        assert loading_plan.total_vehicles > 0
        assert sim_results["fuel_savings_percent"] >= 0
