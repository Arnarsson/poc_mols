"""Tests for data models."""

from datetime import datetime, timedelta

import pytest

from molslinjen.models.vehicle import Vehicle, VehicleType, VehicleCount, VEHICLE_SPECS
from molslinjen.models.ferry import Ferry, FerryDeck, DeckType, create_standard_ferry
from molslinjen.models.departure import Departure, DepartureStatus


class TestVehicle:
    """Tests for Vehicle model."""

    def test_vehicle_creation(self):
        """Test basic vehicle creation."""
        vehicle = Vehicle(
            id="v_test_001",
            vehicle_type=VehicleType.CAR,
            booking_time=datetime.now(),
            departure_id="dep_001",
            base_price=450.0,
        )

        assert vehicle.id == "v_test_001"
        assert vehicle.vehicle_type == VehicleType.CAR
        assert vehicle.base_price == 450.0
        assert not vehicle.checked_in
        assert not vehicle.loaded

    def test_vehicle_specs(self):
        """Test vehicle specifications."""
        vehicle = Vehicle(
            id="v_test_002",
            vehicle_type=VehicleType.TRUCK_LARGE,
            booking_time=datetime.now(),
            departure_id="dep_001",
            base_price=2500.0,
        )

        specs = vehicle.specs
        expected = VEHICLE_SPECS[VehicleType.TRUCK_LARGE]

        assert specs.length_meters == expected.length_meters
        assert specs.weight_tons == expected.weight_tons

    def test_vehicle_custom_specs(self):
        """Test vehicle with custom specifications."""
        vehicle = Vehicle(
            id="v_test_003",
            vehicle_type=VehicleType.CAR,
            booking_time=datetime.now(),
            departure_id="dep_001",
            base_price=450.0,
            custom_length=5.5,
            custom_weight=2.0,
        )

        assert vehicle.lane_meters == 5.5
        assert vehicle.weight_tons == 2.0

    def test_vehicle_count_from_vehicles(self):
        """Test VehicleCount aggregation."""
        vehicles = [
            Vehicle(
                id=f"v_{i}",
                vehicle_type=VehicleType.CAR,
                booking_time=datetime.now(),
                departure_id="dep_001",
                base_price=450.0,
            )
            for i in range(5)
        ]

        count = VehicleCount.from_vehicles(VehicleType.CAR, vehicles)

        assert count.count == 5
        assert count.total_lane_meters == 5 * VEHICLE_SPECS[VehicleType.CAR].lane_meters


class TestFerry:
    """Tests for Ferry model."""

    def test_ferry_creation(self):
        """Test ferry creation."""
        ferry = create_standard_ferry("ferry_001", "Test Ferry", "route_001")

        assert ferry.id == "ferry_001"
        assert ferry.name == "Test Ferry"
        assert len(ferry.decks) > 0
        assert ferry.total_lane_meters > 0

    def test_deck_capacity(self):
        """Test deck capacity calculations."""
        deck = FerryDeck(
            id="deck_001",
            name="Main Deck",
            deck_type=DeckType.MAIN,
            total_lane_meters=1000,
            max_height_meters=4.5,
            max_weight_tons=500,
            num_lanes=8,
        )

        assert deck.available_lane_meters == 1000
        assert deck.utilization_percent == 0

        # Load some vehicles
        deck.load_vehicle(200, 50)

        assert deck.used_lane_meters == 200
        assert deck.available_lane_meters == 800
        assert deck.utilization_percent == 20

    def test_deck_can_fit_vehicle(self):
        """Test vehicle fitting check."""
        deck = FerryDeck(
            id="deck_001",
            name="Upper Deck",
            deck_type=DeckType.UPPER,
            total_lane_meters=500,
            max_height_meters=2.0,  # Low ceiling
            max_weight_tons=200,
            num_lanes=4,
        )

        # Car should fit
        assert deck.can_fit_vehicle(5, 1.5, 1.5)

        # Truck too tall
        assert not deck.can_fit_vehicle(10, 7, 3.5)

    def test_ferry_reset(self):
        """Test ferry deck reset."""
        ferry = create_standard_ferry("ferry_001", "Test Ferry", "route_001")

        # Load some vehicles
        for deck in ferry.decks:
            deck.load_vehicle(100, 50)

        assert ferry.used_lane_meters > 0

        # Reset
        ferry.reset_all_decks()

        assert ferry.used_lane_meters == 0


class TestDeparture:
    """Tests for Departure model."""

    def test_departure_creation(self):
        """Test departure creation."""
        departure = Departure(
            id="dep_001",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(hours=4),
            total_lane_meters=2000,
        )

        assert departure.id == "dep_001"
        assert departure.status == DepartureStatus.SCHEDULED
        assert departure.capacity_utilization == 0
        assert departure.is_bookable

    def test_add_vehicle(self):
        """Test adding vehicle to departure."""
        departure = Departure(
            id="dep_001",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(hours=4),
            total_lane_meters=2000,
        )

        vehicle = Vehicle(
            id="v_001",
            vehicle_type=VehicleType.CAR,
            booking_time=datetime.now(),
            departure_id="dep_001",
            base_price=450.0,
        )

        success = departure.add_vehicle(vehicle)

        assert success
        assert departure.vehicle_count == 1
        assert departure.booked_lane_meters > 0

    def test_departure_capacity_limit(self):
        """Test departure capacity limits."""
        departure = Departure(
            id="dep_001",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() + timedelta(hours=4),
            total_lane_meters=10,  # Very small
        )

        # Try to add a truck that won't fit
        truck = Vehicle(
            id="v_001",
            vehicle_type=VehicleType.TRUCK_LARGE,
            booking_time=datetime.now(),
            departure_id="dep_001",
            base_price=2500.0,
        )

        success = departure.add_vehicle(truck)

        assert not success
        assert departure.vehicle_count == 0

    def test_departure_not_bookable_when_departed(self):
        """Test that departed departures are not bookable."""
        departure = Departure(
            id="dep_001",
            route_id="route_001",
            ferry_id="ferry_001",
            scheduled_time=datetime.now() - timedelta(hours=1),  # Past
            total_lane_meters=2000,
            status=DepartureStatus.DEPARTED,
        )

        assert not departure.is_bookable
