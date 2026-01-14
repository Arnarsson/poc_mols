"""Ferry and deck models for capacity management."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DeckType(str, Enum):
    """Types of ferry decks."""

    MAIN = "main"  # Main vehicle deck
    UPPER = "upper"  # Upper deck (height restricted)
    LOWER = "lower"  # Lower deck (may have weight restrictions)
    MEZZANINE = "mezzanine"  # Between decks


class FerryDeck(BaseModel):
    """Represents a vehicle deck on a ferry."""

    id: str = Field(description="Deck identifier")
    name: str
    deck_type: DeckType

    # Capacity constraints
    total_lane_meters: float = Field(ge=0, description="Total lane meters available")
    max_height_meters: float = Field(ge=0, description="Maximum vehicle height")
    max_weight_tons: float = Field(ge=0, description="Maximum total weight capacity")
    num_lanes: int = Field(ge=1, description="Number of parallel lanes")

    # Current state (mutable during operations)
    used_lane_meters: float = Field(default=0, ge=0)
    current_weight_tons: float = Field(default=0, ge=0)

    @property
    def available_lane_meters(self) -> float:
        """Remaining lane meter capacity."""
        return max(0, self.total_lane_meters - self.used_lane_meters)

    @property
    def available_weight_tons(self) -> float:
        """Remaining weight capacity."""
        return max(0, self.max_weight_tons - self.current_weight_tons)

    @property
    def utilization_percent(self) -> float:
        """Current space utilization as percentage."""
        if self.total_lane_meters == 0:
            return 0.0
        return (self.used_lane_meters / self.total_lane_meters) * 100

    def can_fit_vehicle(self, lane_meters: float, weight_tons: float, height_meters: float) -> bool:
        """Check if a vehicle can fit on this deck."""
        return (
            lane_meters <= self.available_lane_meters
            and weight_tons <= self.available_weight_tons
            and height_meters <= self.max_height_meters
        )

    def load_vehicle(self, lane_meters: float, weight_tons: float) -> bool:
        """Attempt to load a vehicle onto this deck."""
        if lane_meters > self.available_lane_meters or weight_tons > self.available_weight_tons:
            return False
        self.used_lane_meters += lane_meters
        self.current_weight_tons += weight_tons
        return True

    def reset(self) -> None:
        """Reset deck to empty state."""
        self.used_lane_meters = 0
        self.current_weight_tons = 0


class Ferry(BaseModel):
    """Represents a ferry vessel with multiple decks."""

    id: str = Field(description="Ferry identifier")
    name: str
    route_id: str = Field(description="Primary route this ferry operates")

    # Vessel specifications
    decks: list[FerryDeck] = Field(default_factory=list)
    max_passengers: int = Field(ge=0)
    max_vehicles: int = Field(ge=0, description="Approximate max vehicle count")
    cruising_speed_knots: float = Field(ge=0)

    # Operational parameters
    fuel_consumption_liters_per_hour: float = Field(ge=0)
    turnaround_time_minutes: int = Field(ge=0, description="Time for loading/unloading")

    @property
    def total_lane_meters(self) -> float:
        """Total lane meters across all decks."""
        return sum(deck.total_lane_meters for deck in self.decks)

    @property
    def used_lane_meters(self) -> float:
        """Currently used lane meters."""
        return sum(deck.used_lane_meters for deck in self.decks)

    @property
    def available_lane_meters(self) -> float:
        """Available lane meters."""
        return sum(deck.available_lane_meters for deck in self.decks)

    @property
    def total_weight_capacity(self) -> float:
        """Total weight capacity in tons."""
        return sum(deck.max_weight_tons for deck in self.decks)

    @property
    def current_weight(self) -> float:
        """Current loaded weight in tons."""
        return sum(deck.current_weight_tons for deck in self.decks)

    @property
    def utilization_percent(self) -> float:
        """Overall space utilization percentage."""
        if self.total_lane_meters == 0:
            return 0.0
        return (self.used_lane_meters / self.total_lane_meters) * 100

    def get_deck(self, deck_id: str) -> Optional[FerryDeck]:
        """Get a deck by ID."""
        for deck in self.decks:
            if deck.id == deck_id:
                return deck
        return None

    def reset_all_decks(self) -> None:
        """Reset all decks to empty state."""
        for deck in self.decks:
            deck.reset()


# Pre-configured ferry templates
def create_standard_ferry(ferry_id: str, name: str, route_id: str) -> Ferry:
    """Create a standard ferry configuration (similar to Molslinjen vessels)."""
    return Ferry(
        id=ferry_id,
        name=name,
        route_id=route_id,
        decks=[
            FerryDeck(
                id=f"{ferry_id}_main",
                name="Main Deck",
                deck_type=DeckType.MAIN,
                total_lane_meters=1200,
                max_height_meters=4.5,
                max_weight_tons=800,
                num_lanes=8,
            ),
            FerryDeck(
                id=f"{ferry_id}_upper",
                name="Upper Deck",
                deck_type=DeckType.UPPER,
                total_lane_meters=600,
                max_height_meters=2.2,  # Cars only
                max_weight_tons=300,
                num_lanes=6,
            ),
            FerryDeck(
                id=f"{ferry_id}_lower",
                name="Lower Deck",
                deck_type=DeckType.LOWER,
                total_lane_meters=400,
                max_height_meters=4.5,
                max_weight_tons=500,
                num_lanes=4,
            ),
        ],
        max_passengers=1000,
        max_vehicles=400,
        cruising_speed_knots=18.5,
        fuel_consumption_liters_per_hour=1500,
        turnaround_time_minutes=45,
    )


def create_large_ferry(ferry_id: str, name: str, route_id: str) -> Ferry:
    """Create a large ferry configuration for high-capacity routes."""
    return Ferry(
        id=ferry_id,
        name=name,
        route_id=route_id,
        decks=[
            FerryDeck(
                id=f"{ferry_id}_main",
                name="Main Deck",
                deck_type=DeckType.MAIN,
                total_lane_meters=1800,
                max_height_meters=4.8,
                max_weight_tons=1200,
                num_lanes=10,
            ),
            FerryDeck(
                id=f"{ferry_id}_upper",
                name="Upper Deck",
                deck_type=DeckType.UPPER,
                total_lane_meters=900,
                max_height_meters=2.4,
                max_weight_tons=450,
                num_lanes=8,
            ),
            FerryDeck(
                id=f"{ferry_id}_mezzanine",
                name="Mezzanine Deck",
                deck_type=DeckType.MEZZANINE,
                total_lane_meters=500,
                max_height_meters=2.0,
                max_weight_tons=200,
                num_lanes=4,
            ),
            FerryDeck(
                id=f"{ferry_id}_lower",
                name="Lower Deck",
                deck_type=DeckType.LOWER,
                total_lane_meters=600,
                max_height_meters=4.8,
                max_weight_tons=800,
                num_lanes=6,
            ),
        ],
        max_passengers=1500,
        max_vehicles=600,
        cruising_speed_knots=20.0,
        fuel_consumption_liters_per_hour=2200,
        turnaround_time_minutes=60,
    )
