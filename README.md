# Molslinjen Dynamic Pricing System

AI-driven vehicle forecasting, loading optimization, and dynamic pricing system for ferry operations.

## Overview

This proof of concept implements the technical architecture described in the Halfspace case study for Molslinjen ferry operations. The system combines:

- **ML-based demand forecasting** - Predicts vehicle arrivals by type for each departure
- **Loading optimization** - Optimizes vehicle placement for weight distribution and fuel efficiency
- **Dynamic pricing** - Real-time yield management to maximize revenue and balance capacity

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    API Service Layer                         │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │ Forecasting │  │    Loading      │  │    Dynamic      │  │
│  │   Engine    │  │  Optimization   │  │    Pricing      │  │
│  └─────────────┘  └─────────────────┘  └─────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                     Data Models                              │
│         (Vehicle, Ferry, Departure, Route)                   │
└─────────────────────────────────────────────────────────────┘
```

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd poc_mols

# Install with pip
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

## Usage

### Run the Demo

```bash
python -m molslinjen.demo
```

### Basic API Usage

```python
from molslinjen.api.service import FerryPricingService, BookingRequest
from molslinjen.models.vehicle import VehicleType

# Initialize and train the system
service = FerryPricingService()
training_metrics = service.initialize(training_days=180)

# Get price for a departure
departures = service.get_all_departures()
price = service.get_price_for_departure(
    departures[0].departure_id,
    VehicleType.CAR
)
print(f"Car price: {price.recommended_price_dkk} DKK")

# Make a booking
booking = service.book_vehicle(BookingRequest(
    departure_id=departures[0].departure_id,
    vehicle_type=VehicleType.CAR
))
print(f"Booking ID: {booking.booking_id}")
```

### Forecasting

```python
from molslinjen.forecasting.predictor import VehiclePredictor
from datetime import datetime

predictor = VehiclePredictor()
predictor.train(historical_data)

prediction = predictor.predict(
    departure_time=datetime(2024, 7, 15, 10, 0),
    route_id="route_odden_aarhus"
)

print(f"Predicted vehicles: {prediction.predicted_total_vehicles}")
print(f"Confidence: {prediction.prediction_confidence:.1%}")
```

### Dynamic Pricing

```python
from molslinjen.optimization.pricing import DynamicPricingEngine

engine = DynamicPricingEngine()
recommendation = engine.calculate_price(
    departure=departure,
    vehicle_type=VehicleType.CAR,
    predicted_demand=150
)

print(f"Recommended price: {recommendation.recommended_price_dkk} DKK")
print(f"Price multiplier: {recommendation.recommended_multiplier:.2f}x")
```

### Loading Optimization

```python
from molslinjen.optimization.loading import LoadingOptimizer

optimizer = LoadingOptimizer()
plan = optimizer.optimize(
    vehicles=departure.vehicles,
    ferry=ferry,
    departure_id=departure.id
)

print(f"Fuel efficiency score: {plan.fuel_efficiency_score:.1f}/100")
print(f"Loading time: {plan.estimated_loading_time_minutes} minutes")
```

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=molslinjen

# Run specific test module
pytest tests/test_forecasting.py
```

## Expected Business Impact

Based on the Molslinjen case study, this system targets:

| Metric | Target Improvement |
|--------|-------------------|
| Fuel Consumption | -3% |
| Departure Delays | -3.5 percentage points |
| Capacity Utilization | +6% |
| Annual Revenue | +DKK 22M |
| Annual Fuel Savings | DKK 10-12M |

**Total Annual Value Creation: DKK 32-34M**

## Technical Components

### Data Models (`molslinjen.models`)

- **Vehicle** - Vehicle types, specifications, and booking info
- **Ferry** - Ferry vessels with deck configurations
- **Departure** - Scheduled departures with capacity tracking
- **Route** - Ferry routes between ports

### Forecasting (`molslinjen.forecasting`)

- **FeatureEngineer** - Temporal features, lags, rolling statistics
- **VehiclePredictor** - Gradient boosting/random forest ensemble

### Optimization (`molslinjen.optimization`)

- **LoadingOptimizer** - Weight distribution and space efficiency
- **DynamicPricingEngine** - Yield management with elasticity modeling

### API Service (`molslinjen.api`)

- **FerryPricingService** - Unified service orchestrating all components

## License

MIT
