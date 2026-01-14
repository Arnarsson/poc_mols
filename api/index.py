"""Vercel serverless API endpoint."""

from datetime import datetime, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from molslinjen.api.service import FerryPricingService, BookingRequest
from molslinjen.models.vehicle import VehicleType

app = FastAPI(
    title="Molslinjen Dynamic Pricing API",
    description="AI-driven vehicle forecasting and dynamic pricing for ferry operations",
    version="0.1.0",
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize service (lazy loading)
_service: Optional[FerryPricingService] = None


def get_service() -> FerryPricingService:
    """Get or initialize the pricing service."""
    global _service
    if _service is None:
        _service = FerryPricingService()
        _service.initialize(training_days=90)  # Reduced for faster cold starts
    return _service


class PriceRequest(BaseModel):
    """Request for price quote."""
    departure_id: str
    vehicle_type: str = "car"


class PriceResponse(BaseModel):
    """Price quote response."""
    departure_id: str
    vehicle_type: str
    base_price_dkk: float
    recommended_price_dkk: float
    price_multiplier: float
    confidence: float


class DepartureResponse(BaseModel):
    """Departure information response."""
    departure_id: str
    route_name: str
    scheduled_time: str
    capacity_utilization: float
    available_lane_meters: float
    vehicle_count: int
    price_multiplier: float


class ForecastResponse(BaseModel):
    """Demand forecast response."""
    departure_id: str
    predicted_vehicles: int
    confidence_interval: tuple[int, int]
    confidence: float
    vehicle_mix: dict[str, int]


@app.get("/")
def root():
    """API root endpoint."""
    return {
        "name": "Molslinjen Dynamic Pricing API",
        "version": "0.1.0",
        "status": "operational",
        "endpoints": {
            "departures": "/api/departures",
            "price": "/api/price",
            "forecast": "/api/forecast/{departure_id}",
            "book": "/api/book",
            "metrics": "/api/metrics",
        },
    }


@app.get("/api/departures")
def get_departures(days_ahead: int = 7):
    """Get upcoming departures."""
    service = get_service()
    departures = service.get_all_departures(
        start_time=datetime.now(),
        end_time=datetime.now() + timedelta(days=days_ahead),
    )
    return [
        DepartureResponse(
            departure_id=d.departure_id,
            route_name=d.route_name,
            scheduled_time=d.scheduled_time.isoformat(),
            capacity_utilization=d.capacity_utilization,
            available_lane_meters=d.available_lane_meters,
            vehicle_count=d.vehicle_count,
            price_multiplier=d.price_multiplier,
        )
        for d in departures[:50]  # Limit results
    ]


@app.post("/api/price")
def get_price(request: PriceRequest):
    """Get dynamic price for a vehicle on a departure."""
    service = get_service()

    try:
        vehicle_type = VehicleType(request.vehicle_type)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid vehicle type: {request.vehicle_type}")

    try:
        recommendation = service.get_price_for_departure(
            request.departure_id,
            vehicle_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return PriceResponse(
        departure_id=request.departure_id,
        vehicle_type=request.vehicle_type,
        base_price_dkk=recommendation.base_price_dkk,
        recommended_price_dkk=recommendation.recommended_price_dkk,
        price_multiplier=recommendation.recommended_multiplier,
        confidence=recommendation.confidence,
    )


@app.get("/api/forecast/{departure_id}")
def get_forecast(departure_id: str):
    """Get demand forecast for a departure."""
    service = get_service()

    prediction = service.predict_demand(departure_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail=f"Departure {departure_id} not found")

    return ForecastResponse(
        departure_id=departure_id,
        predicted_vehicles=prediction.predicted_total_vehicles,
        confidence_interval=(
            prediction.confidence_interval_low,
            prediction.confidence_interval_high,
        ),
        confidence=prediction.prediction_confidence,
        vehicle_mix={
            vtype.value: count
            for vtype, count in prediction.predicted_by_type.items()
        },
    )


@app.post("/api/book")
def book_vehicle(request: BookingRequest):
    """Book a vehicle on a departure."""
    service = get_service()

    response = service.book_vehicle(request)

    if not response.success:
        raise HTTPException(status_code=400, detail=response.message)

    return {
        "success": True,
        "booking_id": response.booking_id,
        "departure_id": response.departure_id,
        "vehicle_type": response.vehicle_type.value,
        "price_dkk": response.price_dkk,
        "message": response.message,
    }


@app.get("/api/metrics")
def get_metrics():
    """Get system metrics."""
    service = get_service()
    metrics = service.get_system_metrics()

    return {
        "total_departures": metrics.total_departures,
        "avg_capacity_utilization": metrics.avg_capacity_utilization,
        "total_revenue_dkk": metrics.total_revenue_dkk,
        "avg_prediction_accuracy": metrics.avg_prediction_accuracy,
        "fuel_savings_percent": metrics.fuel_savings_percent,
    }


@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}
