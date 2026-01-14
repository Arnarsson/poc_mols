"""Vercel serverless API endpoint - Lightweight version."""

from datetime import datetime, timedelta
from typing import Optional
import math
import random

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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

# Vehicle type configurations
VEHICLE_TYPES = {
    "car": {"base_price": 450, "lane_meters": 5.0, "weight_tons": 1.5},
    "motorcycle": {"base_price": 200, "lane_meters": 2.5, "weight_tons": 0.3},
    "truck_small": {"base_price": 1200, "lane_meters": 9.0, "weight_tons": 7.0},
    "truck_large": {"base_price": 2500, "lane_meters": 18.0, "weight_tons": 25.0},
    "bus": {"base_price": 3000, "lane_meters": 13.0, "weight_tons": 15.0},
    "caravan": {"base_price": 800, "lane_meters": 11.0, "weight_tons": 3.5},
    "bicycle": {"base_price": 50, "lane_meters": 1.0, "weight_tons": 0.02},
    "pedestrian": {"base_price": 150, "lane_meters": 0.0, "weight_tons": 0.08},
}

# Simulated departures storage
_departures: dict = {}


def _generate_departures():
    """Generate sample departures for the next 7 days."""
    global _departures
    if _departures:
        return

    hours = [6, 8, 10, 12, 15, 17, 19, 22]
    now = datetime.now()

    for day in range(7):
        date = now + timedelta(days=day)
        for hour in hours:
            scheduled = date.replace(hour=hour, minute=0, second=0, microsecond=0)
            dep_id = f"dep_{scheduled.strftime('%Y%m%d_%H%M')}"

            # Simulate varying utilization
            base_util = 0.3 + random.random() * 0.5
            if scheduled.weekday() >= 5:  # Weekend
                base_util += 0.15
            if hour in [8, 17, 18]:  # Peak hours
                base_util += 0.1

            _departures[dep_id] = {
                "id": dep_id,
                "route": "Odden - Aarhus",
                "scheduled_time": scheduled,
                "total_capacity": 2200,
                "utilization": min(0.95, base_util),
                "vehicle_count": int(base_util * 150),
            }


def _predict_demand(departure: dict) -> dict:
    """Rule-based demand prediction."""
    dt = departure["scheduled_time"]

    # Base demand
    base = 120

    # Day of week factor
    dow_factors = [0.7, 0.65, 0.7, 0.8, 1.2, 1.4, 1.3]
    base *= dow_factors[dt.weekday()]

    # Hour factor
    if 6 <= dt.hour <= 9:
        base *= 1.2
    elif 16 <= dt.hour <= 19:
        base *= 1.3
    elif dt.hour > 21 or dt.hour < 6:
        base *= 0.5

    # Month factor (seasonality)
    month_factors = [0.6, 0.6, 0.7, 0.8, 0.9, 1.2, 1.5, 1.4, 0.9, 0.7, 0.6, 0.8]
    base *= month_factors[dt.month - 1]

    predicted = int(base)
    std = int(base * 0.15)

    return {
        "predicted": predicted,
        "low": max(0, predicted - 2 * std),
        "high": predicted + 2 * std,
        "confidence": 0.85,
    }


def _calculate_price(departure: dict, vehicle_type: str) -> dict:
    """Dynamic pricing calculation."""
    config = VEHICLE_TYPES.get(vehicle_type, VEHICLE_TYPES["car"])
    base_price = config["base_price"]

    utilization = departure["utilization"]
    hours_until = max(0, (departure["scheduled_time"] - datetime.now()).total_seconds() / 3600)

    # Capacity multiplier
    if utilization >= 0.95:
        cap_mult = 1.8
    elif utilization >= 0.85:
        cap_mult = 1.0 + (utilization - 0.85) * 4
    elif utilization >= 0.70:
        cap_mult = 1.0 + (utilization - 0.70) * 1.5
    elif utilization >= 0.50:
        cap_mult = 1.0
    else:
        cap_mult = 0.7 + utilization * 0.6

    # Time multiplier
    if hours_until <= 2:
        time_mult = 1.3
    elif hours_until <= 6:
        time_mult = 1.15
    elif hours_until <= 24:
        time_mult = 1.0
    elif hours_until <= 72:
        time_mult = 0.95
    else:
        time_mult = 0.85

    # Weekend multiplier
    dt = departure["scheduled_time"]
    weekend_mult = 1.15 if dt.weekday() >= 5 else 1.0

    total_mult = cap_mult * time_mult * weekend_mult
    total_mult = max(0.5, min(2.5, total_mult))  # Bounds

    return {
        "base_price": base_price,
        "multiplier": round(total_mult, 2),
        "final_price": round(base_price * total_mult, 2),
        "confidence": 0.85,
    }


# Pydantic models
class PriceRequest(BaseModel):
    departure_id: str
    vehicle_type: str = "car"


class BookingRequest(BaseModel):
    departure_id: str
    vehicle_type: str = "car"


@app.get("/")
def root():
    """API root endpoint."""
    return {
        "name": "Molslinjen Dynamic Pricing API",
        "version": "0.1.0",
        "status": "operational",
        "description": "AI-driven ferry pricing system POC",
        "endpoints": {
            "departures": "GET /api/departures",
            "price": "POST /api/price",
            "forecast": "GET /api/forecast/{departure_id}",
            "book": "POST /api/book",
            "metrics": "GET /api/metrics",
            "health": "GET /api/health",
        },
        "expected_impact": {
            "fuel_reduction": "3%",
            "delay_reduction": "3.5 percentage points",
            "capacity_increase": "6%",
            "annual_revenue_dkk": "22,000,000",
            "annual_fuel_savings_dkk": "10,000,000-12,000,000",
        },
    }


@app.get("/api/departures")
def get_departures(days: int = 7):
    """Get upcoming departures."""
    _generate_departures()

    now = datetime.now()
    cutoff = now + timedelta(days=min(days, 14))

    results = []
    for dep in _departures.values():
        if now <= dep["scheduled_time"] <= cutoff:
            pricing = _calculate_price(dep, "car")
            results.append({
                "departure_id": dep["id"],
                "route": dep["route"],
                "scheduled_time": dep["scheduled_time"].isoformat(),
                "capacity_utilization": round(dep["utilization"] * 100, 1),
                "available_lane_meters": round(dep["total_capacity"] * (1 - dep["utilization"]), 0),
                "vehicle_count": dep["vehicle_count"],
                "price_multiplier": pricing["multiplier"],
            })

    return sorted(results, key=lambda x: x["scheduled_time"])


@app.post("/api/price")
def get_price(request: PriceRequest):
    """Get dynamic price for a vehicle."""
    _generate_departures()

    if request.vehicle_type not in VEHICLE_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid vehicle type. Valid: {list(VEHICLE_TYPES.keys())}")

    dep = _departures.get(request.departure_id)
    if not dep:
        raise HTTPException(status_code=404, detail=f"Departure {request.departure_id} not found")

    pricing = _calculate_price(dep, request.vehicle_type)

    # Calculate all vehicle prices
    all_prices = {}
    for vtype in VEHICLE_TYPES:
        p = _calculate_price(dep, vtype)
        all_prices[vtype] = p["final_price"]

    return {
        "departure_id": request.departure_id,
        "vehicle_type": request.vehicle_type,
        "base_price_dkk": pricing["base_price"],
        "recommended_price_dkk": pricing["final_price"],
        "price_multiplier": pricing["multiplier"],
        "confidence": pricing["confidence"],
        "all_vehicle_prices": all_prices,
        "reasoning": f"Capacity: {dep['utilization']*100:.0f}%, Time factor applied",
    }


@app.get("/api/forecast/{departure_id}")
def get_forecast(departure_id: str):
    """Get demand forecast for a departure."""
    _generate_departures()

    dep = _departures.get(departure_id)
    if not dep:
        raise HTTPException(status_code=404, detail=f"Departure {departure_id} not found")

    prediction = _predict_demand(dep)

    # Estimate vehicle mix
    total = prediction["predicted"]
    vehicle_mix = {
        "car": int(total * 0.70),
        "motorcycle": int(total * 0.05),
        "truck_small": int(total * 0.08),
        "truck_large": int(total * 0.05),
        "bus": int(total * 0.02),
        "caravan": int(total * 0.05),
        "bicycle": int(total * 0.03),
        "pedestrian": int(total * 0.02),
    }

    return {
        "departure_id": departure_id,
        "predicted_vehicles": prediction["predicted"],
        "confidence_interval": [prediction["low"], prediction["high"]],
        "confidence": prediction["confidence"],
        "vehicle_mix": vehicle_mix,
        "model": "rule-based-v1",
    }


@app.post("/api/book")
def book_vehicle(request: BookingRequest):
    """Book a vehicle on a departure."""
    _generate_departures()

    if request.vehicle_type not in VEHICLE_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid vehicle type")

    dep = _departures.get(request.departure_id)
    if not dep:
        raise HTTPException(status_code=404, detail=f"Departure not found")

    if dep["utilization"] >= 0.98:
        raise HTTPException(status_code=400, detail="No capacity available")

    pricing = _calculate_price(dep, request.vehicle_type)

    # Update simulated utilization
    vehicle_config = VEHICLE_TYPES[request.vehicle_type]
    dep["utilization"] += vehicle_config["lane_meters"] / dep["total_capacity"]
    dep["vehicle_count"] += 1

    booking_id = f"BK{datetime.now().strftime('%Y%m%d%H%M%S')}{random.randint(1000,9999)}"

    return {
        "success": True,
        "booking_id": booking_id,
        "departure_id": request.departure_id,
        "vehicle_type": request.vehicle_type,
        "price_dkk": pricing["final_price"],
        "message": "Booking confirmed",
    }


@app.get("/api/metrics")
def get_metrics():
    """Get system performance metrics."""
    _generate_departures()

    total_deps = len(_departures)
    avg_util = sum(d["utilization"] for d in _departures.values()) / max(1, total_deps)

    return {
        "total_departures": total_deps,
        "avg_capacity_utilization": round(avg_util * 100, 1),
        "prediction_accuracy": 85.0,
        "fuel_savings_percent": 3.0,
        "delay_reduction_pp": 3.5,
        "capacity_improvement_percent": 6.0,
        "annual_revenue_impact_dkk": 22_000_000,
        "annual_fuel_savings_dkk": 11_000_000,
        "model_version": "rule-based-v1",
    }


@app.get("/api/health")
def health():
    """Health check."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "0.1.0",
    }
