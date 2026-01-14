"""Tests for forecasting module."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from molslinjen.forecasting.features import FeatureEngineer, TemporalFeatures
from molslinjen.forecasting.predictor import VehiclePredictor


class TestTemporalFeatures:
    """Tests for temporal feature extraction."""

    def test_extract_features(self):
        """Test basic feature extraction."""
        dt = datetime(2024, 7, 15, 14, 30)  # Monday in July
        features = TemporalFeatures.from_datetime(dt)

        assert features.hour == 14
        assert features.day_of_week == 0  # Monday
        assert features.month == 7
        assert features.is_weekend is False
        assert features.is_summer_season is True
        assert features.is_morning_peak is False
        assert features.is_evening_peak is False

    def test_weekend_detection(self):
        """Test weekend detection."""
        saturday = datetime(2024, 7, 20, 12, 0)  # Saturday
        features = TemporalFeatures.from_datetime(saturday)

        assert features.is_weekend is True
        assert features.day_of_week == 5

    def test_peak_hours(self):
        """Test peak hour detection."""
        morning_peak = datetime(2024, 7, 15, 8, 0)
        evening_peak = datetime(2024, 7, 15, 17, 0)

        morning_features = TemporalFeatures.from_datetime(morning_peak)
        evening_features = TemporalFeatures.from_datetime(evening_peak)

        assert morning_features.is_morning_peak is True
        assert morning_features.is_evening_peak is False

        assert evening_features.is_morning_peak is False
        assert evening_features.is_evening_peak is True


class TestFeatureEngineer:
    """Tests for FeatureEngineer."""

    def test_extract_temporal_features_dict(self):
        """Test temporal features as dictionary."""
        engineer = FeatureEngineer()
        dt = datetime(2024, 7, 15, 14, 30)

        features = engineer.extract_temporal_features(dt)

        assert "hour" in features
        assert "hour_sin" in features
        assert "hour_cos" in features
        assert "is_weekend" in features
        assert isinstance(features["hour_sin"], float)

    def test_cyclical_encoding(self):
        """Test cyclical encoding of time features."""
        engineer = FeatureEngineer()

        # Test that hour 0 and hour 24 have similar encodings
        features_midnight = engineer.extract_temporal_features(datetime(2024, 1, 1, 0, 0))
        features_noon = engineer.extract_temporal_features(datetime(2024, 1, 1, 12, 0))

        # At midnight, sin should be 0, cos should be 1
        assert abs(features_midnight["hour_sin"]) < 0.01
        assert abs(features_midnight["hour_cos"] - 1) < 0.01

        # At noon, sin should be 0, cos should be -1
        assert abs(features_noon["hour_sin"]) < 0.01
        assert abs(features_noon["hour_cos"] + 1) < 0.01

    def test_lag_features(self):
        """Test lag feature computation."""
        engineer = FeatureEngineer()

        # Create sample data
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        data = pd.DataFrame({
            "scheduled_time": dates,
            "vehicle_count": np.random.randint(100, 200, 50),
        })

        result = engineer.compute_lag_features(data, "vehicle_count", lags=[1, 7])

        assert "vehicle_count_lag_1" in result.columns
        assert "vehicle_count_lag_7" in result.columns

    def test_rolling_features(self):
        """Test rolling feature computation."""
        engineer = FeatureEngineer()

        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        data = pd.DataFrame({
            "scheduled_time": dates,
            "vehicle_count": np.random.randint(100, 200, 50),
        })

        result = engineer.compute_rolling_features(data, "vehicle_count", windows=[7])

        assert "vehicle_count_rolling_mean_7" in result.columns
        assert "vehicle_count_rolling_std_7" in result.columns


class TestVehiclePredictor:
    """Tests for VehiclePredictor."""

    @pytest.fixture
    def sample_training_data(self):
        """Create sample training data."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=200, freq="6H")

        # Create realistic patterns
        base_demand = 150
        data = []

        for dt in dates:
            # Day of week pattern
            dow_factor = [0.7, 0.65, 0.7, 0.8, 1.2, 1.4, 1.3][dt.weekday()]

            # Hour pattern
            hour_factor = 1.0
            if 6 <= dt.hour <= 9:
                hour_factor = 1.2
            elif 16 <= dt.hour <= 19:
                hour_factor = 1.3
            elif dt.hour < 6 or dt.hour > 22:
                hour_factor = 0.5

            # Add noise
            noise = np.random.uniform(0.85, 1.15)

            count = int(base_demand * dow_factor * hour_factor * noise)
            data.append({
                "scheduled_time": dt,
                "vehicle_count": count,
            })

        return pd.DataFrame(data)

    def test_predictor_training(self, sample_training_data):
        """Test model training."""
        predictor = VehiclePredictor()
        metrics = predictor.train(sample_training_data)

        assert predictor.is_trained
        assert "mean_cv_rmse" in metrics
        assert metrics["training_samples"] > 0

    def test_predictor_prediction(self, sample_training_data):
        """Test prediction generation."""
        predictor = VehiclePredictor()
        predictor.train(sample_training_data)

        # Make prediction
        prediction_time = datetime(2024, 3, 15, 10, 0)
        result = predictor.predict(
            departure_time=prediction_time,
            route_id="route_001",
            recent_history=sample_training_data,
        )

        assert result.predicted_total_vehicles > 0
        assert result.confidence_interval_low <= result.predicted_total_vehicles
        assert result.confidence_interval_high >= result.predicted_total_vehicles
        assert 0 < result.prediction_confidence <= 1

    def test_prediction_confidence_intervals(self, sample_training_data):
        """Test that confidence intervals are reasonable."""
        predictor = VehiclePredictor()
        predictor.train(sample_training_data)

        result = predictor.predict(
            departure_time=datetime(2024, 3, 15, 10, 0),
            route_id="route_001",
            recent_history=sample_training_data,
        )

        # Confidence interval should be reasonable width
        interval_width = result.confidence_interval_high - result.confidence_interval_low
        assert interval_width > 0
        assert interval_width < result.predicted_total_vehicles * 2  # Not too wide

    def test_feature_importance(self, sample_training_data):
        """Test feature importance extraction."""
        predictor = VehiclePredictor()
        predictor.train(sample_training_data)

        importance = predictor.get_feature_importance()

        assert len(importance) > 0
        # Top features should have positive importance
        assert list(importance.values())[0] > 0
