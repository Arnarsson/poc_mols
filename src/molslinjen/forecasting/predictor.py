"""Vehicle arrival predictor using ML models."""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from molslinjen.forecasting.features import FeatureEngineer
from molslinjen.models.vehicle import VehicleType


@dataclass
class PredictionResult:
    """Result of a vehicle arrival prediction."""

    departure_id: str
    predicted_total_vehicles: int
    confidence_interval_low: int
    confidence_interval_high: int
    predicted_by_type: dict[VehicleType, int]
    prediction_confidence: float  # 0-1 confidence score
    model_version: str

    @property
    def confidence_range(self) -> tuple[int, int]:
        """Get confidence interval as tuple."""
        return (self.confidence_interval_low, self.confidence_interval_high)


class VehiclePredictor:
    """
    ML-based vehicle arrival predictor.

    Uses ensemble methods to predict the number and types of vehicles
    that will arrive for a given ferry departure.
    """

    def __init__(
        self,
        model_type: str = "gradient_boosting",
        feature_engineer: Optional[FeatureEngineer] = None,
    ):
        """
        Initialize predictor.

        Args:
            model_type: Type of model to use ("gradient_boosting" or "random_forest")
            feature_engineer: Feature engineer instance (creates default if None)
        """
        self.model_type = model_type
        self.feature_engineer = feature_engineer or FeatureEngineer()
        self.scaler = StandardScaler()

        # Main model for total vehicle count
        self.total_model = self._create_model()

        # Per-type models for vehicle mix prediction
        self.type_models: dict[VehicleType, object] = {}
        for vtype in VehicleType:
            if vtype != VehicleType.PEDESTRIAN:  # Skip pedestrians
                self.type_models[vtype] = self._create_model()

        self.is_trained = False
        self.model_version = "1.0.0"
        self.feature_names: list[str] = []

        # Prediction uncertainty parameters
        self._prediction_std: float = 0.0

    def _create_model(self):
        """Create a new model instance."""
        if self.model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            )
        else:  # gradient_boosting
            return GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
            )

    def train(
        self,
        training_data: pd.DataFrame,
        target_col: str = "vehicle_count",
        type_columns: Optional[dict[VehicleType, str]] = None,
    ) -> dict[str, float]:
        """
        Train the prediction models on historical data.

        Args:
            training_data: DataFrame with historical departure data
                Required columns: scheduled_time, vehicle_count
            target_col: Name of the target column
            type_columns: Mapping of vehicle types to their count columns

        Returns:
            Dictionary of training metrics
        """
        # Create feature matrix
        df = self.feature_engineer.create_feature_matrix(training_data)

        # Get feature names
        self.feature_names = self.feature_engineer.get_feature_names()

        # Prepare features and target
        available_features = [f for f in self.feature_names if f in df.columns]
        X = df[available_features].fillna(0)
        y = df[target_col].fillna(0)

        # Remove rows with missing features at the beginning (due to lags)
        valid_mask = ~X.isna().any(axis=1)
        X = X[valid_mask]
        y = y[valid_mask]

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train with time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = []

        for train_idx, val_idx in tscv.split(X_scaled):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            self.total_model.fit(X_train, y_train)
            predictions = self.total_model.predict(X_val)

            # Calculate RMSE
            rmse = np.sqrt(np.mean((predictions - y_val) ** 2))
            cv_scores.append(rmse)

        # Final training on all data
        self.total_model.fit(X_scaled, y)

        # Store prediction uncertainty
        final_predictions = self.total_model.predict(X_scaled)
        self._prediction_std = np.std(y - final_predictions)

        # Train per-type models if columns provided
        if type_columns:
            for vtype, col in type_columns.items():
                if col in df.columns and vtype in self.type_models:
                    y_type = df[col][valid_mask].fillna(0)
                    self.type_models[vtype].fit(X_scaled, y_type)

        self.is_trained = True

        return {
            "mean_cv_rmse": np.mean(cv_scores),
            "std_cv_rmse": np.std(cv_scores),
            "training_samples": len(X),
            "prediction_std": self._prediction_std,
        }

    def predict(
        self,
        departure_time: datetime,
        route_id: str,
        recent_history: Optional[pd.DataFrame] = None,
    ) -> PredictionResult:
        """
        Predict vehicle arrivals for a departure.

        Args:
            departure_time: Scheduled departure datetime
            route_id: Route identifier
            recent_history: Recent historical data for lag features

        Returns:
            PredictionResult with predictions and confidence intervals
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")

        # Create features for prediction
        features = self.feature_engineer.extract_temporal_features(departure_time)

        # Add lag features from recent history if available
        if recent_history is not None and len(recent_history) > 0:
            for lag in [1, 2, 3, 7, 14, 28]:
                if len(recent_history) >= lag:
                    features[f"vehicle_count_lag_{lag}"] = recent_history["vehicle_count"].iloc[-lag]
                else:
                    features[f"vehicle_count_lag_{lag}"] = recent_history["vehicle_count"].mean()

            for window in [7, 14, 30]:
                window_data = recent_history["vehicle_count"].tail(window)
                features[f"vehicle_count_rolling_mean_{window}"] = window_data.mean()
                features[f"vehicle_count_rolling_std_{window}"] = window_data.std() if len(window_data) > 1 else 0
                features[f"vehicle_count_rolling_min_{window}"] = window_data.min()
                features[f"vehicle_count_rolling_max_{window}"] = window_data.max()
        else:
            # Use defaults when no history available
            for lag in [1, 2, 3, 7, 14, 28]:
                features[f"vehicle_count_lag_{lag}"] = 150  # Default average
            for window in [7, 14, 30]:
                features[f"vehicle_count_rolling_mean_{window}"] = 150
                features[f"vehicle_count_rolling_std_{window}"] = 30
                features[f"vehicle_count_rolling_min_{window}"] = 80
                features[f"vehicle_count_rolling_max_{window}"] = 250

        # Create feature vector
        feature_names = self.feature_engineer.get_feature_names()
        X = np.array([[features.get(f, 0) for f in feature_names]])
        X_scaled = self.scaler.transform(X)

        # Predict total vehicles
        predicted_total = max(0, int(round(self.total_model.predict(X_scaled)[0])))

        # Calculate confidence interval (using prediction std)
        confidence_low = max(0, int(predicted_total - 1.96 * self._prediction_std))
        confidence_high = int(predicted_total + 1.96 * self._prediction_std)

        # Predict by type (using typical distribution if type models not trained)
        predicted_by_type = self._predict_vehicle_mix(X_scaled, predicted_total)

        # Calculate confidence score based on feature availability
        confidence = self._calculate_confidence(features, recent_history)

        return PredictionResult(
            departure_id=f"{route_id}_{departure_time.isoformat()}",
            predicted_total_vehicles=predicted_total,
            confidence_interval_low=confidence_low,
            confidence_interval_high=confidence_high,
            predicted_by_type=predicted_by_type,
            prediction_confidence=confidence,
            model_version=self.model_version,
        )

    def _predict_vehicle_mix(
        self,
        X_scaled: np.ndarray,
        total_vehicles: int,
    ) -> dict[VehicleType, int]:
        """Predict the mix of vehicle types."""
        # Default distribution based on typical ferry traffic
        default_distribution = {
            VehicleType.CAR: 0.70,
            VehicleType.MOTORCYCLE: 0.05,
            VehicleType.TRUCK_SMALL: 0.08,
            VehicleType.TRUCK_LARGE: 0.05,
            VehicleType.BUS: 0.02,
            VehicleType.CARAVAN: 0.05,
            VehicleType.BICYCLE: 0.03,
            VehicleType.PEDESTRIAN: 0.02,
        }

        predicted_by_type = {}
        remaining = total_vehicles

        for vtype, proportion in default_distribution.items():
            count = int(round(total_vehicles * proportion))
            predicted_by_type[vtype] = min(count, remaining)
            remaining -= predicted_by_type[vtype]

        # Assign any remaining to cars
        if remaining > 0:
            predicted_by_type[VehicleType.CAR] += remaining

        return predicted_by_type

    def _calculate_confidence(
        self,
        features: dict,
        recent_history: Optional[pd.DataFrame],
    ) -> float:
        """Calculate prediction confidence score."""
        confidence = 0.8  # Base confidence

        # Reduce confidence if no recent history
        if recent_history is None or len(recent_history) < 7:
            confidence -= 0.2

        # Increase confidence for peak patterns (more predictable)
        if features.get("is_weekend") or features.get("is_summer_season"):
            confidence += 0.05

        # Reduce confidence for holidays (more variable)
        if features.get("is_holiday"):
            confidence -= 0.1

        return max(0.3, min(0.95, confidence))

    def evaluate(
        self,
        test_data: pd.DataFrame,
        target_col: str = "vehicle_count",
    ) -> dict[str, float]:
        """
        Evaluate model performance on test data.

        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before evaluation")

        df = self.feature_engineer.create_feature_matrix(test_data)
        feature_names = self.feature_engineer.get_feature_names()
        available_features = [f for f in feature_names if f in df.columns]

        X = df[available_features].fillna(0)
        y = df[target_col].fillna(0)

        valid_mask = ~X.isna().any(axis=1)
        X = X[valid_mask]
        y = y[valid_mask]

        X_scaled = self.scaler.transform(X)
        predictions = self.total_model.predict(X_scaled)

        # Calculate metrics
        rmse = np.sqrt(np.mean((predictions - y) ** 2))
        mae = np.mean(np.abs(predictions - y))
        mape = np.mean(np.abs((y - predictions) / np.maximum(y, 1))) * 100

        return {
            "rmse": rmse,
            "mae": mae,
            "mape": mape,
            "test_samples": len(X),
        }

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            return {}

        feature_names = self.feature_engineer.get_feature_names()

        if hasattr(self.total_model, "feature_importances_"):
            importances = self.total_model.feature_importances_
            return dict(sorted(
                zip(feature_names, importances),
                key=lambda x: x[1],
                reverse=True
            ))

        return {}
