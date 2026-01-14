"""Feature engineering for vehicle arrival forecasting."""

from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class TemporalFeatures(BaseModel):
    """Temporal features extracted from a datetime."""

    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)  # 0=Monday
    day_of_month: int = Field(ge=1, le=31)
    month: int = Field(ge=1, le=12)
    week_of_year: int = Field(ge=1, le=53)
    is_weekend: bool
    is_holiday: bool
    is_summer_season: bool  # Peak travel season
    is_morning_peak: bool  # 6-9 AM
    is_evening_peak: bool  # 16-19 PM

    @classmethod
    def from_datetime(cls, dt: datetime, holidays: Optional[set[datetime]] = None) -> "TemporalFeatures":
        """Extract temporal features from a datetime."""
        holidays = holidays or set()
        return cls(
            hour=dt.hour,
            day_of_week=dt.weekday(),
            day_of_month=dt.day,
            month=dt.month,
            week_of_year=dt.isocalendar()[1],
            is_weekend=dt.weekday() >= 5,
            is_holiday=dt.date() in {h.date() for h in holidays},
            is_summer_season=dt.month in (6, 7, 8),
            is_morning_peak=6 <= dt.hour <= 9,
            is_evening_peak=16 <= dt.hour <= 19,
        )


class FeatureEngineer:
    """
    Feature engineering for vehicle arrival predictions.

    Creates features from historical data for ML model training.
    """

    def __init__(self, holidays: Optional[set[datetime]] = None):
        """
        Initialize feature engineer.

        Args:
            holidays: Set of holiday dates for the region
        """
        self.holidays = holidays or self._get_danish_holidays()

    def _get_danish_holidays(self) -> set[datetime]:
        """Get Danish public holidays (simplified)."""
        # This would typically come from a holiday API or database
        # Simplified version with major holidays
        base_year = datetime.now().year
        holidays = set()
        for year in [base_year - 1, base_year, base_year + 1]:
            holidays.update([
                datetime(year, 1, 1),   # New Year's Day
                datetime(year, 4, 9),   # Maundy Thursday (approximate)
                datetime(year, 4, 10),  # Good Friday (approximate)
                datetime(year, 4, 13),  # Easter Monday (approximate)
                datetime(year, 5, 1),   # Labour Day
                datetime(year, 6, 5),   # Constitution Day
                datetime(year, 12, 24), # Christmas Eve
                datetime(year, 12, 25), # Christmas Day
                datetime(year, 12, 26), # Second Christmas Day
                datetime(year, 12, 31), # New Year's Eve
            ])
        return holidays

    def extract_temporal_features(self, dt: datetime) -> dict[str, float]:
        """
        Extract temporal features as a dictionary for ML input.

        Returns features suitable for model input.
        """
        tf = TemporalFeatures.from_datetime(dt, self.holidays)

        # Cyclical encoding for time features
        hour_sin = np.sin(2 * np.pi * tf.hour / 24)
        hour_cos = np.cos(2 * np.pi * tf.hour / 24)
        dow_sin = np.sin(2 * np.pi * tf.day_of_week / 7)
        dow_cos = np.cos(2 * np.pi * tf.day_of_week / 7)
        month_sin = np.sin(2 * np.pi * tf.month / 12)
        month_cos = np.cos(2 * np.pi * tf.month / 12)

        return {
            "hour": tf.hour,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_of_week": tf.day_of_week,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "day_of_month": tf.day_of_month,
            "month": tf.month,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "week_of_year": tf.week_of_year,
            "is_weekend": float(tf.is_weekend),
            "is_holiday": float(tf.is_holiday),
            "is_summer_season": float(tf.is_summer_season),
            "is_morning_peak": float(tf.is_morning_peak),
            "is_evening_peak": float(tf.is_evening_peak),
        }

    def compute_lag_features(
        self,
        historical_data: pd.DataFrame,
        target_col: str,
        lags: list[int] = None,
    ) -> pd.DataFrame:
        """
        Compute lag features from historical data.

        Args:
            historical_data: DataFrame with datetime index
            target_col: Column to create lags for
            lags: List of lag periods (in departures)

        Returns:
            DataFrame with lag features added
        """
        lags = lags or [1, 2, 3, 7, 14, 28]  # Previous departures + weekly patterns
        df = historical_data.copy()

        for lag in lags:
            df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

        return df

    def compute_rolling_features(
        self,
        historical_data: pd.DataFrame,
        target_col: str,
        windows: list[int] = None,
    ) -> pd.DataFrame:
        """
        Compute rolling window statistics.

        Args:
            historical_data: DataFrame with datetime index
            target_col: Column to compute rolling stats for
            windows: Window sizes (in periods)

        Returns:
            DataFrame with rolling features added
        """
        windows = windows or [7, 14, 30]
        df = historical_data.copy()

        for window in windows:
            df[f"{target_col}_rolling_mean_{window}"] = (
                df[target_col].rolling(window=window, min_periods=1).mean()
            )
            df[f"{target_col}_rolling_std_{window}"] = (
                df[target_col].rolling(window=window, min_periods=1).std()
            )
            df[f"{target_col}_rolling_min_{window}"] = (
                df[target_col].rolling(window=window, min_periods=1).min()
            )
            df[f"{target_col}_rolling_max_{window}"] = (
                df[target_col].rolling(window=window, min_periods=1).max()
            )

        return df

    def create_feature_matrix(
        self,
        departures_df: pd.DataFrame,
        include_lags: bool = True,
        include_rolling: bool = True,
    ) -> pd.DataFrame:
        """
        Create a complete feature matrix from departure data.

        Args:
            departures_df: DataFrame with departure data
                Required columns: scheduled_time, vehicle_count
            include_lags: Whether to include lag features
            include_rolling: Whether to include rolling statistics

        Returns:
            DataFrame with all features for ML training
        """
        df = departures_df.copy()

        # Extract temporal features for each departure
        temporal_features = df["scheduled_time"].apply(
            lambda x: pd.Series(self.extract_temporal_features(x))
        )
        df = pd.concat([df, temporal_features], axis=1)

        # Add lag features
        if include_lags and "vehicle_count" in df.columns:
            df = self.compute_lag_features(df, "vehicle_count")

        # Add rolling features
        if include_rolling and "vehicle_count" in df.columns:
            df = self.compute_rolling_features(df, "vehicle_count")

        return df

    def get_feature_names(self, include_lags: bool = True, include_rolling: bool = True) -> list[str]:
        """Get list of feature names for model input."""
        features = [
            "hour", "hour_sin", "hour_cos",
            "day_of_week", "dow_sin", "dow_cos",
            "day_of_month", "month", "month_sin", "month_cos",
            "week_of_year", "is_weekend", "is_holiday",
            "is_summer_season", "is_morning_peak", "is_evening_peak",
        ]

        if include_lags:
            for lag in [1, 2, 3, 7, 14, 28]:
                features.append(f"vehicle_count_lag_{lag}")

        if include_rolling:
            for window in [7, 14, 30]:
                features.extend([
                    f"vehicle_count_rolling_mean_{window}",
                    f"vehicle_count_rolling_std_{window}",
                    f"vehicle_count_rolling_min_{window}",
                    f"vehicle_count_rolling_max_{window}",
                ])

        return features
