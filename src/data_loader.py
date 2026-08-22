"""
Data loading, cleaning, thermodynamic feature engineering, and temporal windowing.
"""

import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Dict, Any, Optional


def load_raw_data(filepath: str = "data/heating_lilles.csv") -> pd.DataFrame:
    """Loads and parses raw meteorological & thermodynamic building dataset."""
    df = pd.read_csv(filepath)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("datetime").reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes domain-specific thermodynamic and cyclical features:
    1. Heating Degree Hours: max(0, 19.0 - T_outdoor)
    2. Wind-Chill Infiltration Index: Wind * Heating Degree Hours
    3. Global Solar Radiation: Diffuse + Direct Normal
    4. Thermal Gradient: (Zone Operative Temp - Outdoor Temp)
    5. Cyclical Time Encodings: sin/cos for Hour (24h), Day of Week (7d), Month (12m)
    6. Lagged features and rolling momentum statistics.
    """
    df = df.copy()
    
    # 1. Base thermodynamic interactions
    t_out = df["outdoor_temperature_deg_celsius"]
    t_zone = df["ZONE+00_+00_+00:Zone Operative Temperature [C](Hourly)"]
    wind = df["wind_speed_m_per_s"]
    solar_diff = df["diffuse_horizontal_radiation_Wh_per_m2"]
    solar_dir = df["direct_normal_radiation_Wh_per_m2"]
    
    df["heating_degree_hours"] = np.maximum(0.0, 19.0 - t_out)
    df["wind_convective_loss"] = wind * df["heating_degree_hours"]
    df["total_solar_radiation"] = solar_diff + solar_dir
    df["thermal_gradient"] = t_zone - t_out
    
    # 2. Cyclical time features
    if "datetime" in df.columns:
        dt = df["datetime"].dt
        df["hour_sin"] = np.sin(2.0 * np.pi * dt.hour / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * dt.hour / 24.0)
        df["dow_sin"] = np.sin(2.0 * np.pi * dt.dayofweek / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * dt.dayofweek / 7.0)
        df["month_sin"] = np.sin(2.0 * np.pi * (dt.month - 1) / 12.0)
        df["month_cos"] = np.cos(2.0 * np.pi * (dt.month - 1) / 12.0)
        df["is_weekend"] = (dt.dayofweek >= 5).astype(float)

    # 3. Lags & rolling indicators on heat load
    target = df["heating_kWh"].fillna(0.0)
    for lag in [1, 2, 3, 6, 12, 24]:
        df[f"heating_lag_{lag}h"] = target.shift(lag)
    
    for w in [6, 12, 24]:
        df[f"heating_roll_mean_{w}h"] = target.shift(1).rolling(window=w, min_periods=1).mean()
        df[f"heating_roll_std_{w}h"] = target.shift(1).rolling(window=w, min_periods=1).std().fillna(0.0)
        df[f"temp_roll_mean_{w}h"] = t_out.rolling(window=w, min_periods=1).mean()

    # Fill forward & backward for initial lag gaps
    df = df.ffill().bfill()
    return df


def prepare_dataset_splits(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    target_col: str = "heating_kWh",
    window_size: int = 48,
    forecast_horizon: int = 24,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, Any]:
    """
    Creates chronological Train, Validation, and Test splits with sliding temporal windows.
    Scales features with StandardScaler fitted exclusively on the training set to prevent data leakage.
    """
    if feature_cols is None:
        exclude = ["datetime", "heating_J", "cooling_J", "cooling_kWh"]
        feature_cols = [c for c in df.columns if c not in exclude and c != target_col]

    X_raw = df[feature_cols].values
    y_raw = df[target_col].values

    # Sequential sliding windows
    total_len = len(df)
    X_windows, y_windows, time_windows = [], [], []

    for i in range(0, total_len - window_size - forecast_horizon + 1):
        x_win = X_raw[i : i + window_size]  # (T, C)
        y_win = y_raw[i + window_size : i + window_size + forecast_horizon]  # (H,)
        t_win = df["datetime"].iloc[i + window_size] if "datetime" in df.columns else i
        
        X_windows.append(x_win)
        y_windows.append(y_win)
        time_windows.append(t_win)

    X_arr = np.array(X_windows, dtype=np.float32)  # (N, T, C)
    y_arr = np.array(y_windows, dtype=np.float32)  # (N, H)
    time_arr = np.array(time_windows)

    N = len(X_arr)
    n_train = int(N * train_ratio)
    n_val = int(N * val_ratio)

    X_tr = X_arr[:n_train]
    y_tr = y_arr[:n_train]
    
    X_va = X_arr[n_train : n_train + n_val]
    y_val = y_arr[n_train : n_train + n_val]

    X_te = X_arr[n_train + n_val :]
    y_te = y_arr[n_train + n_val :]
    time_te = time_arr[n_train + n_val :]

    # Fit scaler on flattened train features
    N_tr, T, C = X_tr.shape
    scaler = StandardScaler()
    X_tr_flat = X_tr.reshape(-1, C)
    scaler.fit(X_tr_flat)

    # Scale 3D arrays
    X_tr_scaled = scaler.transform(X_tr.reshape(-1, C)).reshape(N_tr, T, C)
    X_va_scaled = scaler.transform(X_va.reshape(-1, C)).reshape(X_va.shape[0], T, C)
    X_te_scaled = scaler.transform(X_te.reshape(-1, C)).reshape(X_te.shape[0], T, C)

    # Convert to Channel-First format (N, C, T) for 1D CNNs & PyTorch Convolutions
    X_tr_conv = np.transpose(X_tr_scaled, (0, 2, 1))
    X_va_conv = np.transpose(X_va_scaled, (0, 2, 1))
    X_te_conv = np.transpose(X_te_scaled, (0, 2, 1))

    return {
        "X_train": X_tr_conv,
        "y_train": y_tr,
        "X_val": X_va_conv,
        "y_val": y_val,
        "X_test": X_te_conv,
        "y_test": y_te,
        "time_test": time_te,
        "scaler": scaler,
        "feature_names": feature_cols,
        "window_size": window_size,
        "forecast_horizon": forecast_horizon,
        "raw_df": df,
    }
