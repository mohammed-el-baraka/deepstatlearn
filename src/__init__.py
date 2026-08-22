"""
DeepThermal-AI: Deep Neural Multi-Horizon Forecasting, Predictive Climate Control & Anomaly Detection.
"""

from .data_loader import load_raw_data, engineer_features, prepare_dataset_splits
from .models import DilatedTCN, DeepResidualMLP, PhysicsInformedThermalNet
from .train import train_model
from .evaluate import compute_metrics, evaluate_forecast_by_horizon, diebold_mariano_test, generate_evaluation_plots
from .optimizer_hvac import SmartHVACOptimizer
from .anomaly_detector import ThermalAnomalyDetector

__all__ = [
    "load_raw_data",
    "engineer_features",
    "prepare_dataset_splits",
    "DilatedTCN",
    "DeepResidualMLP",
    "PhysicsInformedThermalNet",
    "train_model",
    "compute_metrics",
    "evaluate_forecast_by_horizon",
    "diebold_mariano_test",
    "generate_evaluation_plots",
    "SmartHVACOptimizer",
    "ThermalAnomalyDetector",
]
