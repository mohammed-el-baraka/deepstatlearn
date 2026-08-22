"""
Thermal Leak and Heating Fault Anomaly Detection Engine.
Uses dynamic prediction residuals e_t = |y_t - y_hat_t| with adaptive statistical envelopes.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List


class ThermalAnomalyDetector:
    """
    Detects abnormal building heating consumption (e.g. open windows, insulation defect, valve jam)
    by comparing measured heating energy against neural network predictions.
    """

    def __init__(self, confidence_sigma: float = 3.0, min_consecutive_hours: int = 2):
        self.confidence_sigma = confidence_sigma
        self.min_consecutive_hours = min_consecutive_hours
        self.baseline_std_: float = 1.0

    def fit(self, y_train_true: np.ndarray, y_train_pred: np.ndarray):
        """Calculates nominal residual error distribution from training set."""
        residuals = np.abs(y_train_true.ravel() - y_train_pred.ravel())
        self.baseline_std_ = float(np.std(residuals))
        return self

    def detect_anomalies(
        self,
        timestamps: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Flags anomalous time steps and computes wasted energy (kWh) and severity levels.
        """
        residuals = y_true.ravel() - y_pred.ravel()
        abs_residuals = np.abs(residuals)
        threshold = self.confidence_sigma * self.baseline_std_

        is_anomaly = abs_residuals > threshold
        excess_kwh = np.maximum(0.0, residuals)  # Only count excess unexpected consumption

        anomaly_indices = np.where(is_anomaly)[0]
        total_anomalies = int(np.sum(is_anomaly))
        wasted_energy_kwh = float(np.sum(excess_kwh[is_anomaly]))

        # Anomaly severity classification
        events = []
        for idx in anomaly_indices:
            res_val = float(residuals[idx])
            z_score = float(res_val / (self.baseline_std_ + 1e-12))
            severity = "Critical Leak" if z_score > 4.5 else ("Moderate Fault" if z_score > 3.0 else "Mild")
            events.append({
                "index": int(idx),
                "timestamp": str(timestamps[idx]) if idx < len(timestamps) else f"Step {idx}",
                "measured_kwh": float(y_true.ravel()[idx]),
                "predicted_kwh": float(y_pred.ravel()[idx]),
                "residual_excess_kwh": float(res_val),
                "z_score": z_score,
                "severity": severity,
            })

        return {
            "total_timesteps_evaluated": len(residuals),
            "anomaly_count": total_anomalies,
            "anomaly_rate_pct": float((total_anomalies / len(residuals)) * 100.0),
            "estimated_wasted_energy_kwh": wasted_energy_kwh,
            "threshold_used": float(threshold),
            "top_anomaly_events": sorted(events, key=lambda e: e["residual_excess_kwh"], reverse=True)[:10],
        }
