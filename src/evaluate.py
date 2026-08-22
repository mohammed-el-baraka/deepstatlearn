"""
Model evaluation, statistical testing, and visualization of forecasting performance.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy import stats
from typing import Dict, Any, Tuple, Optional


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes comprehensive regression and forecasting metrics."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    # R2 Score
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-12)))

    # Peak-load RMSE (top 10% highest heating hours)
    peak_threshold = np.percentile(y_true, 90)
    peak_mask = y_true >= peak_threshold
    peak_rmse = float(np.sqrt(np.mean((y_true[peak_mask] - y_pred[peak_mask]) ** 2))) if np.any(peak_mask) else rmse

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Peak_RMSE": peak_rmse,
    }


def evaluate_forecast_by_horizon(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Computes RMSE and MAE step-by-step for each forecast horizon step (h = 1 to H)."""
    horizons = y_true.shape[1]
    records = []
    for h in range(horizons):
        m = compute_metrics(y_true[:, h], y_pred[:, h])
        records.append({
            "Horizon_Step": h + 1,
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
            "R2": m["R2"],
        })
    return pd.DataFrame(records)


def diebold_mariano_test(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray, h: int = 1) -> Dict[str, Any]:
    """
    Diebold-Mariano test comparing forecast accuracy between Model A and Model B.
    """
    e_a = np.asarray(y_true).ravel() - np.asarray(y_pred_a).ravel()
    e_b = np.asarray(y_true).ravel() - np.asarray(y_pred_b).ravel()
    d = (e_a ** 2) - (e_b ** 2)
    n = len(d)
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1)) if n > 1 else 1e-6
    dm_stat = mean_d / np.sqrt(var_d / n + 1e-15)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(np.abs(dm_stat))))

    return {
        "dm_stat": float(dm_stat),
        "p_value": p_val,
        "statistically_significant": bool(p_val < 0.05),
        "superior_model": "Model B" if mean_d > 0 else "Model A",
    }


def generate_evaluation_plots(
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    history_dict: Optional[Dict[str, Any]] = None,
    output_dir: str = "outputs/figures",
):
    """
    Generates and saves publication-quality scientific plots:
    1. Multi-step time series forecast vs ground truth
    2. Horizon degradation curves (RMSE vs forecast lead time)
    3. Residual distribution and error diagnostics
    4. Training loss history curves.
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. 72-hour continuous test window forecast comparison
    fig, ax = plt.subplots(figsize=(14, 5.5))
    sample_window = 72
    time_steps = np.arange(sample_window)
    # Take first step predictions sequentially
    ax.plot(time_steps, y_true[:sample_window, 0], color="black", lw=2.5, label="Ground Truth (heating_kWh)", alpha=0.9)

    colors = ["#2563eb", "#10b981", "#d97706", "#8b5cf6"]
    for i, (name, preds) in enumerate(preds_dict.items()):
        color = colors[i % len(colors)]
        ax.plot(time_steps, preds[:sample_window, 0], color=color, lw=1.8, linestyle="--", label=name)

    ax.set_xlabel("Time (Hours in Test Period)", fontsize=11)
    ax.set_ylabel("Heating Power (kWh)", fontsize=11)
    ax.set_title("Lille Building Heating Load: Multi-Model Forecast Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "forecast_timeseries_comparison.png"), dpi=200)
    plt.close(fig)

    # 2. Horizon Degradation (RMSE vs Horizon Step)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (name, preds) in enumerate(preds_dict.items()):
        df_h = evaluate_forecast_by_horizon(y_true, preds)
        ax.plot(df_h["Horizon_Step"], df_h["RMSE"], marker="o", markersize=4, label=name, color=colors[i % len(colors)], lw=2)

    ax.set_xlabel("Forecast Horizon Lead Time (Hours ahead: t+1 to t+24)", fontsize=11)
    ax.set_ylabel("RMSE (kWh)", fontsize=11)
    ax.set_title("Forecast Accuracy Degradation over Multi-Hour Horizon", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "horizon_degradation_curve.png"), dpi=200)
    plt.close(fig)

    # 3. Training loss convergence
    if history_dict and "train_loss" in history_dict:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.plot(history_dict["train_loss"], label="Train Loss (Huber)", color="#2563eb", lw=2)
        if "val_loss" in history_dict and len(history_dict["val_loss"]) > 0:
            ax.plot(history_dict["val_loss"], label="Validation Loss", color="#ef4444", lw=2, linestyle="--")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Loss", fontsize=11)
        ax.set_title("Deep TCN Neural Network Training Dynamics", fontsize=13, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, "training_loss_curves.png"), dpi=200)
        plt.close(fig)
