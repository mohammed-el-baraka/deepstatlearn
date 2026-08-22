"""
DeepThermal-AI: End-to-End Pipeline Execution.
1. Ingests Lille thermodynamic meteorological data & engineers physics-guided features.
2. Trains Deep Dilated TCN, ResMLP, and Physics-Guided Neural Networks.
3. Evaluates multi-horizon accuracy and conducts Diebold-Mariano statistical tests.
4. Executes Smart Predictive HVAC Tariff Optimization (cost & CO2 savings).
5. Runs Real-Time Thermal Leak & Anomaly Detection.
6. Outputs executive audit report and publication figures.
"""

import os
import sys

os.environ['MPLCONFIGDIR'] = os.path.abspath(os.path.join(os.path.dirname(__file__), '.mplconfig'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

import json
import numpy as np
import pandas as pd
import torch

from src.data_loader import load_raw_data, engineer_features, prepare_dataset_splits
from src.models import DilatedTCN, DeepResidualMLP, PhysicsInformedThermalNet
from src.train import train_model
from src.evaluate import (
    compute_metrics,
    evaluate_forecast_by_horizon,
    diebold_mariano_test,
    generate_evaluation_plots,
)
from src.optimizer_hvac import SmartHVACOptimizer
from src.anomaly_detector import ThermalAnomalyDetector


def main():
    print("=" * 80)
    print(" 🚀 DEEPTHERMAL-AI: SMART BUILDING ENERGY FORECASTING & CLIMATE CONTROL ")
    print("=" * 80)

    # 1. Load Data & Feature Engineering
    print("\n[Step 1/6] Loading data and engineering thermodynamic features...")
    df_raw = load_raw_data("data/heating_lilles.csv")
    df_feat = engineer_features(df_raw)
    print(f"✓ Dataset loaded: {len(df_feat)} hourly timesteps, {df_feat.shape[1]} engineered features.")

    # 2. Sequential Sliding Windows & Splits
    print("\n[Step 2/6] Generating temporal sliding windows (48h input -> 24h forecast)...")
    splits = prepare_dataset_splits(
        df_feat,
        window_size=48,
        forecast_horizon=24,
        train_ratio=0.70,
        val_ratio=0.15,
    )
    X_tr, y_tr = splits["X_train"], splits["y_train"]
    X_va, y_va = splits["X_val"], splits["y_val"]
    X_te, y_te = splits["X_test"], splits["y_test"]
    n_features = X_tr.shape[1]
    print(f"✓ Train shape: {X_tr.shape}, Val shape: {X_va.shape}, Test shape: {X_te.shape}")

    # 3. Model Training
    print("\n[Step 3/6] Training Neural Network Architectures...")
    models_dict = {}
    preds_dict = {}

    # Model A: Deep Residual MLP
    print("\n--> Training Deep Residual Tabular MLP (ResMLP)...")
    resmlp = DeepResidualMLP(
        num_features=n_features,
        window_size=48,
        hidden_dim=128,
        num_blocks=3,
        forecast_horizon=24,
    )
    res_train = train_model(
        resmlp, X_tr, y_tr, X_va, y_va,
        epochs=30, batch_size=64, lr=0.003,
        save_path="outputs/models/best_resmlp.pt",
        verbose=True,
    )
    device = res_train["device"]
    resmlp.eval()
    with torch.no_grad():
        preds_dict["Deep ResMLP"] = resmlp(torch.tensor(X_te, dtype=torch.float32).to(device)).cpu().numpy()

    # Model B: 1D Dilated Temporal Convolutional Network (TCN)
    print("\n--> Training 1D Dilated Temporal Convolutional Network (TCN)...")
    tcn = DilatedTCN(
        num_features=n_features,
        num_channels=[32, 64, 128],
        kernel_size=3,
        forecast_horizon=24,
    )
    tcn_train = train_model(
        tcn, X_tr, y_tr, X_va, y_va,
        epochs=35, batch_size=64, lr=0.003,
        save_path="outputs/models/best_tcn.pt",
        verbose=True,
    )
    tcn.eval()
    with torch.no_grad():
        preds_dict["1D Dilated TCN"] = tcn(torch.tensor(X_te, dtype=torch.float32).to(device)).cpu().numpy()

    # Model C: Physics-Informed Thermal Neural Net (PINN)
    print("\n--> Training Physics-Informed Thermal Neural Net (PINN)...")
    pinn = PhysicsInformedThermalNet(
        num_features=n_features,
        window_size=48,
        hidden_dim=64,
        forecast_horizon=24,
    )
    pinn_train = train_model(
        pinn, X_tr, y_tr, X_va, y_va,
        epochs=25, batch_size=64, lr=0.003,
        save_path="outputs/models/best_pinn.pt",
        verbose=False,
    )
    pinn.eval()
    with torch.no_grad():
        preds_dict["Physics-Informed Net"] = pinn(torch.tensor(X_te, dtype=torch.float32).to(device)).cpu().numpy()

    # 4. Evaluation & Statistical Hypothesis Testing
    print("\n[Step 4/6] Evaluating Forecasting Performance across 24h Horizon...")
    metrics_summary = {}
    for name, p in preds_dict.items():
        m = compute_metrics(y_te, p)
        metrics_summary[name] = m
        print(f"  {name:25s} | RMSE: {m['RMSE']:6.3f} kWh | MAE: {m['MAE']:6.3f} kWh | R2: {m['R2']:6.3f} | Peak RMSE: {m['Peak_RMSE']:6.3f}")

    # Diebold-Mariano Test: TCN vs ResMLP
    dm_res = diebold_mariano_test(y_te, preds_dict["Deep ResMLP"], preds_dict["1D Dilated TCN"])
    print(f"\n✓ Diebold-Mariano Superiority Test (TCN vs ResMLP): DM-Stat = {dm_res['dm_stat']:.3f}, p-value = {dm_res['p_value']:.5f}")
    print(f"  Conclusion: {'Statistically Significant' if dm_res['statistically_significant'] else 'Comparable'}")

    # Generate Evaluation Figures
    generate_evaluation_plots(y_te, preds_dict, tcn_train["history"], output_dir="outputs/figures")
    print("✓ Saved scientific plots to outputs/figures/")

    # 5. Smart Predictive Climate Control & Cost Optimization
    print("\n[Step 5/6] Executing Smart Predictive HVAC Tariff Optimization...")
    optimizer = SmartHVACOptimizer()
    sample_outdoor_temps = df_feat["outdoor_temperature_deg_celsius"].values[-24:]
    sample_base_kwh = preds_dict["1D Dilated TCN"][100]  # sample test scenario
    
    hvac_opt_results = optimizer.optimize_schedule(
        outdoor_temps=sample_outdoor_temps,
        base_predicted_kwh=sample_base_kwh,
        start_hour=0,
    )
    print(f"  Baseline Heating Cost:   €{hvac_opt_results['cost_baseline_eur']:6.2f} / day")
    print(f"  Smart Optimized Cost:    €{hvac_opt_results['cost_optimized_eur']:6.2f} / day")
    print(f"  Electricity Cost Savings: €{hvac_opt_results['cost_savings_eur']:6.2f} ({hvac_opt_results['cost_savings_pct']:.1f}% reduction)")
    print(f"  Avoided Carbon Emissions: {hvac_opt_results['co2_saved_kg']:.2f} kg CO2/day")

    # 6. Real-Time Thermal Leak & Anomaly Detection
    print("\n[Step 6/6] Running Real-Time Thermal Leak & Anomaly Detector...")
    detector = ThermalAnomalyDetector(confidence_sigma=3.0)
    # Fit detector on validation residuals
    with torch.no_grad():
        va_preds = tcn(torch.tensor(X_va, dtype=torch.float32).to(device)).cpu().numpy()
    detector.fit(y_va, va_preds)

    anomaly_report = detector.detect_anomalies(
        timestamps=splits["time_test"],
        y_true=y_te[:, 0],
        y_pred=preds_dict["1D Dilated TCN"][:, 0],
    )
    print(f"  Total Hours Evaluated:    {anomaly_report['total_timesteps_evaluated']}")
    print(f"  Thermal Anomaly Events:   {anomaly_report['anomaly_count']} ({anomaly_report['anomaly_rate_pct']:.2f}% of operational time)")
    print(f"  Estimated Energy Waste:   {anomaly_report['estimated_wasted_energy_kwh']:.2f} kWh")

    # Save master audit JSON
    master_report = {
        "project": "DeepThermal-AI",
        "description": "Smart Building Heating Forecasting, Climate Control Optimization & Thermal Anomaly Detection",
        "model_performance_benchmarks": metrics_summary,
        "diebold_mariano_test": dm_res,
        "smart_hvac_optimization_scenario": hvac_opt_results,
        "thermal_anomaly_detection_audit": anomaly_report,
    }

    with open("outputs/energy_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(master_report, f, indent=2)
    print("\n✓ Master energy audit report saved to outputs/energy_audit_report.json")
    print("=" * 80)
    print(" 🎉 PROJECT PIPELINE EXECUTED WITH FULL SUCCESS! ")
    print("=" * 80)


if __name__ == "__main__":
    main()
