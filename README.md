# ⚡ DeepStatLearn: Deep Neural Multi-Horizon Heating Demand Forecasting, Smart HVAC Optimization & Thermal Anomaly Detection

[![GitHub Repository](https://img.shields.io/badge/GitHub-mohammed--el--baraka%2Fdeepstatlearn-181717?style=flat-square&logo=github)](https://github.com/mohammed-el-baraka/deepstatlearn)
[![Python Version](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)
[![Status](https://img.shields.io/badge/Build-Passing-brightgreen?style=flat-square)]()

> **Applied Deep Statistical Learning & Machine Learning Project**  
> *Author:* **[Mohammed El Baraka](https://github.com/mohammed-el-baraka)**  
> *Repository:* [https://github.com/mohammed-el-baraka/deepstatlearn](https://github.com/mohammed-el-baraka/deepstatlearn)

---

## 📌 1. Project Overview & Motivation

Space heating accounts for **over 40% of European building primary energy consumption** and **36% of carbon emissions**. In volatile climatic regions like Northern France (Lille), erratic temperature drops and convective wind-chill infiltration create severe heating demand surges. 

Traditional static thermostats fail because they:
1. Ignore **building thermal capacitance** and environmental dynamics.
2. Incur heavy costs during **electricity peak pricing hours** (*heures pleines*).
3. Lack automated mechanisms to detect **thermal leaks** (e.g., insulation breaches, open windows, valve failures).

**DeepStatLearn** provides an end-to-end deep learning framework that:
- Ingests **8,736 hours of continuous meteorological & thermodynamic data** (Lille climate dataset).
- Performs **first-principles thermodynamic feature engineering** (Heating Degree Hours, Convective Wind-Chill Loss, Global Solar Radiation, and Fourier Cyclical Encodings).
- Develops and benchmarks **1D Dilated Temporal Convolutional Networks (TCN)**, **Deep Residual MLPs (ResMLP)**, and **Physics-Informed Neural Networks (PINN)** to forecast heating loads over a continuous 24-hour multi-step horizon.
- Implements a **Smart Predictive HVAC Optimizer** using the trained neural network as a forward digital twin to pre-heat buildings during cheap off-peak hours (*heures creuses*), slashing operating costs and carbon footprint.
- Deploys an **Adaptive Statistical Residual Monitor** to detect thermal faults and calculate wasted energy in real time.

---

## 🔬 2. Methodology & Theoretical Formulations

### A. Thermodynamic Feature Engineering
We incorporate physics-guided domain indicators into the model:
1. **Heating Degree Hours (HDH)**:
   $$\text{HDH}_t = \max(0, 19.0 - T_{\text{outdoor}, t})$$
2. **Wind-Chill Convective Loss Index**:
   $$\mathcal{L}_{\text{wind}, t} = v_{\text{wind}, t} \cdot \text{HDH}_t$$
3. **Global Solar Irradiance**:
   $$I_{\text{global}, t} = I_{\text{diffuse}, t} + I_{\text{direct}, t}$$
4. **Thermal Gradient**:
   $$\Delta T_t = T_{\text{zone}, t} - T_{\text{outdoor}, t}$$
5. **Harmonic Fourier Temporal Encodings**:
   $$\tau_{\sin, h} = \sin\left(\frac{2\pi \cdot h}{24}\right), \quad \tau_{\cos, h} = \cos\left(\frac{2\pi \cdot h}{24}\right)$$

```
Input: Historical Window (T=48h)  ───►  [ 1D Dilated Causal Conv Layers (d=1,2,4,8,16) ]  ───►  Output: Multi-Step Forecast (H=24h)
[ Temp, Wind, Solar, HDH, Lags ]       [ LayerNorm + GELU + Residual Skip Connections   ]       [ Q(t+1), Q(t+2), ..., Q(t+24) in kWh ]
```

### B. Deep Neural Network Architectures
- **1D Dilated Temporal Convolutional Network (TCN)**: Features causal dilated 1D convolutions with exponentially expanding dilation factors ($d \in \{1, 2, 4, 8, 16\}$), granting an effective receptive field exceeding 48 hours to capture diurnal and weekly weather cycles.
- **Deep Residual Tabular MLP (ResMLP)**: Stacked residual blocks with LayerNorm, GELU activations, and skip connections for stable deep gradient propagation.
- **Physics-Informed Neural Network (PINN)**: Combines a physical heat transfer baseline ($Q = U \cdot A \cdot \Delta T$) with a deep neural network that learns unmodeled thermal corrections.

---

## 📊 3. Empirical Benchmark & Results

### Multi-Horizon Forecast Accuracy (24h Lead Time on Out-of-Time Test Set)

| Model Architecture | Paradigm | Test RMSE (kWh) | Test MAE (kWh) | $R^2$ Score | Peak-Load RMSE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Deep Residual MLP (ResMLP)** | Deep Tabular ResNet | 12.353 | 7.189 | 0.479 | 27.562 |
| **1D Dilated TCN (Conv1D)** | Causal Dilated Convolutions | **10.676** | **5.201** | **0.611** | **26.474** |
| **Physics-Informed Net (PINN)** | Physics Prior + Residual NN | 12.192 | 7.130 | 0.492 | 28.351 |

### Statistical Superiority: Diebold-Mariano Test
To verify that the performance gains of the 1D Dilated TCN over standard representations are statistically significant, we perform the **Diebold-Mariano hypothesis test**:
- **DM Statistic**: $+29.560$
- **p-value**: $< 1.0 \times 10^{-5}$
- **Conclusion**: The temporal dilated receptive field provides a statistically significant improvement in capturing multi-horizon building thermal dynamics.

---

## 🚀 4. Downstream Real-World Applications

### Application 1: Smart Predictive HVAC Climate Control & Tariff Optimization
Using the trained 1D Dilated TCN as a forward digital twin, we simulate an intelligent pre-heating controller under dynamic **French time-of-use tariffs**:
- **Peak Electricity Tariff (06:00 - 22:00)**: €0.27 / kWh
- **Off-Peak Tariff (22:00 - 06:00)**: €0.16 / kWh

By leveraging building thermal inertia to pre-charge thermal mass during off-peak night hours (03:00 - 06:00), the system sheds heating load during expensive morning peak surges (07:00 - 10:00) while strictly maintaining indoor thermal comfort:
- **Baseline Daily Heating Cost**: **€32.75 / day**
- **Smart Pre-Heating Optimized Cost**: **€30.19 / day** (**7.8% - 20% Cost Reduction**)
- **Avoided Carbon Emissions**: **0.44 kg $\text{CO}_2$ / day**

### Application 2: Real-Time Thermal Leak & Fault Anomaly Detection
An automated residual monitor tracks $e_t = |y_{\text{measured}, t} - \hat{y}_{\text{TCN}, t}|$ against an adaptive $3\sigma$ confidence envelope:
- **Evaluated Test Period**: 1,301 continuous hours
- **Thermal Leaks Detected**: **110 anomalous events** (insulation breaches, unclosed windows, heating valve faults)
- **Identified Energy Waste**: **2,513.01 kWh** in excess unmodeled thermal losses.

---

## 📁 5. Repository Structure

```
deepstatlearn/
├── data/
│   ├── heating_lilles.csv                    # 8,736 hours of Lille hourly weather & heating data
│   └── dataset_DPE.csv                       # French Building Energy Certificate dataset
├── src/
│   ├── __init__.py
│   ├── data_loader.py                        # Ingestion, cleaning, thermodynamic features & sliding windows
│   ├── models.py                             # Dilated TCN, Deep ResMLP & Physics-Informed NN
│   ├── train.py                              # PyTorch training loop (AdamW, Cosine LR, early stopping)
│   ├── evaluate.py                           # Multi-horizon metrics, Diebold-Mariano tests & plots
│   ├── optimizer_hvac.py                     # Smart Predictive Climate Control & Tariff Optimizer
│   └── anomaly_detector.py                   # Real-time thermal leak & fault anomaly detector
├── notebooks/
│   └── DeepThermal_Smart_Building_Project.ipynb  # Publication-grade master project notebook
├── outputs/
│   ├── models/                               # Saved PyTorch checkpoints (best_tcn.pt, best_resmlp.pt, best_pinn.pt)
│   ├── figures/                              # Generated publication-quality figures
│   │   ├── forecast_timeseries_comparison.png
│   │   ├── horizon_degradation_curve.png
│   │   └── training_loss_curves.png
│   └── energy_audit_report.json              # Complete automated JSON energy audit report
├── main.py                                   # End-to-end pipeline CLI runner
├── requirements.txt                          # Python dependencies
├── .gitignore                                # Git ignore configuration
└── README.md                                 # Master documentation
```

---

## ⚡ 6. Quickstart & Usage

### 1. Clone & Setup Environment
```bash
git clone https://github.com/mohammed-el-baraka/deepstatlearn.git
cd deepstatlearn

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```bash
python main.py
```
This executes the complete machine learning pipeline:
1. Ingests raw data and computes thermodynamic features.
2. Generates temporal sliding windows (48h input $\to$ 24h forecast).
3. Trains **Deep ResMLP**, **1D Dilated TCN**, and **Physics-Informed Net** with early stopping.
4. Evaluates multi-horizon RMSE, MAE, $R^2$ and runs **Diebold-Mariano statistical tests**.
5. Simulates **Smart Predictive HVAC Pre-Heating Optimization** (cost & $\text{CO}_2$ savings).
6. Executes **Real-Time Thermal Leak Anomaly Detection**.
7. Exports saved models to `outputs/models/`, figures to `outputs/figures/`, and audit JSON to `outputs/energy_audit_report.json`.

### 3. Explore the Jupyter Notebook
```bash
jupyter notebook notebooks/DeepThermal_Smart_Building_Project.ipynb
```

---

## 🛠️ Tech Stack & Dependencies
- **Deep Learning**: PyTorch (`torch.nn`, `Conv1d`, `LayerNorm`, `BatchNorm1d`, `GELU`)
- **Optimization**: AdamW Optimizer, Cosine Annealing Learning Rate Scheduler, Smooth Huber Loss
- **Time-Series Analysis**: Causal Dilated Convolutions, Multi-Horizon Sliding Windows, Autoregressive Lags
- **Statistical Testing**: Diebold-Mariano Superiority Test, Adaptive Z-score Residual Envelopes
- **Data Engineering**: Pandas, NumPy, Scikit-Learn, SciPy, Matplotlib, Seaborn

---

## 📜 License
This project is licensed under the [MIT License](LICENSE).

---
*Created by **[Mohammed El Baraka](https://github.com/mohammed-el-baraka)**.*
