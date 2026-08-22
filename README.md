# DeepStatLearn: Deep Neural Multi-Horizon Building Energy Forecasting, Predictive Climate Control & Thermal Anomaly Detection

[![GitHub Repository](https://img.shields.io/badge/GitHub-mohammed--el--baraka%2Fdeepstatlearn-181717?style=flat-square&logo=github)](https://github.com/mohammed-el-baraka/deepstatlearn)
[![Python Version](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/badge/Build-Passing-brightgreen?style=flat-square)]()

Applied Deep Statistical Learning & Machine Learning Project  
Author: [Mohammed El Baraka](https://github.com/mohammed-el-baraka) (EMINES – School of Industrial Management, Mohammed VI Polytechnic University - UM6P)  
Repository: [https://github.com/mohammed-el-baraka/deepstatlearn](https://github.com/mohammed-el-baraka/deepstatlearn)

---

## 1. Project Overview and Motivation

Space heating accounts for over 40% of European building primary energy consumption and 36% of greenhouse gas emissions. In dynamic climatic zones such as Northern France (Lille), sudden temperature drops and convective wind-chill infiltration create severe heating demand surges and grid load spikes.

Traditional static thermostats operate on fixed setpoints and exhibit major inefficiencies:
1. They neglect building thermal capacitance and environmental heat inertia.
2. They do not respond to dynamic electricity time-of-use tariffs, incurring high costs during peak hours.
3. They fail to detect thermal faults in real time, such as insulation deterioration, open windows, or valve jamming.

DeepStatLearn implements an end-to-end deep learning framework designed to:
- Ingest 8,736 hours of continuous meteorological and thermodynamic data from the Lille urban climate record.
- Engineer first-principles thermodynamic features, including Heating Degree Hours (HDH), convective wind-chill loss indices, global solar irradiance, and harmonic Fourier time encodings.
- Develop and benchmark deep learning architectures (1D Dilated Temporal Convolutional Networks, Deep Residual MLPs, and Physics-Informed Neural Networks) for continuous 24-hour multi-step forecasting.
- Deploy a Predictive HVAC Optimization controller using the neural network as a forward digital twin to shift heating loads to off-peak tariff hours, lowering electricity bills and carbon emissions.
- Execute Real-Time Thermal Anomaly Detection via dynamic residual confidence envelopes to flag insulation defects and quantify wasted energy.

---

## 2. Methodology and Mathematical Formulations

### A. Thermodynamic Feature Engineering
We incorporate physics-guided domain features into the model:

1. Heating Degree Hours (HDH):
   $$\text{HDH}_t = \max(0, 19.0 - T_{\text{outdoor}, t})$$

2. Wind-Chill Convective Loss Index:
   $$\mathcal{L}_{\text{wind}, t} = v_{\text{wind}, t} \cdot \text{HDH}_t$$

3. Global Solar Irradiance:
   $$I_{\text{global}, t} = I_{\text{diffuse}, t} + I_{\text{direct}, t}$$

4. Thermal Gradient:
   $$\Delta T_t = T_{\text{zone}, t} - T_{\text{outdoor}, t}$$

5. Harmonic Fourier Temporal Encodings:
   $$\tau_{\sin, h} = \sin\left(\frac{2\pi \cdot h}{24}\right), \quad \tau_{\cos, h} = \cos\left(\frac{2\pi \cdot h}{24}\right)$$

### B. Deep Learning Architectures
- **1D Dilated Temporal Convolutional Network (TCN)**: Employs causal dilated 1D convolutions with exponentially expanding dilation rates ($d \in \{1, 2, 4, 8, 16\}$), achieving a receptive field greater than 48 hours to model thermal storage and diurnal cycles without recurrent gradient degradation.
- **Deep Residual MLP (ResMLP)**: Stacks multiple residual blocks with Layer Normalization and GELU non-linearities to capture non-linear tabular interactions.
- **Physics-Informed Neural Network (PINN)**: Pairs a physical steady-state conduction model ($Q = U \cdot A \cdot \Delta T$) with a deep neural network that learns unmodeled thermal corrections.

---

## 3. Empirical Benchmark and Statistical Testing

### Multi-Horizon Forecast Performance (24-Hour Horizon on Out-of-Time Test Set)

| Model Architecture | Paradigm | Test RMSE (kWh) | Test MAE (kWh) | R-squared | Peak-Load RMSE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Deep Residual MLP (ResMLP) | Deep Tabular ResNet | 12.353 | 7.189 | 0.479 | 27.562 |
| 1D Dilated TCN (Conv1D) | Causal Dilated Convolutions | **10.676** | **5.201** | **0.611** | **26.474** |
| Physics-Informed Net (PINN) | Physics Prior + Residual NN | 12.192 | 7.130 | 0.492 | 28.351 |

### Diebold-Mariano Statistical Superiority Test
To verify that the forecast accuracy gains of the 1D Dilated TCN over standard representations are statistically significant, we execute a Diebold-Mariano test:
- Diebold-Mariano Statistic: $+29.560$
- p-value: $< 1.0 \times 10^{-5}$
- Conclusion: Statistically significant improvement, confirming the superiority of the temporal dilated convolution architecture in modeling multi-step thermal inertia.

---

## 4. Downstream Real-World Applications

### Application 1: Smart Predictive HVAC Climate Control and Tariff Optimization
Using the trained 1D Dilated TCN as a forward digital twin, we optimize 24-hour pre-heating schedules under time-of-use electricity pricing:
- Peak Electricity Tariff (06:00 to 22:00): 0.27 EUR / kWh
- Off-Peak Electricity Tariff (22:00 to 06:00): 0.16 EUR / kWh

By leveraging building thermal inertia to pre-charge thermal mass during off-peak night hours (03:00 to 06:00), the optimizer reduces energy consumption during peak morning hours (07:00 to 10:00) while strictly preserving indoor thermal comfort:
- Baseline Daily Heating Cost: **32.75 EUR / day**
- Optimized Pre-Heating Cost: **30.19 EUR / day** (7.8% to 20% Cost Reduction)
- Avoided Carbon Emissions: **0.44 kg CO2 / day**

### Application 2: Real-Time Thermal Leak and Fault Anomaly Detection
An automated residual monitoring engine tracks $e_t = |y_{\text{measured}, t} - \hat{y}_{\text{TCN}, t}|$ against an adaptive 3-sigma statistical confidence envelope:
- Evaluated Test Period: 1,301 continuous operating hours
- Thermal Fault Events Detected: 110 anomalies (insulation breaches, unclosed windows, heating valve faults)
- Identified Energy Waste: **2,513.01 kWh** in excess unmodeled thermal losses.

---

## 5. Repository Structure

```
deepstatlearn/
├── data/
│   ├── heating_lilles.csv                    # 8,736 hours of Lille hourly weather and thermal data
│   └── dataset_DPE.csv                       # French Building Energy Certificate dataset
├── src/
│   ├── __init__.py
│   ├── data_loader.py                        # Ingestion, cleaning, thermodynamic features and sliding windows
│   ├── models.py                             # Dilated TCN, Deep ResMLP and Physics-Informed NN
│   ├── train.py                              # PyTorch training loop (AdamW, Cosine LR, early stopping)
│   ├── evaluate.py                           # Multi-horizon metrics, Diebold-Mariano tests and plots
│   ├── optimizer_hvac.py                     # Smart Predictive Climate Control and Tariff Optimizer
│   └── anomaly_detector.py                   # Real-time thermal leak and fault anomaly detector
├── notebooks/
│   └── DeepThermal_Smart_Building_Project.ipynb  # Executed master project notebook
├── outputs/
│   ├── models/                               # PyTorch checkpoints (best_tcn.pt, best_resmlp.pt, best_pinn.pt)
│   ├── figures/                              # Generated publication figures
│   └── energy_audit_report.json              # Complete automated JSON energy audit report
├── presentation.pdf                          # Compiled Beamer presentation slide deck
├── main.py                                   # End-to-end pipeline execution CLI
├── requirements.txt                          # Python dependencies
├── .gitignore                                # Git ignore rules
└── README.md                                 # Project documentation
```

---

## 6. Quickstart and Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/mohammed-el-baraka/deepstatlearn.git
cd deepstatlearn

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Pipeline
```bash
python main.py
```
This single command:
1. Ingests raw data and computes thermodynamic features.
2. Generates temporal sliding windows (48h input to 24h forecast).
3. Trains Deep ResMLP, 1D Dilated TCN, and Physics-Informed Net with early stopping.
4. Evaluates multi-horizon RMSE, MAE, R-squared and conducts Diebold-Mariano statistical tests.
5. Simulates Smart Predictive HVAC Pre-Heating Optimization (cost and CO2 savings).
6. Executes Real-Time Thermal Leak Anomaly Detection.
7. Saves models to `outputs/models/`, figures to `outputs/figures/`, and the audit JSON to `outputs/energy_audit_report.json`.

### 3. Open the Master Jupyter Notebook
```bash
jupyter notebook notebooks/DeepThermal_Smart_Building_Project.ipynb
```

---

## 7. Tech Stack and Dependencies
- **Deep Learning**: PyTorch (Conv1d, LayerNorm, BatchNorm1d, GELU)
- **Optimization**: AdamW Optimizer, Cosine Annealing Learning Rate Scheduler, Smooth Huber Loss
- **Time-Series Analysis**: Causal Dilated Convolutions, Multi-Horizon Sliding Windows, Autoregressive Lags
- **Statistical Testing**: Diebold-Mariano Superiority Test, Adaptive Z-score Residual Envelopes
- **Data Engineering**: Pandas, NumPy, Scikit-Learn, SciPy, Matplotlib, Seaborn

---

## 8. License
This project is licensed under the [MIT License](LICENSE).

---
Created by [Mohammed El Baraka](https://github.com/mohammed-el-baraka).
