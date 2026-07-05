# TabNet Deep Learning — Regression Analysis

> **DL Assignment** | Model: **TabNet** (Attention-based Deep Learning for Tabular Data)

---

## Objective

Perform regression analysis on an engineering dataset using a state-of-the-art Deep Learning model for tabular data.

- **Target variable**: `Y`
- **Goal**: Achieve **R² > 0.90** and **MSE close to 0**

---

## Results

| Metric     | Value        |
|------------|-------------|
| **R² Score** | **0.9879** ✅ |
| **MSE**     | **0.005059** ✅ |
| **RMSE**    | 0.071124     |
| **MAE**     | 0.052273     |

> **Goal ACHIEVED** — R² = 0.9879 > 0.90 and MSE ≈ 0.005 (close to 0)

---

## Dataset

**File**: `Dataset (4).csv`  
**Samples**: 10,000 rows  
**Features** (input variables):

| Feature | Description |
|---------|-------------|
| `UV (kN/m³)` | Unit Volume Weight |
| `C (kPa)` | Cohesion |
| `IFA (°)` | Internal Friction Angle |
| `SA (°)` | Slope Angle |
| `SH (m)` | Slope Height |
| `PWP` | Pore Water Pressure |
| `Reinforcement Numeric` | Reinforcement type (encoded) |

**Target**: `Y` — continuous regression output (range: 0.5 – 3.0)

---

## Model: TabNet

TabNet (Arik & Pfister, 2021) is a deep learning architecture designed specifically for tabular data. It uses **sequential attention** to select relevant features at each decision step.

### Architecture Hyperparameters

| Parameter | Value |
|-----------|-------|
| `n_d` (decision width) | 64 |
| `n_a` (attention width) | 64 |
| `n_steps` | 5 |
| `gamma` | 1.3 |
| `n_independent` | 2 |
| `n_shared` | 2 |
| `mask_type` | entmax |
| `lambda_sparse` | 1e-4 |
| Optimizer | Adam (lr=2e-3) |
| Max Epochs | 300 (early stopped at 225) |
| Batch Size | 1024 |
| Device | GPU (CUDA) |

---

## Data Split

| Split | Samples | Ratio |
|-------|---------|-------|
| Train | 7,000 | 70% |
| Validation | 1,500 | 15% |
| Test | 1,500 | 15% |

Preprocessing: **StandardScaler** applied to all features.

---

## Feature Importance (TabNet Attention Scores)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | C (kPa) | 22.6% |
| 2 | UV (kN/m³) | 14.8% |
| 3 | SA (°) | 13.6% |
| 4 | IFA (°) | 13.2% |
| 5 | Reinforcement Numeric | 12.9% |
| 6 | SH (m) | 11.8% |
| 7 | PWP | 11.0% |

---

## Repository Structure

```
abhilash/
├── Dataset (4).csv                  # Input dataset (10,000 samples)
├── tabnet_regression.py             # Main training & evaluation script
├── tabnet_regression_results.png    # 6-panel result visualization
├── tabnet_predictions.csv           # Actual vs Predicted values (test set)
├── tabnet_model.zip                 # Saved TabNet model weights
└── README.md                        # This file
```

---

## How to Run

```bash
# Install dependencies
pip install pytorch-tabnet scikit-learn pandas numpy matplotlib seaborn

# Run the model
python -X utf8 tabnet_regression.py
```

---

## Visualization

The script generates a 6-panel dashboard saved as `tabnet_regression_results.png`:

1. **Actual vs Predicted** scatter plot
2. **Residuals Plot** (Predicted vs Residuals)
3. **Residual Distribution** histogram
4. **Feature Importance** bar chart (TabNet attention)
5. **Training & Validation Loss** curve
6. **Metrics Summary** panel

---

## References

- Arik, S. O., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI 2021.
- [pytorch-tabnet](https://github.com/dreamquark-ai/tabnet)
