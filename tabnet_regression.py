# -*- coding: utf-8 -*-
"""
============================================================
  TabNet Regression  -  DL Assignment
  Model  : TabNet (Attention-based Deep Learning for Tabular Data)
  Target : Y (regression)
  Goal   : R2 > 0.90, MSE close to 0
============================================================
"""

import os, sys
# Force UTF-8 for stdout on Windows so special characters don't crash
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from pytorch_tabnet.tab_model import TabNetRegressor
import torch

# ── Reproducibility ─────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

SEP = "=" * 60

# ── 1. Load Dataset ──────────────────────────────────────
print(SEP)
print("  TabNet Regression  -  Loading Dataset")
print(SEP)

df = pd.read_csv("Dataset (4).csv")
print(f"\n  Dataset shape   : {df.shape}")
print(f"  Columns         : {df.columns.tolist()}")
print(f"\n  Missing values  :")
print(df.isnull().sum())
print(f"\n  Descriptive statistics:")
print(df.describe().round(4))

# ── 2. Preprocessing ─────────────────────────────────────
target_col   = "Y"
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols].values.astype(np.float32)
y = df[target_col].values.astype(np.float32).reshape(-1, 1)

# 70 / 15 / 15 split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val   = scaler.transform(X_val).astype(np.float32)
X_test  = scaler.transform(X_test).astype(np.float32)

print(f"\n  Train  : {X_train.shape[0]:,} samples")
print(f"  Val    : {X_val.shape[0]:,} samples")
print(f"  Test   : {X_test.shape[0]:,} samples")
print(f"  Feats  : {X_train.shape[1]}")

# ── 3. Build Model ───────────────────────────────────────
print("\n" + SEP)
print("  Building TabNet Regressor")
print(SEP)

model = TabNetRegressor(
    n_d             = 64,
    n_a             = 64,
    n_steps         = 5,
    gamma           = 1.3,
    n_independent   = 2,
    n_shared        = 2,
    lambda_sparse   = 1e-4,
    optimizer_fn    = torch.optim.Adam,
    optimizer_params= dict(lr=2e-3, weight_decay=1e-5),
    scheduler_fn    = torch.optim.lr_scheduler.ReduceLROnPlateau,
    scheduler_params= dict(mode="min", factor=0.5, patience=10, min_lr=1e-6),
    mask_type       = "entmax",
    verbose         = 10,
    seed            = SEED,
    device_name     = "auto",
)

device_str = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
print(f"\n  Device : {device_str}")

# ── 4. Train ─────────────────────────────────────────────
print("\n" + SEP)
print("  Training TabNet  (max 300 epochs, early stop patience=30)")
print(SEP)

model.fit(
    X_train          = X_train,
    y_train          = y_train,
    eval_set         = [(X_val, y_val)],
    eval_name        = ["val"],
    eval_metric      = ["mse"],
    max_epochs       = 300,
    patience         = 30,
    batch_size       = 1024,
    virtual_batch_size = 256,
    num_workers      = 0,
    drop_last        = False,
)

print("\n  [OK] Training complete!")

# ── 5. Evaluate ──────────────────────────────────────────
print("\n" + SEP)
print("  Evaluating on Test Set")
print(SEP)

y_pred = model.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = float(np.sqrt(mse))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print("\n  +-------------------------------+")
print("  |  TabNet Regression Results    |")
print("  +-------------------------------+")
print(f"  |  MSE   : {mse:>18.6f}  |")
print(f"  |  RMSE  : {rmse:>18.6f}  |")
print(f"  |  MAE   : {mae:>18.6f}  |")
print(f"  |  R2    : {r2:>18.6f}  |")
print("  +-------------------------------+")

if r2 > 0.90:
    print(f"\n  [GOAL ACHIEVED]  R2 = {r2:.4f} > 0.90  (MSE = {mse:.6f})")
else:
    print(f"\n  [WARNING]  R2 = {r2:.4f}  -  below target 0.90")

# ── 6. Feature Importance ────────────────────────────────
feat_df = pd.DataFrame({
    "Feature"   : feature_cols,
    "Importance": model.feature_importances_,
}).sort_values("Importance", ascending=False).reset_index(drop=True)

print("\n  Feature Importances (TabNet Attention):")
print(feat_df.to_string(index=False))

# ── 7. Plots ─────────────────────────────────────────────
print("\n  Generating result plots ...")

residuals = y_test.flatten() - y_pred.flatten()
palette   = ["#6C63FF", "#FF6584", "#43E97B", "#38F9D7", "#F5A623"]

plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor("#0f0f1a")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35)

def dark_ax(ax, spine_color):
    ax.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor(spine_color)

# Plot 1 - Actual vs Predicted
ax1 = fig.add_subplot(gs[0, 0])
dark_ax(ax1, "#6C63FF")
ax1.scatter(y_test.flatten(), y_pred.flatten(),
            alpha=0.35, s=12, color="#6C63FF", edgecolors="none")
lims = [float(min(y_test.min(), y_pred.min())),
        float(max(y_test.max(), y_pred.max()))]
ax1.plot(lims, lims, "r--", lw=1.5, label="Perfect fit")
ax1.set_xlabel("Actual Y",    color="white")
ax1.set_ylabel("Predicted Y", color="white")
ax1.set_title(f"Actual vs Predicted\nR2 = {r2:.4f}",
              color="white", fontsize=12, fontweight="bold")
ax1.legend(facecolor="#1a1a2e", labelcolor="white")

# Plot 2 - Residuals
ax2 = fig.add_subplot(gs[0, 1])
dark_ax(ax2, "#FF6584")
ax2.scatter(y_pred.flatten(), residuals,
            alpha=0.35, s=12, color="#FF6584", edgecolors="none")
ax2.axhline(0, color="white", lw=1.2, ls="--")
ax2.set_xlabel("Predicted Y", color="white")
ax2.set_ylabel("Residuals",   color="white")
ax2.set_title("Residuals Plot", color="white", fontsize=12, fontweight="bold")

# Plot 3 - Residual distribution
ax3 = fig.add_subplot(gs[0, 2])
dark_ax(ax3, "#43E97B")
ax3.hist(residuals, bins=50, color="#43E97B", edgecolor="none", alpha=0.85)
ax3.set_xlabel("Residual Value", color="white")
ax3.set_ylabel("Frequency",      color="white")
ax3.set_title("Residual Distribution", color="white", fontsize=12, fontweight="bold")

# Plot 4 - Feature Importance
ax4 = fig.add_subplot(gs[1, 0])
dark_ax(ax4, "#38F9D7")
colors_fi = [palette[i % len(palette)] for i in range(len(feat_df))]
ax4.barh(feat_df["Feature"], feat_df["Importance"],
         color=colors_fi, edgecolor="none")
ax4.set_xlabel("Importance Score", color="white")
ax4.set_title("Feature Importance (TabNet)", color="white",
              fontsize=12, fontweight="bold")
ax4.invert_yaxis()

# Plot 5 - Loss curve
ax5 = fig.add_subplot(gs[1, 1])
dark_ax(ax5, "#6C63FF")
ax5.plot(model.history["loss"],    color="#6C63FF", lw=1.8, label="Train Loss")
ax5.plot(model.history["val_mse"], color="#FF6584", lw=1.8, label="Val MSE", ls="--")
ax5.set_xlabel("Epoch",       color="white")
ax5.set_ylabel("Loss / MSE",  color="white")
ax5.set_title("Training & Validation Loss", color="white",
              fontsize=12, fontweight="bold")
ax5.legend(facecolor="#1a1a2e", labelcolor="white")

# Plot 6 - Metrics summary text
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor("#1a1a2e")
ax6.axis("off")
summary = (
    "   TabNet Regression Summary   \n"
    "================================\n\n"
    f"  MSE            : {mse:.6f}\n"
    f"  RMSE           : {rmse:.6f}\n"
    f"  MAE            : {mae:.6f}\n"
    f"  R2 Score       : {r2:.6f}\n\n"
    "================================\n"
    f"  Train samples  : {X_train.shape[0]:,}\n"
    f"  Val samples    : {X_val.shape[0]:,}\n"
    f"  Test samples   : {X_test.shape[0]:,}\n"
    f"  Features       : {X_train.shape[1]}\n"
    f"  Device         : {device_str}\n"
)
ax6.text(0.05, 0.95, summary,
         transform=ax6.transAxes,
         fontsize=11, verticalalignment="top", fontfamily="monospace",
         color="white",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#16213e",
                   edgecolor="#6C63FF", linewidth=1.5))
ax6.set_title("Summary", color="white", fontsize=12, fontweight="bold")

fig.suptitle("TabNet Deep Learning  -  Regression Analysis",
             fontsize=16, fontweight="bold", color="white", y=0.98)

out_png = "tabnet_regression_results.png"
plt.savefig(out_png, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"  [PLOT] Saved -> {out_png}")

# ── 8. Save Predictions CSV ──────────────────────────────
pd.DataFrame({
    "Actual_Y"   : y_test.flatten(),
    "Predicted_Y": y_pred.flatten(),
    "Residual"   : residuals,
}).to_csv("tabnet_predictions.csv", index=False)
print("  [CSV]  Saved -> tabnet_predictions.csv")

# ── 9. Save Model ────────────────────────────────────────
model.save_model("tabnet_model")
print("  [MDL]  Saved -> tabnet_model.zip")

# ── Final Summary ────────────────────────────────────────
print("\n" + SEP)
print("  TabNet Regression  ---  DONE!")
print(f"  R2 Score = {r2:.4f}   |   MSE = {mse:.6f}   |   RMSE = {rmse:.6f}")
if r2 > 0.90:
    print("  >>> GOAL ACHIEVED: R2 > 0.90 <<<")
print(SEP)
