import joblib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH = Path("outputs/models/rf_lclu_baseline.joblib")
FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Load model
# -----------------------------
rf = joblib.load(MODEL_PATH)

# Feature names (order must match training data)
feature_names = ["B2 (Blue)", "B3 (Green)", "B4 (Red)", "B8 (NIR)", "NDVI"]

importances = rf.feature_importances_

# -----------------------------
# Sort by importance
# -----------------------------
indices = np.argsort(importances)[::-1]
sorted_features = [feature_names[i] for i in indices]
sorted_importances = importances[indices]

# -----------------------------
# Print to console
# -----------------------------
print("Random Forest Feature Importance:")
for f, imp in zip(sorted_features, sorted_importances):
    print(f"{f:12s}: {imp:.4f}")

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(8, 5))
plt.bar(sorted_features, sorted_importances)
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.title("Random Forest Feature Importance (LCLU Classification)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

# Save figure
out_path = FIG_DIR / "rf_feature_importance.png"
plt.savefig(out_path, dpi=200)
plt.close()

print("Feature importance plot saved to:", out_path)
