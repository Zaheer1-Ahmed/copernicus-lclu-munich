import rasterio
import numpy as np
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
FEATURES_PATH = Path("data/raw/Sentinel2_L2A_Munich_LCLU_ML_ready.tif")
LABELS_PATH   = Path("data/raw/Munich_LCLU_Labels_WorldCover.tif")
OUT_DIR       = Path("data/processed")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Load rasters
# -----------------------------
with rasterio.open(FEATURES_PATH) as fsrc:
    X = fsrc.read()              # (bands, H, W)
    profile = fsrc.profile

with rasterio.open(LABELS_PATH) as lsrc:
    y = lsrc.read(1)             # (H, W)

print("Loaded features shape:", X.shape)
print("Loaded labels shape:", y.shape)

# -----------------------------
# Mask invalid labels
# -----------------------------
mask = y > 0

X_masked = X[:, mask].T          # (n_pixels, n_features)
y_masked = y[mask]               # (n_pixels,)

print("After masking:")
print("  Features:", X_masked.shape)
print("  Labels:", y_masked.shape)
print("  Classes:", np.unique(y_masked))

# -----------------------------
# Save ML-ready arrays
# -----------------------------
np.save(OUT_DIR / "X_features.npy", X_masked)
np.save(OUT_DIR / "y_labels.npy", y_masked)

print("Saved processed training data to:", OUT_DIR)
