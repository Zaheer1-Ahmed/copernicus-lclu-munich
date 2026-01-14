import rasterio
import numpy as np
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
FEATURES_PATH = Path("data/raw/Sentinel2_L2A_Munich_LCLU_ML_ready.tif")
LABELS_PATH = Path("data/raw/Munich_LCLU_Labels_WorldCover.tif")
OUT_DIR = Path("data/processed/patches")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Patch parameters
# -----------------------------
PATCH_SIZE = 32
STRIDE = 32
MIN_VALID_RATIO = 0.5  # at least 50% valid labels

# -----------------------------
# Load rasters
# -----------------------------
with rasterio.open(FEATURES_PATH) as fsrc:
    X = fsrc.read()  # (bands, H, W)

with rasterio.open(LABELS_PATH) as lsrc:
    y = lsrc.read(1)  # (H, W)

bands, height, width = X.shape
print("Feature raster shape:", X.shape)
print("Label raster shape:", y.shape)

X_patches = []
y_patches = []

# -----------------------------
# Patch extraction
# -----------------------------
for row in range(0, height - PATCH_SIZE + 1, STRIDE):
    for col in range(0, width - PATCH_SIZE + 1, STRIDE):

        X_patch = X[:, row:row+PATCH_SIZE, col:col+PATCH_SIZE]
        y_patch = y[row:row+PATCH_SIZE, col:col+PATCH_SIZE]

        valid_mask = y_patch > 0
        valid_ratio = np.sum(valid_mask) / (PATCH_SIZE * PATCH_SIZE)

        if valid_ratio < MIN_VALID_RATIO:
            continue

        X_patches.append(X_patch)
        y_patches.append(y_patch)

X_patches = np.array(X_patches, dtype=np.float32)
y_patches = np.array(y_patches, dtype=np.uint8)

print("Extracted patches:")
print("  X:", X_patches.shape)
print("  y:", y_patches.shape)

# -----------------------------
# Save patches
# -----------------------------
np.save(OUT_DIR / "X_patches.npy", X_patches)
np.save(OUT_DIR / "y_patches.npy", y_patches)

print("Saved patches to:", OUT_DIR)
