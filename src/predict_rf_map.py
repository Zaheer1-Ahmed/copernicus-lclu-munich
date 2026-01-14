import rasterio
import numpy as np
import joblib
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
FEATURES_PATH = Path("data/raw/Sentinel2_L2A_Munich_LCLU_ML_ready.tif")
MODEL_PATH = Path("outputs/models/rf_lclu_baseline.joblib")
OUT_PATH = Path("outputs/figures/lclu_rf_prediction.tif")

# -----------------------------
# Load model
# -----------------------------
rf = joblib.load(MODEL_PATH)
print("Random Forest model loaded.")

# -----------------------------
# Open feature raster
# -----------------------------
with rasterio.open(FEATURES_PATH) as src:
    profile = src.profile
    width = src.width
    height = src.height
    transform = src.transform

    # Update output profile
    profile.update(
        count=1,
        dtype=rasterio.uint8,
        compress="lzw"
    )

    # Create output raster
    with rasterio.open(OUT_PATH, "w", **profile) as dst:
        print("Running prediction tile by tile...")

        block_h, block_w = src.block_shapes[0]

        for row in range(0, height, block_h):
            for col in range(0, width, block_w):
                win = rasterio.windows.Window(
                    col_off=col,
                    row_off=row,
                    width=min(block_w, width - col),
                    height=min(block_h, height - row)
                )

                X_block = src.read(window=win)  # (bands, h, w)

                # Reshape for prediction
                bands, h, w = X_block.shape
                X_flat = X_block.reshape(bands, -1).T

                # Predict
                y_pred = rf.predict(X_flat)

                # Reshape back to raster block
                y_block = y_pred.reshape(h, w).astype(np.uint8)

                # Write block
                dst.write(y_block, 1, window=win)

        print("Prediction finished.")

print("Saved LCLU prediction map to:", OUT_PATH)
