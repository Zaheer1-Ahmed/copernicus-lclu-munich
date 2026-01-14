import rasterio
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------------
# Paths
# -----------------------------
GT_PATH = "data/raw/Munich_LCLU_Labels_WorldCover.tif"
PRED_PATH = "outputs/figures/lclu_rf_prediction.tif"

BLOCK_SIZE = 512  # pixels

# -----------------------------
# Open rasters
# -----------------------------
with rasterio.open(GT_PATH) as gt_src, rasterio.open(PRED_PATH) as pr_src:
    gt = gt_src.read(1)
    pr = pr_src.read(1)

height, width = gt.shape

y_true_all = []
y_pred_all = []

# -----------------------------
# Spatial block evaluation
# -----------------------------
for row in range(0, height, BLOCK_SIZE):
    for col in range(0, width, BLOCK_SIZE):
        gt_block = gt[row:row+BLOCK_SIZE, col:col+BLOCK_SIZE]
        pr_block = pr[row:row+BLOCK_SIZE, col:col+BLOCK_SIZE]

        mask = gt_block > 0
        if np.sum(mask) < 1000:
            continue

        y_true_all.append(gt_block[mask])
        y_pred_all.append(pr_block[mask])

y_true_all = np.concatenate(y_true_all)
y_pred_all = np.concatenate(y_pred_all)

# -----------------------------
# Evaluation
# -----------------------------
print("Spatial evaluation — Classification Report:")
print(classification_report(y_true_all, y_pred_all, digits=4))

print("Spatial evaluation — Confusion Matrix:")
print(confusion_matrix(y_true_all, y_pred_all))
