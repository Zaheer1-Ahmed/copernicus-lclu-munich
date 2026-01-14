import rasterio
import numpy as np
from rasterio.plot import show

# Paths to data
FEATURES_PATH = "data/raw/Sentinel2_L2A_Munich_LCLU_ML_ready.tif"
LABELS_PATH = "data/raw/Munich_LCLU_Labels_WorldCover.tif"

def print_raster_info(path, name):
    with rasterio.open(path) as src:
        print(f"\n--- {name} ---")
        print("CRS:", src.crs)
        print("Width x Height:", src.width, "x", src.height)
        print("Resolution:", src.res)
        print("Number of bands:", src.count)
        print("Data type:", src.dtypes)
        print("Bounds:", src.bounds)

        data = src.read(1)
        print("Min:", np.nanmin(data))
        print("Max:", np.nanmax(data))

        return src

# Load and inspect rasters
with rasterio.open(FEATURES_PATH) as feat_src, rasterio.open(LABELS_PATH) as lab_src:
    print_raster_info(FEATURES_PATH, "Sentinel-2 FEATURES")
    print_raster_info(LABELS_PATH, "LCLU LABELS")

    # Alignment checks
    print("\n--- Alignment checks ---")
    print("Same CRS:", feat_src.crs == lab_src.crs)
    print("Same shape:", feat_src.width == lab_src.width and feat_src.height == lab_src.height)
    print("Same transform:", feat_src.transform == lab_src.transform)

    # Read arrays
    X = feat_src.read()      # shape: (bands, height, width)
    y = lab_src.read(1)      # shape: (height, width)

    print("\nFeature array shape:", X.shape)
    print("Label array shape:", y.shape)

    # Check label values
    unique_labels = np.unique(y)
    print("Unique label values:", unique_labels)

    # Count pixels per class
    for val in unique_labels:
        count = np.sum(y == val)
        print(f"Label {val}: {count} pixels")
