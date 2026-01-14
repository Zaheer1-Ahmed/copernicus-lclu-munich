# Copernicus LCLU Classification for Munich (Sentinel-2)

## Overview
This project implements an end-to-end **Land Cover / Land Use (LCLU)** classification workflow for the Munich region using **Sentinel-2 Level-2A** imagery and Copernicus-aligned reference labels.  
The pipeline is designed to reflect **Copernicus downstream service practices**, covering data preparation, machine learning and deep learning models, spatial evaluation, and multi-level quality control.

The project is intentionally structured as a **production-oriented EO workflow**, not just a model experiment.

---

## Data
**Input features**
- Sentinel-2 L2A (10 m resolution)
- Bands: **B2 (Blue), B3 (Green), B4 (Red), B8 (NIR)**
- Derived index: **NDVI**
- Projection: **EPSG:32632 (UTM Zone 32N)**

**Reference labels**
- Copernicus WorldCover–based LCLU labels
- Classes:
  1. Urban  
  2. Vegetation  
  3. Forest  
  4. Water  
  5. Agriculture  
- Background (0) ignored during training and evaluation

---

## Methods

### Machine Learning
- **Random Forest** pixel-wise classification
- Feature importance analysis for interpretability
- Full-scene inference to generate an LCLU raster product

### Deep Learning
- **CNN baseline** trained on fixed-size image patches
- **U-Net segmentation model** with skip connections for improved spatial consistency
- Patch-based training with background masking

### Evaluation
- Pixel-random evaluation for baseline comparison
- **Spatial block validation** to assess spatial generalization (deployment-realistic)

---

## Quality Control (Copernicus-aligned)

Quality control was implemented at three levels:

### 1. Thematic QC
- Confusion matrices and class-wise accuracy
- Identification of systematic class confusions
- Comparison against Copernicus WorldCover-derived reference data

### 2. Geometric QC
- Validation of polygon topology after raster-to-vector conversion
- Detection of invalid geometries
- Identification of sliver polygons below a minimum mapping unit
- Checks for overlaps and spatial gaps

### 3. Semantic QC
- Rule-based checks for implausible class configurations  
  (e.g. Urban areas fully enclosed by Water)
- Consistency checks for spatial patterns and class adjacency

This QC framework directly mirrors practices used in **Copernicus LCLU downstream services**.

---

## Results (Summary)
- Random Forest provides a strong, interpretable baseline
- CNN improves spatial pattern learning over pixel-wise ML
- **U-Net delivers the best segmentation quality and boundary delineation**
- Spatial validation reveals realistic class-wise behavior, particularly for heterogeneous vegetation classes

---

## Project Structure
copernicus-lclu-ml-dl/
├── data/
│ ├── raw/
│ └── processed/
├── src/
│ ├── prepare_training_data.py
│ ├── train_rf.py
│ ├── predict_rf_map.py
│ ├── evaluate_spatial_blocks.py
│ ├── extract_patches.py
│ ├── train_cnn.py
│ └── train_unet.py
├── outputs/
│ ├── models/
│ └── figures/
├── requirements.txt
└── README.md


---

## Key Skills Demonstrated
- Copernicus Earth Observation workflows  
- Raster data processing and feature engineering  
- Machine learning and deep learning for EO  
- Spatially robust model evaluation  
- Thematic, geometric, and semantic quality control  
- Production-oriented inference pipelines  

---

## One-sentence summary
An end-to-end Copernicus-style LCLU classification pipeline for Sentinel-2 data, comparing Random Forest, CNN, and U-Net models with spatial validation and multi-level quality control for the Munich region.
