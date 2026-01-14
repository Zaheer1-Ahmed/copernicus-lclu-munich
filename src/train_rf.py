import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# -----------------------------
# Paths
# -----------------------------
DATA_DIR = Path("data/processed")
OUT_DIR = Path("outputs/models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

X = np.load(DATA_DIR / "X_features.npy")
y = np.load(DATA_DIR / "y_labels.npy")

print("Loaded full dataset:", X.shape)

# -----------------------------
# Stratified subsampling
# -----------------------------
SAMPLES_PER_CLASS = 100_000  # adjust if needed

X_sub = []
y_sub = []

rng = np.random.default_rng(42)

for cls in np.unique(y):
    idx = np.where(y == cls)[0]
    n = min(SAMPLES_PER_CLASS, len(idx))
    sampled_idx = rng.choice(idx, size=n, replace=False)

    X_sub.append(X[sampled_idx])
    y_sub.append(y[sampled_idx])

X_sub = np.vstack(X_sub)
y_sub = np.hstack(y_sub)

print("Subsampled dataset:", X_sub.shape)
print("Class distribution:", {c: np.sum(y_sub == c) for c in np.unique(y_sub)})

# -----------------------------
# Train / test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_sub,
    y_sub,
    test_size=0.2,
    random_state=42,
    stratify=y_sub
)

# -----------------------------
# Random Forest
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=150,
    max_depth=None,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced"
)

print("Training Random Forest...")
rf.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
y_pred = rf.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# Save model
# -----------------------------
joblib.dump(rf, OUT_DIR / "rf_lclu_baseline.joblib")
print("Model saved.")
