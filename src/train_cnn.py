import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from pathlib import Path

# -----------------------------
# Configuration
# -----------------------------
PATCH_DIR = Path("data/processed/patches")
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-3
NUM_CLASSES = 6   # 0–5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load data
# -----------------------------
X = np.load(PATCH_DIR / "X_patches.npy")  # (N, C, H, W)
y = np.load(PATCH_DIR / "y_patches.npy")  # (N, H, W)

print("Loaded patches:", X.shape, y.shape)

# -----------------------------
# Remove empty-label patches (CRITICAL)
# -----------------------------
valid_patch_mask = np.any(y > 0, axis=(1, 2))
X = X[valid_patch_mask]
y = y[valid_patch_mask]

print("After removing empty patches:", X.shape, y.shape)

# -----------------------------
# Train / validation split
# -----------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Dataset
# -----------------------------
class LCLUDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(
    LCLUDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True  # IMPORTANT
)

val_loader = DataLoader(
    LCLUDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    drop_last=True
)

# -----------------------------
# CNN model
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Conv2d(128, num_classes, 1)

    def forward(self, x):
        return self.classifier(self.encoder(x))

model = SimpleCNN(5, NUM_CLASSES).to(DEVICE)

# -----------------------------
# Loss + optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = optim.Adam(model.parameters(), lr=LR)

# -----------------------------
# Training loop (NaN-safe)
# -----------------------------
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    steps = 0

    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)

        if torch.isnan(loss):
            continue  # safety guard

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        steps += 1

    train_loss /= max(steps, 1)

    # Validation
    model.eval()
    val_loss = 0.0
    steps = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            out = model(xb)
            loss = criterion(out, yb)

            if torch.isnan(loss):
                continue

            val_loss += loss.item()
            steps += 1

    val_loss /= max(steps, 1)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

# -----------------------------
# Save model
# -----------------------------
OUT_MODEL = Path("outputs/models/cnn_lclu_baseline.pth")
OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), OUT_MODEL)

print("CNN model saved to:", OUT_MODEL)
