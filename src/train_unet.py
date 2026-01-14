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
BATCH_SIZE = 8
EPOCHS = 12
LR = 5e-4          # LOWER LR for U-Net (important)
NUM_CLASSES = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load data
# -----------------------------
X = np.load(PATCH_DIR / "X_patches.npy")
y = np.load(PATCH_DIR / "y_patches.npy")

# Remove empty patches
valid_mask = np.any(y > 0, axis=(1, 2))
X = X[valid_mask]
y = y[valid_mask]

# Train/val split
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
    drop_last=True
)

val_loader = DataLoader(
    LCLUDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    drop_last=True
)

# -----------------------------
# U-Net blocks
# -----------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()

        self.enc1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(64, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        self.out = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out(d1)

model = UNet(5, NUM_CLASSES).to(DEVICE)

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
            continue

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        steps += 1

    train_loss /= max(steps, 1)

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

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )

# -----------------------------
# Save model
# -----------------------------
OUT_MODEL = Path("outputs/models/unet_lclu.pth")
OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), OUT_MODEL)

print("U-Net model saved to:", OUT_MODEL)
