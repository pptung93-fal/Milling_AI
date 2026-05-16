import scipy.io
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# =========================
# DEVICE
# =========================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Run this file with: py -3.12 Test.py")

device = torch.device("cuda")
print("Device:", device)
print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)

# =========================
# LOAD DATA
# =========================

mat_file = r"C:\Users\Admin\OneDrive\Desktop\VinIF code\data_150126_7_9.mat"

print("Loading data...")
data = scipy.io.loadmat(mat_file)

Input = data["Input"]
Output = data["Output"]

X = Input.T
Y = Output.T

print("X shape:", X.shape)
print("Y shape:", Y.shape)

# =========================
# SPLIT + NORMALIZE
# =========================

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

X_train = X_train[:100, :]
Y_train = Y_train[:100, :]

X_test = X_train.copy()
Y_test = Y_train.copy()
# =========================
# NORMALIZATION
# =========================

scaler_X = StandardScaler()


X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

# Reshape Y: N x 1080 -> N x 360 x 3
Y_train_3d = Y_train.reshape(-1, 360, 3)
Y_test_3d = Y_test.reshape(-1, 360, 3)

# Tính mean/std riêng cho Fx, Fy, Fz
Y_mean = Y_train_3d.mean(axis=(0, 1), keepdims=True)
Y_std = Y_train_3d.std(axis=(0, 1), keepdims=True) + 1e-8

Y_train_3d = (Y_train_3d - Y_mean) / Y_std
Y_test_3d = (Y_test_3d - Y_mean) / Y_std

Y_train = Y_train_3d.reshape(-1, 1080)
Y_test = Y_test_3d.reshape(-1, 1080)

X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
Y_test = torch.tensor(Y_test, dtype=torch.float32).to(device)

train_dataset = TensorDataset(X_train, Y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=512,
    shuffle=True,
    pin_memory=True
)

# =========================
# TCN BLOCK
# =========================

class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )

        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)

        self.residual = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):
        y = self.conv1(x)
        y = y[:, :, :x.shape[2]]
        y = self.bn1(y)
        y = self.relu(y)
        y = self.dropout(y)

        y = self.conv2(y)
        y = y[:, :, :x.shape[2]]
        y = self.bn2(y)

        res = self.residual(x)

        y = self.relu(y + res)

        return y

# =========================
# MODEL
# =========================

class ForceTCNModel(nn.Module):
    def __init__(self, n_input=15, latent_dim=64, n_angle=360, n_harmonic=4):
        super().__init__()

        self.n_angle = n_angle
        self.n_harmonic = n_harmonic

        self.encoder = nn.Sequential(
            nn.Linear(n_input, 128),
            nn.LayerNorm(128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.ReLU(),

            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU()
        )

        tcn_input_dim = latent_dim + 2 * n_harmonic

        self.tcn = nn.Sequential(
            TCNBlock(tcn_input_dim, 128, dilation=1),
            TCNBlock(128, 128, dilation=2),
            TCNBlock(128, 128, dilation=4),
            TCNBlock(128, 128, dilation=8),
        )

        self.head = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(32, 3, kernel_size=1)
        )

    def forward(self, x):
        batch_size = x.shape[0]

        z = self.encoder(x)

        theta = torch.linspace(
            0,
            2 * torch.pi,
            self.n_angle,
            device=x.device
        )

        angle_list = []
        for k in range(1, self.n_harmonic + 1):
            angle_list.append(torch.sin(k * theta))
            angle_list.append(torch.cos(k * theta))

        angle_embed = torch.stack(angle_list, dim=1)
        angle_embed = angle_embed.unsqueeze(0).repeat(batch_size, 1, 1)

        z_repeat = z.unsqueeze(1).repeat(1, self.n_angle, 1)

        h = torch.cat([z_repeat, angle_embed], dim=2)
        h = h.permute(0, 2, 1)

        y = self.tcn(h)
        y = self.head(y)

        y = y.permute(0, 2, 1)
        y = y.reshape(batch_size, 1080)

        return y

# =========================
# TRAINING SETUP
# =========================

model = ForceTCNModel().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=15
)

epochs = 500

best_loss = float("inf")
patience = 30
counter = 0

# =========================
# TRAINING LOOP
# =========================

print("Start training...")

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for xb, yb in train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        pred = model(xb)
        pred = model(xb)

       # =========================
        # MAIN WAVEFORM LOSS
        # =========================

        loss_main = criterion(pred, yb)

        # =========================
        # DERIVATIVE LOSS
        # =========================

        dy_pred = pred[:, 1:] - pred[:, :-1]
        dy_true = yb[:, 1:] - yb[:, :-1]

        loss_slope = criterion(dy_pred, dy_true)

        # =========================
        # PEAK LOSS
        # =========================

        peak_pred = torch.max(pred, dim=1).values
        peak_true = torch.max(yb, dim=1).values

        loss_peak = criterion(peak_pred, peak_true)

        # =========================
        # TOTAL LOSS
        # =========================

        loss = (
            loss_main
            + 0.02 * loss_slope
            + 0.02 * loss_peak
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    model.eval()

    with torch.no_grad():
        test_pred = model(X_test)
        test_loss = criterion(test_pred, Y_test).item()

    scheduler.step(test_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch+1:03d}/{epochs} | "
        f"Train Loss = {avg_train_loss:.6f} | "
        f"Test Loss = {test_loss:.6f} | "
        f"LR = {current_lr:.2e}"
    )


# =========================
# LOAD BEST MODEL
# =========================


model.eval()

# =========================
# PREDICTION
# =========================

with torch.no_grad():
    Y_pred = model(X_test)

Y_pred_np = Y_pred.cpu().numpy()
Y_test_np = Y_test.cpu().numpy()

Y_pred_3d = Y_pred_np.reshape(-1, 360, 3)
Y_test_3d = Y_test_np.reshape(-1, 360, 3)

Y_pred_real = Y_pred_3d * Y_std + Y_mean
Y_test_real = Y_test_3d * Y_std + Y_mean

Y_pred_real = Y_pred_real.reshape(-1, 1080)
Y_test_real = Y_test_real.reshape(-1, 1080)

# =========================
# PLOT MULTIPLE SAMPLES
# =========================

sample_list = [0, 5, 10]

theta = np.arange(360)

fig, axes = plt.subplots(3, 3, figsize=(18, 10))

for col, sample_id in enumerate(sample_list):

    y_true = Y_test_real[sample_id, :]
    y_pred = Y_pred_real[sample_id, :]

    y_true_reshaped = y_true.reshape(360, 3)
    y_pred_reshaped = y_pred.reshape(360, 3)

    Fx_true = y_true_reshaped[:, 0]
    Fy_true = y_true_reshaped[:, 1]
    Fz_true = y_true_reshaped[:, 2]

    Fx_pred = y_pred_reshaped[:, 0]
    Fy_pred = y_pred_reshaped[:, 1]
    Fz_pred = y_pred_reshaped[:, 2]

    # =====================
    # Fx
    # =====================

    axes[0, col].plot(theta, Fx_true, label="Fx true")
    axes[0, col].plot(theta, Fx_pred, label="Fx pred")

    axes[0, col].set_title(f"Sample {sample_id} - Fx")
    axes[0, col].set_ylabel("Fx")
    axes[0, col].grid()

    # =====================
    # Fy
    # =====================

    axes[1, col].plot(theta, Fy_true, label="Fy true")
    axes[1, col].plot(theta, Fy_pred, label="Fy pred")

    axes[1, col].set_title(f"Sample {sample_id} - Fy")
    axes[1, col].set_ylabel("Fy")
    axes[1, col].grid()

    # =====================
    # Fz
    # =====================

    axes[2, col].plot(theta, Fz_true, label="Fz true")
    axes[2, col].plot(theta, Fz_pred, label="Fz pred")

    axes[2, col].set_title(f"Sample {sample_id} - Fz")
    axes[2, col].set_ylabel("Fz")
    axes[2, col].set_xlabel("Tool rotation angle (degree)")
    axes[2, col].grid()

# legend only once
axes[0, 0].legend()
axes[1, 0].legend()
axes[2, 0].legend()

plt.tight_layout()
plt.show()
theta = np.arange(360)

plt.figure(figsize=(12, 8))

plt.subplot(3, 1, 1)
plt.plot(theta, Fx_true, label="Fx true")
plt.plot(theta, Fx_pred, label="Fx pred")
plt.ylabel("Fx")
plt.legend()
plt.grid()

plt.subplot(3, 1, 2)
plt.plot(theta, Fy_true, label="Fy true")
plt.plot(theta, Fy_pred, label="Fy pred")
plt.ylabel("Fy")
plt.legend()
plt.grid()

plt.subplot(3, 1, 3)
plt.plot(theta, Fz_true, label="Fz true")
plt.plot(theta, Fz_pred, label="Fz pred")
plt.xlabel("Tool rotation angle (degree)")
plt.ylabel("Fz")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()

# =========================
# SAVE FINAL MODEL
# =========================

torch.save(model.state_dict(), "best_force_tcn_small_cuda_model.pth")

print("Training finished.")
print("Best model saved as best_force_tcn_cuda_model.pth")
print("Final model saved as force_tcn_harmonic_cuda_model.pth")