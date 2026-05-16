import scipy.io
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# =========================================================
# DEVICE
# =========================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

device = torch.device("cuda")

print("Device :", device)
print("GPU    :", torch.cuda.get_device_name(0))
print("Torch  :", torch.__version__)

# =========================================================
# LOAD DATA
# =========================================================

mat_file = r"C:\Users\Admin\OneDrive\Desktop\VinIF code\data_150126_7_9.mat"

data = scipy.io.loadmat(mat_file)

Input = data["Input"]      # 15 x Nsample
Output = data["Output"]    # 1080 x Nsample

X_raw = Input.T
Y_raw = Output.T

print("X shape:", X_raw.shape)
print("Y shape:", Y_raw.shape)

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train_raw, X_test_raw, Y_train_raw, Y_test_raw = train_test_split(
    X_raw,
    Y_raw,
    test_size=0.2,
    random_state=42
)

# =========================================================
# USE SMALL DATASET
# =========================================================

X_train_raw = X_train_raw[:1000]
Y_train_raw = Y_train_raw[:1000]

X_test_raw = X_test_raw[:20]
Y_test_raw = Y_test_raw[:20]

print("Train:", X_train_raw.shape, Y_train_raw.shape)
print("Test :", X_test_raw.shape, Y_test_raw.shape)

# =========================================================
# NORMALIZE INPUT ONLY
# =========================================================

scaler_X = StandardScaler()

X_train = scaler_X.fit_transform(X_train_raw)
X_test = scaler_X.transform(X_test_raw)

# =========================================================
# SCALE OUTPUT FORCE
# =========================================================
# MATLAB format:
# [Fx1,Fy1,Fz1,Fx2,Fy2,Fz2,...]
# reshape -> N x 360 x 3
# =========================================================

Y_train = Y_train_raw.reshape(-1, 360, 3)
Y_test = Y_test_raw.reshape(-1, 360, 3)

# Manual physical scale
# chỉnh lại nếu force thực tế khác nhiều
Y_scale = np.array([100.0, 500.0, 50.0]).reshape(1, 1, 3)

Y_train = Y_train / Y_scale
Y_test = Y_test / Y_scale

# =========================================================
# TORCH TENSOR
# =========================================================

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

X_train_raw_tensor = torch.tensor(X_train_raw, dtype=torch.float32)
X_test_raw_tensor = torch.tensor(X_test_raw, dtype=torch.float32).to(device)

Y_train = torch.tensor(Y_train, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.float32).to(device)

train_dataset = TensorDataset(
    X_train,
    X_train_raw_tensor,
    Y_train
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    pin_memory=True
)

# =========================================================
# PHYSICS-INFORMED FORCE MODEL
# =========================================================

class PhysicsForceNet(nn.Module):

    def __init__(self):
        super().__init__()

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(15, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU()
        )

        # Unknowns:
        # eta_s, phi_n, Ratio
        self.param_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

        # dFs(theta), 360 points
        self.dFs_head = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 360)
        )

    def forward(self, x_norm, x_raw):

        batch_size = x_norm.shape[0]

        # =================================================
        # Raw physical inputs
        # Input = [N; lamda_s; gamma_n; r; fm; omega; A; B; C; m; n; f0; p; ap; aw]
        # =================================================

        N = x_raw[:, 0]
        lambda_s_deg = x_raw[:, 1]
        r = x_raw[:, 3]
        ap = x_raw[:, 13]

        # =================================================
        # Encoder
        # =================================================

        h = self.encoder(x_norm)

        # =================================================
        # Unknown parameters
        # =================================================

        params = self.param_head(h)

        raw_eta = params[:, 0]
        raw_phi = params[:, 1]
        raw_ratio = params[:, 2]

        # eta_s: 0 -> 60 degree
        eta_s_deg = 60.0 * torch.sigmoid(raw_eta)

        # phi_n: 5 -> 80 degree
        phi_n_deg = 5.0 + 75.0 * torch.sigmoid(raw_phi)

        # Ratio positive: 0.05 -> 2.05
        Ratio = 0.05 + 2.0 * torch.sigmoid(raw_ratio)

        # =================================================
        # dFs(theta)
        # =================================================

        dFs_wave = self.dFs_head(h)     # batch x 360

        # Vì target force đã chia Y_scale,
        # dFs cũng học trong normalized force scale.

        theta_deg = torch.arange(
            0,
            360,
            device=x_norm.device
        ).float()

        dz = 0.0005

        Fx_list = []
        Fy_list = []
        Fz_list = []

        # =================================================
        # Loop over batch
        # =================================================

        for b in range(batch_size):

            N_b = int(torch.round(N[b]).item())
            N_b = max(1, N_b)

            lambda_s_b = lambda_s_deg[b]
            r_b = r[b]
            ap_b = ap[b]

            eta_b = eta_s_deg[b]
            phi_b = phi_n_deg[b]
            ratio_b = Ratio[b]

            K = max(1, int(ap_b.item() / dz))

            eta_rad = torch.deg2rad(eta_b)
            phi_rad = torch.deg2rad(phi_b)
            lambda_rad = torch.deg2rad(lambda_s_b)

            dFs = dFs_wave[b]
            dFns = ratio_b * dFs

            Fx = torch.zeros(360, device=x_norm.device)
            Fy = torch.zeros(360, device=x_norm.device)
            Fz = torch.zeros(360, device=x_norm.device)

            for tooth in range(N_b):

                for j in range(K):

                    z = j * dz

                    phi_js_deg = (
                        theta_deg
                        - 180.0 * z * torch.tan(lambda_rad) / (torch.pi * r_b)
                        + tooth * 2.0 * 180.0 / N_b
                    )

                    phi_js_rad = torch.deg2rad(phi_js_deg)

                    # =========================
                    # TrM1
                    # =========================

                    a11 = (
                        torch.cos(eta_rad)
                        * torch.cos(phi_rad)
                        * torch.cos(lambda_rad)
                        + torch.sin(eta_rad)
                        * torch.sin(lambda_rad)
                    )

                    a12 = (
                        torch.sin(phi_rad)
                        * torch.cos(lambda_rad)
                    )

                    a21 = (
                        torch.cos(eta_rad)
                        * torch.cos(phi_rad)
                        * torch.sin(lambda_rad)
                        - torch.sin(eta_rad)
                        * torch.cos(lambda_rad)
                    )

                    a22 = (
                        torch.sin(phi_rad)
                        * torch.sin(lambda_rad)
                    )

                    a31 = (
                        -torch.cos(eta_rad)
                        * torch.sin(phi_rad)
                    )

                    a32 = torch.cos(phi_rad)

                    U1 = a11 * dFs + a12 * dFns
                    U2 = a21 * dFs + a22 * dFns
                    U3 = a31 * dFs + a32 * dFns

                    # =========================
                    # TrM2
                    # =========================

                    dFx = (
                        torch.cos(phi_js_rad) * U1
                        - torch.sin(phi_js_rad) * U2
                    )

                    dFy = (
                        torch.sin(phi_js_rad) * U1
                        + torch.cos(phi_js_rad) * U2
                    )

                    dFz = U3

                    Fx = Fx + dFx
                    Fy = Fy + dFy
                    Fz = Fz + dFz

            Fx_list.append(Fx)
            Fy_list.append(Fy)
            Fz_list.append(Fz)

        Fx_total = torch.stack(Fx_list, dim=0)
        Fy_total = torch.stack(Fy_list, dim=0)
        Fz_total = torch.stack(Fz_list, dim=0)

        y = torch.stack(
            [Fx_total, Fy_total, Fz_total],
            dim=2
        )

        return y, eta_s_deg, phi_n_deg, Ratio

# =========================================================
# MODEL
# =========================================================

model = PhysicsForceNet().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-5,
    weight_decay=1e-5
)

# =========================================================
# TRAINING
# =========================================================

epochs = 100
best_loss = float("inf")

print("Start training...")

for epoch in range(epochs):

    model.train()
    total_loss = 0.0

    for xb_norm, xb_raw, yb in train_loader:

        xb_norm = xb_norm.to(device, non_blocking=True)
        xb_raw = xb_raw.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        pred, eta_pred, phi_pred, ratio_pred = model(
            xb_norm,
            xb_raw
        )

        loss_fx = criterion(pred[:, :, 0], yb[:, :, 0])
        loss_fy = criterion(pred[:, :, 1], yb[:, :, 1])
        loss_fz = criterion(pred[:, :, 2], yb[:, :, 2])

        loss_force = (
            loss_fx
            + loss_fy
            + loss_fz
        )

        # Regularization nhẹ
        loss_ratio_reg = 1e-4 * torch.mean((ratio_pred - 1.0) ** 2)

        loss = loss_force + loss_ratio_reg

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    # =====================================================
    # TEST
    # =====================================================

    model.eval()

    with torch.no_grad():

        test_pred, test_eta, test_phi, test_ratio = model(
            X_test,
            X_test_raw_tensor
        )

        test_loss_fx = criterion(test_pred[:, :, 0], Y_test[:, :, 0])
        test_loss_fy = criterion(test_pred[:, :, 1], Y_test[:, :, 1])
        test_loss_fz = criterion(test_pred[:, :, 2], Y_test[:, :, 2])

        test_loss = (
            test_loss_fx
            + test_loss_fy
            + test_loss_fz
        ).item()

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch+1:03d}/{epochs} | "
        f"Train Loss = {avg_train_loss:.6f} | "
        f"Test Loss = {test_loss:.6f} | "
        f"Fx = {test_loss_fx.item():.4f} | "
        f"Fy = {test_loss_fy.item():.4f} | "
        f"Fz = {test_loss_fz.item():.4f} | "
        f"eta = {test_eta.mean().item():.2f} | "
        f"phi = {test_phi.mean().item():.2f} | "
        f"Ratio = {test_ratio.mean().item():.2f} | "
        f"LR = {current_lr:.2e}"
    )

    if test_loss < best_loss:

        best_loss = test_loss

        torch.save(
            model.state_dict(),
            "best_physics_force_model.pth"
        )

# =========================================================
# LOAD BEST MODEL
# =========================================================

model.load_state_dict(
    torch.load(
        "best_physics_force_model.pth",
        weights_only=True
    )
)

model.eval()

# =========================================================
# PREDICTION
# =========================================================

with torch.no_grad():

    Y_pred, eta_pred, phi_pred, ratio_pred = model(
        X_test,
        X_test_raw_tensor
    )

Y_pred_np = Y_pred.cpu().numpy()
Y_test_np = Y_test.cpu().numpy()

# =========================================================
# DENORMALIZE
# =========================================================

Y_scale_np = Y_scale

Y_pred_real = Y_pred_np * Y_scale_np
Y_test_real = Y_test_np * Y_scale_np

print("eta_s:", eta_pred[:5].detach().cpu().numpy())
print("phi_n:", phi_pred[:5].detach().cpu().numpy())
print("Ratio:", ratio_pred[:5].detach().cpu().numpy())

# =========================================================
# PLOT
# =========================================================

sample_list = [0, 1, 2]
theta = np.arange(360)

fig, axes = plt.subplots(3, 3, figsize=(18, 10))

for col, sample_id in enumerate(sample_list):

    y_true = Y_test_real[sample_id]
    y_pred = Y_pred_real[sample_id]

    Fx_true = y_true[:, 0]
    Fy_true = y_true[:, 1]
    Fz_true = y_true[:, 2]

    Fx_pred = y_pred[:, 0]
    Fy_pred = y_pred[:, 1]
    Fz_pred = y_pred[:, 2]

    axes[0, col].plot(theta, Fx_true, label="Fx true")
    axes[0, col].plot(theta, Fx_pred, label="Fx pred")
    axes[0, col].set_title(f"Sample {sample_id} - Fx")
    axes[0, col].grid()

    axes[1, col].plot(theta, Fy_true, label="Fy true")
    axes[1, col].plot(theta, Fy_pred, label="Fy pred")
    axes[1, col].set_title(f"Sample {sample_id} - Fy")
    axes[1, col].grid()

    axes[2, col].plot(theta, Fz_true, label="Fz true")
    axes[2, col].plot(theta, Fz_pred, label="Fz pred")
    axes[2, col].set_title(f"Sample {sample_id} - Fz")
    axes[2, col].set_xlabel("Tool rotation angle (degree)")
    axes[2, col].grid()

axes[0, 0].legend()
axes[1, 0].legend()
axes[2, 0].legend()

plt.tight_layout()
plt.show()

# =========================================================
# SAVE FINAL MODEL
# =========================================================

torch.save(
    model.state_dict(),
    "final_physics_force_model.pth"
)

print("Training finished.")
print("Best model saved as best_physics_force_model.pth")
print("Final model saved as final_physics_force_model.pth")