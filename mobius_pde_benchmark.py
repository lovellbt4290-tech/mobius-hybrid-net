"""
Reproducible Benchmark: AdaptiveMobiusHybridNet + MobiusSeamLoss
vs. CircularUNet2D, FNO2d, and StandardDenseMLP on a 2D Advection-Diffusion PDE
with Anti-Periodic Möbius Boundary Conditions.

Usage:
    python mobius_pde_benchmark.py
    python mobius_pde_benchmark.py --epochs 25 --export-onnx adaptive_mobius_hybrid.onnx
"""

import argparse
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# =============================================================================
# 1. 2D ADVECTION-DIFFUSION PDE SOLVER ON A MÖBIUS MANIFOLD
# =============================================================================

def mobius_pad_np(u: np.ndarray) -> np.ndarray:
    """Pads (L, W) array by 1 cell on each side with Möbius anti-periodicity along L
    and Dirichlet zero walls along W."""
    # Anti-periodic wrap along axis 0 (theta): flip axis 1 (r) and negate
    left = -u[-1:, ::-1]
    right = -u[:1, ::-1]
    u_theta = np.concatenate([left, u, right], axis=0)
    # Zero Dirichlet walls along axis 1 (r)
    zeros = np.zeros((u_theta.shape[0], 1), dtype=u.dtype)
    return np.concatenate([zeros, u_theta, zeros], axis=1)


def pde_rhs(u: np.ndarray, dtheta: float, dr: float, v_theta: float = 1.5, nu: float = 0.03) -> np.ndarray:
    """Computes du/dt = -v_theta * du/dtheta + nu * (d2u/dtheta2 + d2u/dr2)."""
    p = mobius_pad_np(u)
    # Central differences
    du_dtheta = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2.0 * dtheta)
    d2u_dtheta2 = (p[2:, 1:-1] - 2.0 * p[1:-1, 1:-1] + p[:-2, 1:-1]) / (dtheta ** 2)
    d2u_dr2 = (p[1:-1, 2:] - 2.0 * p[1:-1, 1:-1] + p[1:-1, :-2]) / (dr ** 2)
    return -v_theta * du_dtheta + nu * (d2u_dtheta2 + d2u_dr2)


def generate_mobius_pde_dataset(
    n_samples: int = 1280,
    L: int = 32,
    W: int = 12,
    steps: int = 40,
    dt: float = 0.015,
    noise_std: float = 0.04,
    seed: int = 42,
):
    """Generates paired (noisy_u0, clean_uT) trajectories satisfying u(theta+pi, r) = -u(theta, -r)."""
    rng = np.random.default_rng(seed)
    theta = np.linspace(0.0, math.pi, L, endpoint=False)
    r = np.linspace(-1.0, 1.0, W)
    dtheta = math.pi / L
    dr = 2.0 / (W - 1)
    TT, RR = np.meshgrid(theta, r, indexing="ij")
    wall_envelope = np.cos(0.5 * math.pi * RR)  # Vanishes at r = +/- 1

    X = np.zeros((n_samples, 1, L, W), dtype=np.float32)
    Y = np.zeros((n_samples, 1, L, W), dtype=np.float32)

    for i in range(n_samples):
        # Superposition of half-integer azimuthal modes (odd/even symmetry guarantees Möbius anti-periodicity)
        u0 = np.zeros((L, W), dtype=np.float64)
        for k in range(3):
            amp = rng.uniform(-1.0, 1.0)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            mode_theta = (k + 0.5) * 2.0 * TT + phase  # Half-integer on [0, pi) -> sign flips at pi
            # Even in r so u(theta+pi, -r) = -u(theta, r)
            radial = np.cos(k * math.pi * RR * 0.5) * wall_envelope
            u0 += amp * np.sin(mode_theta) * radial

        # Normalize initial amplitude
        u0 = u0 / (np.std(u0) + 1e-6)

        # RK2 time integration
        u = u0.copy()
        for _ in range(steps):
            k1 = pde_rhs(u, dtheta, dr)
            k2 = pde_rhs(u + 0.5 * dt * k1, dtheta, dr)
            u = u + dt * k2

        noisy_u0 = u0 + rng.normal(0.0, noise_std, size=u0.shape)
        X[i, 0] = noisy_u0.astype(np.float32)
        Y[i, 0] = u.astype(np.float32)

    return torch.from_numpy(X), torch.from_numpy(Y)


# =============================================================================
# 2. MÖBIUS TOPOLOGICAL OPERATOR & LOSS
# =============================================================================

class MobiusPad2d(nn.Module):
    """Zero-parameter 180-degree non-orientable Möbius boundary padding along dim=-2."""
    def __init__(self, pad_l: int = 1, pad_w: int = 1):
        super().__init__()
        self.pad_l = pad_l
        self.pad_w = pad_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left_seam = -torch.flip(x[:, :, -self.pad_l:, :], dims=[-1])
        right_seam = -torch.flip(x[:, :, :self.pad_l, :], dims=[-1])
        x_twisted = torch.cat([left_seam, x, right_seam], dim=-2)
        if self.pad_w > 0:
            x_twisted = F.pad(x_twisted, (self.pad_w, self.pad_w, 0, 0), mode="constant", value=0.0)
        return x_twisted


class MobiusSeamLoss(nn.Module):
    """Enforces anti-periodic value and gradient continuity across the Möbius seam."""
    def __init__(self, lambda_seam: float = 0.25, lambda_grad: float = 0.10):
        super().__init__()
        self.lambda_seam = lambda_seam
        self.lambda_grad = lambda_grad

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        task_loss = F.mse_loss(pred, target)
        seam_mismatch = pred[:, :, 0, :] + torch.flip(pred[:, :, -1, :], dims=[-1])
        seam_loss = torch.mean(seam_mismatch ** 2)

        grad_start = pred[:, :, 1, :] - pred[:, :, 0, :]
        grad_end = torch.flip(pred[:, :, -1, :] - pred[:, :, -2, :], dims=[-1])
        grad_loss = torch.mean((grad_start + grad_end) ** 2)
        return task_loss + self.lambda_seam * seam_loss + self.lambda_grad * grad_loss


# =============================================================================
# 3. MODEL ARCHITECTURES
# =============================================================================

class AdaptiveMobiusHybridNet(nn.Module):
    """
    Per-grid adaptive hybrid:
    - Entry/Exit: 2D Unfolded Möbius Convolutions
    - Coarse Throat: Cache-resident Dense MLP (fixed 8x4 pooled size -> O(1) params)
    """
    def __init__(self, in_ch: int = 1, hidden_ch: int = 16, throat_dim: int = 64):
        super().__init__()
        self.pad = MobiusPad2d(1, 1)
        self.conv_in = nn.Conv2d(in_ch, hidden_ch, kernel_size=3, padding=0)
        self.act = nn.SiLU()

        self.pool_size = (8, 4)
        flat_dim = hidden_ch * self.pool_size[0] * self.pool_size[1]
        self.throat_mlp = nn.Sequential(
            nn.Linear(flat_dim, throat_dim),
            nn.SiLU(),
            nn.Linear(throat_dim, flat_dim),
            nn.SiLU(),
        )
        self.conv_out = nn.Conv2d(hidden_ch, in_ch, kernel_size=3, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, L, W = x.shape
        h = self.act(self.conv_in(self.pad(x)))
        h_coarse = F.adaptive_avg_pool2d(h, self.pool_size)
        z = self.throat_mlp(h_coarse.reshape(b, -1)).reshape(b, -1, self.pool_size[0], self.pool_size[1])
        h_up = F.interpolate(z, size=(L, W), mode="bilinear", align_corners=False) + h
        return self.conv_out(self.pad(h_up))


class CircularConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=0)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, :, -1:, :], x, x[:, :, :1, :]], dim=-2)
        x = F.pad(x, (1, 1, 0, 0), mode="constant", value=0.0)
        return self.act(self.conv(x))


class CircularUNet2D(nn.Module):
    """Standard 2D Periodic U-Net baseline."""
    def __init__(self, in_ch: int = 1, base_ch: int = 24):
        super().__init__()
        self.enc1 = CircularConvBlock(in_ch, base_ch)
        self.enc2 = CircularConvBlock(base_ch, base_ch * 2)
        self.bot = CircularConvBlock(base_ch * 2, base_ch * 2)
        self.dec1 = CircularConvBlock(base_ch * 3, base_ch)
        self.head = nn.Conv2d(base_ch, in_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(e2)
        u1 = F.interpolate(b, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


class SpectralConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes1: int = 8, modes2: int = 4):
        super().__init__()
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_ch * out_ch)
        self.weights1 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, L, W = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.weights1.shape[1], L, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.modes1, L // 2)
        m2 = min(self.modes2, W // 2 + 1)
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(L, W))


class FNO2d(nn.Module):
    """2D Fourier Neural Operator baseline."""
    def __init__(self, in_ch: int = 1, width: int = 24, modes1: int = 8, modes2: int = 4):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, kernel_size=1)
        self.spec1 = SpectralConv2d(width, width, modes1, modes2)
        self.w1 = nn.Conv2d(width, width, kernel_size=1)
        self.spec2 = SpectralConv2d(width, width, modes1, modes2)
        self.w2 = nn.Conv2d(width, width, kernel_size=1)
        self.proj = nn.Conv2d(width, in_ch, kernel_size=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        h = self.act(self.spec1(h) + self.w1(h))
        h = self.act(self.spec2(h) + self.w2(h))
        return self.proj(h)


class StandardDenseMLP(nn.Module):
    """Wide flat MLP baseline."""
    def __init__(self, L: int = 32, W: int = 12, hidden: int = 128):
        super().__init__()
        dim = L * W
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, L, W = x.shape
        return self.net(x.reshape(b, -1)).reshape(b, c, L, W)


# =============================================================================
# 4. TRAINING, EVALUATION & BENCHMARKING
# =============================================================================

def train_and_evaluate(name, model, criterion, train_loader, val_x, val_y, epochs, device):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(val_x.to(device))
        val_y_dev = val_y.to(device)
        global_mse = F.mse_loss(pred, val_y_dev).item()

        # Boundary seam MSE (first and last circumferential rows)
        seam_pred = torch.cat([pred[:, :, :2, :], pred[:, :, -2:, :]], dim=-2)
        seam_true = torch.cat([val_y_dev[:, :, :2, :], val_y_dev[:, :, -2:, :]], dim=-2)
        seam_mse = F.mse_loss(seam_pred, seam_true).item()

        # Exact topological residual: ||u(0, r) + u(pi, -r)||^2
        topo_res = torch.mean((pred[:, :, 0, :] + torch.flip(pred[:, :, -1, :], dims=[-1])) ** 2).item()

        # Latency benchmark (Batch=1)
        sample = val_x[:1].to(device)
        for _ in range(30):
            _ = model(sample)
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            _ = model(sample)
        latency_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    params = sum(p.numel() for p in model.parameters())
    return {
        "name": name,
        "params": params,
        "global_mse": global_mse,
        "seam_mse": seam_mse,
        "topo_res": topo_res,
        "latency_ms": latency_ms,
        "model": model,
    }


def main():
    parser = argparse.ArgumentParser(description="Möbius PDE Benchmark Suite")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs per model")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--export-onnx", type=str, default="", help="Optional path to export AdaptiveMobiusHybridNet ONNX")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 2D Möbius Advection-Diffusion PDE Benchmark on {device}...")

    X, Y = generate_mobius_pde_dataset(n_samples=1280, L=32, W=12)
    train_loader = DataLoader(TensorDataset(X[:1024], Y[:1024]), batch_size=args.batch_size, shuffle=True)
    val_x, val_y = X[1024:], Y[1024:]

    configs = [
        ("AdaptiveMobiusHybrid + SeamLoss", AdaptiveMobiusHybridNet(), MobiusSeamLoss()),
        ("CircularUNet2D", CircularUNet2D(), nn.MSELoss()),
        ("FNO2d", FNO2d(), nn.MSELoss()),
        ("StandardDenseMLP (Wide 128)", StandardDenseMLP(), nn.MSELoss()),
    ]

    results = []
    for name, model, crit in configs:
        res = train_and_evaluate(name, model, crit, train_loader, val_x, val_y, args.epochs, device)
        results.append(res)

    print("\n" + "=" * 96)
    print(f"{'Model Architecture':<33} | {'Params':>8} | {'Global MSE':>10} | {'Seam MSE':>10} | {'Topo Res':>10} | {'Latency':>8}")
    print("-" * 96)
    for r in results:
        print(
            f"{r['name']:<33} | {r['params']:>8,} | {r['global_mse']:>10.6f} | "
            f"{r['seam_mse']:>10.6f} | {r['topo_res']:>10.6f} | {r['latency_ms']:>6.2f}ms"
        )
    print("=" * 96)

    if args.export_onnx:
        hybrid_model = results[0]["model"].to("cpu").eval()
        dummy = torch.randn(1, 1, 32, 12)
        torch.onnx.export(
            hybrid_model,
            dummy,
            args.export_onnx,
            input_names=["field_in"],
            output_names=["field_out"],
            opset_version=17,
        )
        print(f"Exported ONNX model to: {args.export_onnx}")


if __name__ == "__main__":
    main()
