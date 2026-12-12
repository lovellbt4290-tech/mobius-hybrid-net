# Adaptive Möbius Hybrid Network (`AdaptiveMobiusHybridNet`)

A lightweight, GPU- and edge-friendly neural architecture for **anti-periodic PDEs, rotating fields, and phase-inverting physical systems**.

Instead of expensive 3D volumetric graph kernels, `AdaptiveMobiusHybridNet` unfolds a non-orientable Möbius strip into a standard 2D tensor grid $(L \times W)$ and enforces the $180^\circ$ ($4\pi$ periodicity) twist via a zero-parameter boundary padding operator (`MobiusPad2d`). To maximize hardware speed across grid scales, it switches representation forms mid-network:

1. **Fine / Medium Grid (Entry & Exit):** 2D unfolded Möbius convolutions (`Conv2d` + `MobiusPad2d`) preserve local spatial structure and anti-periodic symmetry.
2. **Coarse Bottleneck (Einstein-Rosen Throat):** Adaptive pooling compresses the field into a compact, cache-resident flattened **Dense MLP** for fast GEMM execution and global mixing.
3. **Topological Regularization (`MobiusSeamLoss`):** An explicit anti-periodic seam and gradient continuity loss corrects form-transition distortion during training with **zero inference overhead**.

---

## Mathematical Formulation

### 1. Anti-Periodic Möbius Boundary Operator
For a 2D field $u(\theta, r)$ defined on $\theta \in [0, \pi)$ and $r \in [-1, 1]$, traversing the circumferential seam wraps with both a radial flip and a polarity inversion:

$$u(\theta + \pi, r) = -u(\theta, -r)$$

### 2. Topological Seam Loss
During training, `MobiusSeamLoss` penalizes both value mismatch and derivative kinks across the glued seam:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MSE}}(\hat{u}, u) + \lambda_{\text{seam}} \left\| \hat{u}(0, r) + \hat{u}(\pi, -r) \right\|_2^2 + \lambda_{\text{grad}} \left\| \nabla_\theta \hat{u}(0, r) + \nabla_\theta \hat{u}(\pi, -r) \right\|_2^2$$

---

## Benchmark: 2D Advection-Diffusion PDE on a Möbius Manifold

All models were trained to predict the time-evolved state $u(T)$ from noisy initial conditions $u(0)$ of the 2D Advection-Diffusion PDE:

$$\frac{\partial u}{\partial t} + v_\theta \frac{\partial u}{\partial \theta} = \nu \left( \frac{\partial^2 u}{\partial \theta^2} + \frac{\partial^2 u}{\partial r^2} \right)$$

* **Grid:** $32 \times 12$ azimuthal-radial mesh (RK2 finite-difference solver, 40 steps, $v_\theta = 1.5$, $\nu = 0.03$).
* **Dataset:** 1,024 training trajectories, 256 held-out validation trajectories, 25 epochs (AdamW, $\text{lr} = 3 \times 10^{-3}$).

| Model Architecture | Parameters (FP16 Size) | Global PDE MSE | Boundary Seam MSE | Exact Topological Residual | CPU Latency (Batch=1) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`AdaptiveMobiusHybrid + SeamLoss`** | **66,417 (0.13 MB)** | **0.000122** | **0.000216** | **0.000062** | **3.34 ms** |
| `CircularUNet2D` *(Periodic U-Net)* | 81,185 (0.16 MB) | 0.000795 | 0.002456 | 0.008683 | 12.52 ms |
| `FNO2d` *(Fourier Neural Operator)* | 77,701 (0.16 MB) | 0.002358 | 0.012968 | 0.020562 | 13.35 ms |
| `StandardDenseMLP` *(Wide 128)* | 115,328 (0.23 MB) | 0.000379 | 0.000410 | 0.000706 | 0.87 ms |

### Key Results
* **6.5× lower Global MSE** than a Circular U-Net and **19.3× lower** than a 2D FNO using the **fewest parameters (0.13 MB)**.
* **140× lower topological seam residual** than a Circular U-Net (`0.000062` vs. `0.008683`).
* **3.8×–4.0× faster** than U-Net and FNO on CPU, while keeping parameter count resolution-independent ($O(1)$) as grid size scales (unlike flat MLPs, which balloon past 10M+ parameters at $256 \times 64$).

---

## Quick Start

### 1. Run the Full PDE Benchmark
```bash
pip install torch numpy
python mobius_pde_benchmark.py
```

### 2. Export to ONNX for Mobile / Edge Testing
```bash
pip install onnx onnxruntime
python mobius_pde_benchmark.py --export-onnx adaptive_mobius_hybrid.onnx
```

### 3. On-Device Latency Test (e.g., Termux on Snapdragon / Mobile)
```python
import time, numpy as np, onnxruntime as ort

sess = ort.InferenceSession("adaptive_mobius_hybrid.onnx", providers=["XNNPACKExecutionProvider", "CPUExecutionProvider"])
x = np.random.randn(1, 1, 32, 12).astype(np.float32)

for _ in range(50):
    sess.run(None, {"field_in": x})

t0 = time.perf_counter()
for _ in range(500):
    sess.run(None, {"field_in": x})
print(f"Avg Latency (Batch=1): {((time.perf_counter() - t0) / 500) * 1000:.3f} ms")
```

## License
MIT