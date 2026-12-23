# LegONet: Plug-and-Play Structure-Preserving Neural Operator Blocks for Compositional PDE Learning

[![Paper](https://img.shields.io/badge/paper-arXiv-red)](https://arxiv.org/abs/2603.07882)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

Official implementation for Case Studies I–IV of the paper:

> **LegONet: Plug-and-Play Structure-Preserving Neural Operator Blocks for Compositional PDE Learning**  
> Jiahao Zhang, Yueqi Wang, Guang Lin  
> Department of Mathematics, Purdue University  
> Correspondence: guanglin@purdue.edu

Additional data and new weights will be released after acceptance. Some scripts require them for full reproduction.

The sections below describe Cases I–IV. See the availability notes for the additional inputs needed by Cases III and IV.

---

## Overview

LegONet builds PDE solvers from a library of reusable, structure-preserving operator blocks. Each block is pretrained independently on a shared coefficient-space representation (the *baseplate*) via instantaneous operator matching — no trajectory fitting required. Blocks are then assembled into a solver through symmetric Strang splitting.

Two block types are supported:

- **E-block** (dissipative): `F^θ(a) = -G ∇_a E^{a,θ}(a)`, with `G ⪰ 0`. Energy is non-increasing along any trajectory of the isolated sub-dynamics.
- **H-block** (conservative): `F^θ(a) = J ∇_a H^{a,θ}(a)`, with `J` skew-symmetric. The Hamiltonian `H` is exactly conserved.

The structure guarantees under composition depend on the hypotheses of Theorem 1; see the paper for the precise conditions.

---

## Repository Structure

```
LegONet/
├── README.md
├── requirements.txt
├── environment.yml           
│
├── case1_burgers/               # Case Study I: 1D Viscous Burgers
│   ├── train_uxx_block.py       # Train diffusion E-block (u_xx)
│   ├── train_uux_block.py       # Train transport H-block (u u_x)
│   ├── solve_burgers1D.py  # Strang rollout and plots
│   └── checkpoints/
│       ├── uxx_block/
│       │   └── checkpoint.pt    # Pretrained E-block weights + K_denoised
│       └── uux_block/
│           └── checkpoint.pt    # Pretrained H-block weights
│
├── case2_ns/                    # Case Study II: 2D Navier-Stokes
│   ├── laplace2d_block.py      # Train Laplacian E-block (Δu, diagonal)
│   ├── stream_block_train.py   # Train Poisson inversion block
│   ├── ns2d_vorticity_with_blocks.py  # Strang rollout and plots
│   ├── compare_ns.py              # Fig. 5b comparison (requires additional data)
│   └── checkpoints/
│       ├── laplace2d_diag/
│       │   ├── model_state.pt
│       │   └── config.json
│       └── poisson2d_diag/
│           ├── model_state.pt
│           └── config.json
│
├── case3_swift_hohenberg/      # Case Study III: 3D Swift-Hohenberg
│   ├── laplace3d_block.py      # Train 3D Laplacian block
│   └── solve_swift_hohenberg.py  # Solver and plots
│
└── case4_effective_diffusion/  # Case Study IV: Effective Diffusion
    ├── block.py                # Train the block
    └── solve_effective_diffusion.py  # Solver and reference comparison
```

---

## Installation

```bash
git clone https://github.com/Yooki-YueqiWang/LegONet.git
cd LegONet
```

**With conda (recommended):**
```bash
conda env create -f environment.yml
conda activate legonet
```

**With pip:**
```bash
pip install -r requirements.txt
```

The pip requirements specify Python 3.10+, `torch>=2.1`, `numpy>=1.24`, `scipy>=1.11`, and `matplotlib>=3.7`. The conda environment uses Python 3.10 and installs these requirements via pip.
A CUDA-capable GPU is recommended for the multidimensional experiments.

---

## Case Study I — 1D Viscous Burgers (Dirichlet)

**Equation:**
```
u_t + u u_x = ν u_xx,   x ∈ (-1, 1),   u(±1, t) = 0
```
ν = 0.03, Δt = 1e-5, T = 1.

**Baseplate:** 1D Dirichlet (Shen–Legendre), K = 96 modes, Q = 256 Gauss–Legendre nodes.  
**Structure operators:** G = M^-1, J = M^-1 S M^-1, where M_ij = (φ_i, φ_j) and S_ij = (φ'_i, φ_j). The solver applies M^-1 S to projected flux coefficients.
Both the reference and learned solvers retain the lowest 64 of the 96 Shen modes after each complete Strang step.

### Step 1 — Train the diffusion E-block (u_xx)

```bash
cd case1_burgers
python train_uxx_block.py
```

The energy generator `E^θ(a;θ): R^K → R` is an MLP with four hidden layers of width 256 and GELU activations.
Training minimizes `||∇_a E + F^ref_uxx(a)||^2` over 20 000 coefficient samples drawn from the spectral-decay Gaussian prior (α = 0.5).  
Optimizer: AdamW (lr=1e-3), StepLR (step=50, γ=0.3), 200 epochs.

After training, a symmetrized least-squares estimate `K_denoised` of the effective stiffness matrix is saved in the checkpoint. For implicit rollout, the solver uses the mass-weighted operator `M^-1 K_denoised`.

### Step 2 — Train the transport H-block (u u_x)

```bash
python train_uux_block.py
```

The Hamiltonian density network has three hidden layers of width 64 with GELU activations. Its derivative is trained to approximate the projected quadratic flux `u^2/2`, corresponding to the transport term `-u u_x`.
Optimizer: AdamW (lr=1e-4, wd=1e-4), 100 epochs.

### Step 3 — Run Strang rollout

```bash
python solve_burgers1D.py
```

Assembles the trained blocks via symmetric Strang splitting:
```
a^{n+1} = S_N(Δt/2) ∘ S_D(Δt) ∘ S_N(Δt/2) (a^n)
```
S_N uses Heun (explicit trapezoid); S_D uses Crank–Nicolson.  
Both a reference trajectory (exact spectral operators) and a learned trajectory are produced from the same initial condition.

**Outputs** saved to `plots/burgers/`:
- Overlay of reference vs learned at selected steps
- Pointwise residual `u_L - u_ref`
- Normalized pointwise error profile `e(x) = (u_L - u_ref) / ||u_ref||`

### Using pretrained checkpoints

By default, `solve_burgers1D.py` loads `case1_burgers/checkpoints/uxx_block/checkpoint.pt` and `case1_burgers/checkpoints/uux_block/checkpoint.pt`. To use newly trained blocks, pass `--checkpoints` with the parent directory containing both block subdirectories.

---

## Case Study II — 2D Forced Navier–Stokes (Turbulent)

**Equation (vorticity form):**
```
ω_t + u · ∇ω = ν Δω + f(x,y),   ∇ · u = 0,   (x,y) ∈ [0,1)^2
```
Kolmogorov forcing: `f = 0.1(sin(2π(x+y)) + cos(2π(x+y)))`,  
ν = 1e-4, Δt = 1e-3, T = 50.

**Baseplate:** 2D periodic Fourier, N = 64, K_cut = 21 (retained modes per direction), 2/3 dealiasing.  
**Structure operators:** G = I, J_x/J_y are spectral representations of ∂_x, ∂_y.

### Step 1 — Train the Laplacian E-block

```bash
cd case2_ns
python laplace2d_block.py --mode train --model diag --N 64 --Kmax 21 \
    --scale -1 --epochs 80 --use_double
```

The energy generator is restricted to a diagonal quadratic form:
```
E^{a,θ}(a) = (1/2) aᵀ diag(c^θ) a
```
because the Laplacian is mode-decoupled in the Fourier basis. The parameter `c^θ ∈ R^K` is learned directly. Setting `--scale -1` enables auto-scaling by `max(k^2)`.

The script saves the best checkpoint (lowest test relative error) automatically and supports early stopping. Trained output: `runs_laplace2d/laplace2d_diag/`.

**Alternative modes:**
- `--model fixed` — save the exact analytical Laplacian block (no training, for reference)
- `--model mlp` — use a full MLP energy generator (larger capacity, less interpretable)

### Step 2 — Train the Poisson inversion H-block

The Poisson block solves `−Δψ = ω` to recover the velocity field at each advection substep.
It is parameterized as a diagonal H-block with learnable weights `c^θ_k → 1/|k|²`.

```bash
python stream_block_train.py --mode train --model diag --N 64 --Kmax 21 \
    --epochs 200 --use_double
```
Saves the best checkpoint (lowest test relative L² error) to `runs_poisson2d/poisson2d_diag/`.

### Step 3 — Run Strang rollout

```bash
python ns2d_vorticity_with_blocks.py \
    --N 64 --Kmax 21 --nu 1e-4 --dt 1e-3 --n_steps 50000 \
    --laplace_model diag \
    --poisson_model diag \
    --use_double
```

The Strang macro-step is:
```
ω^{n+1} = L(Δt/2) ∘ N(Δt) ∘ L(Δt/2) (ω^n)
```
where L is the exact-in-Fourier linear diffusion+forcing step and N is the pure advection step (RK2/Heun with pseudo-spectral evaluation).

The script runs both a reference trajectory (exact operators) and a learned trajectory (learned Laplacian + learned Poisson), logs relative errors every 2000 steps, and saves comparison plots.

**Outputs** saved to `runs_ns2d_vort/<run_name>/`:
- `omega_step00000_compare.png` — initial vorticity field
- `omega_steps_compare_grid.png` — 3×4 grid: learned / reference / normalized error at 4 later steps
- `error_curve_omega.png` — relative L^2 error over time
- `history.npz` — full error array
- `config.json` — complete run configuration

**Command-line options** (key flags for `ns2d_vorticity_with_blocks.py`):

| Flag | Default | Description |
|------|---------|-------------|
| `--N` | 64 | Grid size |
| `--Kmax` | 21 | Maximum retained Fourier mode |
| `--nu` | 1e-4 | Viscosity |
| `--dt` | 1e-3 | Time step |
| `--n_steps` | 50000 | Total steps (T = n_steps * dt) |
| `--laplace_model` | diag | `diag` or `fixed` |
| `--laplace_model_dir` | empty | Explicit Laplacian checkpoint directory; otherwise uses `checkpoints/laplace2d_diag`, or the latest run under `--laplace_runs_dir` if provided |
| `--poisson_model` | diag | `diag` or `fixed` |
| `--poisson_model_dir` | empty | Explicit Poisson checkpoint directory; otherwise uses `checkpoints/poisson2d_diag`, or the latest run under `--poisson_runs_dir` if provided |
| `--use_double` | True | Use float64; `--single` selects float32 |

### Using pretrained checkpoints

By default, the solver loads the supplied diagonal blocks from `case2_ns/checkpoints/laplace2d_diag/` and `case2_ns/checkpoints/poisson2d_diag/`. Each directory contains `model_state.pt` and `config.json`.
To use newly trained blocks, pass `--laplace_model_dir` and `--poisson_model_dir` explicitly. Training defaults differ from the supplied checkpoints; consult their `config.json` files for the recorded settings.
The Fig. 5b comparison script `compare_ns.py` requires `figure5b.npz`, which is not currently included. Additional data will be released after acceptance.

---

## Case Study III — 3D Swift–Hohenberg (Periodic)

**Equation:**
```
u_t = -(k_0^2 + Δ)^2 u + μu - u^3,    x ∈ [0, 2π)^3
```
μ = 0.6, k_0 = 6, Δt = 5e-4, T = 30 (default).

**Baseplate:** 3D periodic Fourier, N = 64, K_max = 21, with 2/3 dealiasing.
**Structure operators:** The learned diagonal Laplacian block constructs the linear Swift–Hohenberg operator.

### Step 1 — Train the 3D Laplacian E-block

```bash
cd case3_swift_hohenberg
python laplace3d_block.py --out_dir runs_laplace3d/laplace3d_diag
```

The script trains on generated Fourier coefficients and saves `model_state.pt` and `config.json`. Choose a new output directory if `model_state.pt` already exists.

### Step 2 — Run the Swift–Hohenberg comparison

```bash
python solve_swift_hohenberg.py --laplace_model_dir runs_laplace3d/laplace3d_diag
```

The solver compares exact and learned operators from the same initial fields, using an in-distribution prior and two out-of-distribution priors.
The default in-distribution initial-condition mode is `powerlaw`. Use `--id_mode shell` for the ID (shell) setting shown in Fig. 6c; the two modes generate different initial fields.

**Outputs** are saved under `runs_swift_hohenberg3d_periodic_compare/`: `config.json`, `history_all.npz`, and `error_curve_u_ood.png` (relative L2 error over time).

**Command-line options** (key flags for `solve_swift_hohenberg.py`):

| Option | Description |
| --- | --- |
| `--N`, `--Kmax` | Grid size and Fourier cutoff (defaults: 64 and 21). |
| `--mu`, `--k0` | Equation parameters (defaults: 0.6 and 6). |
| `--dt`, `--n_steps` | Time step and number of steps (defaults: 5e-4 and 60000). |
| `--laplace_model_dir` | Directory containing the learned Laplacian checkpoint and configuration. |
| `--id_mode` | Select the in-distribution prior. |

**Availability:** The Laplacian checkpoint can be trained from generated Fourier coefficients as above. Additional weights will be released after acceptance.

---

## Case Study IV — 2D Effective Diffusion (Periodic)

This case compares a learned effective flux with a tabulated reference in a two-dimensional periodic reaction–diffusion equation.

**Equation:**

```
u_t = 0.01 div(q(∇u)) + u(1 - u^2),   x ∈ [0, 2π)^2
```

**Baseplate:** 2D periodic Fourier; the default comparison uses a finer-grid tabulated reference.
**Structure operators:** A learned scalar potential supplies the flux through its gradient; the reference uses tabulated flux values.

**Availability:** Training requires `data/cell_train_50.npz`; the reference requires `data/reference97.npz`. Additional data and new weights will be released after acceptance.

### Step 1 — Train the potential E-block

```bash
cd case4_effective_diffusion
python block.py --train
```

Training saves a potential checkpoint at `runs_cell/potential.pt`. The input files above must be placed under `case4_effective_diffusion/data/` first.

### Step 2 — Run the effective-diffusion comparison

```bash
python solve_effective_diffusion.py --checkpoint runs_cell/potential.pt
```

The solver compares the learned potential with a finer-grid tabulated reference. It saves times, relative L2 errors, prediction and reference fields, and time steps in `runs_cell/short.npz` (or `runs_cell/long.npz` with `--long`).

**Command-line options** (key flags for `solve_effective_diffusion.py`):

| Option | Description |
| --- | --- |
| `--checkpoint` | Path to the learned potential checkpoint. |
| `--long` | Use the larger, longer comparison setup. |
| `--steps` | Override the number of time steps. |
| `--output` | Path for the saved comparison `.npz` file. |

---

## Checkpoint Contents

**Case I:**

| File | Contents |
|------|----------|
| `uxx_block/checkpoint.pt` | `state_dict`, `K_learned`, `K_denoised`, architecture config, training history |
| `uux_block/checkpoint.pt` | `state_dict`, architecture config, training history |

**Case II:**

| File | Contents |
|------|----------|
| `laplace2d_diag/model_state.pt` | `c` parameter (diagonal k² approximation) |
| `laplace2d_diag/config.json` | `block`, `dim`, `scale`, `N`, `Kmax`, `best_epoch`, etc. |
| `poisson2d_diag/model_state.pt` | `raw` parameter (softplus-constrained diagonal weights c^θ) |
| `poisson2d_diag/config.json` | `block`, `dim`, `scale`, `N`, `Kmax`, `inv_k2_vec` (true values stored for verification), etc. |

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{zhang2026legonetplugandplaystructurepreservingneural,
      title={LegONet: Plug-and-Play Structure-Preserving Neural Operator Blocks for Compositional PDE Learning}, 
      author={Jiahao Zhang and Yueqi Wang and Guang Lin},
      year={2026},
      eprint={2603.07882},
      archivePrefix={arXiv},
      primaryClass={math.NA},
      url={https://arxiv.org/abs/2603.07882}, 
}
```

---

## Acknowledgments

Supported by NSF (DMS-2533878, DMS-2053746, DMS-2134209, ECCS-2328241, CBET-2347401, OAC-2311848), DOE Office of Science ASCR (DE-SC0023161), the SciDAC LEADS Institute, and DOE Fusion Energy Science (DE-SC0024583).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
