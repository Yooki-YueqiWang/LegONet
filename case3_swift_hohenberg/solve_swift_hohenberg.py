"""Case III: periodic Swift-Hohenberg on [0, 2*pi)^3, with three initial priors."""
from __future__ import annotations
import os, json, math, time, argparse, random
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List

import numpy as np
import torch
import matplotlib.pyplot as plt

FFT_NORM = "ortho"


# ============================================================
# Seed / device
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# FFT helpers (3D)
# ============================================================

def fft3(u: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftn(u, dim=(-3, -2, -1), norm=FFT_NORM)

def ifft3(u_hat: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifftn(u_hat, dim=(-3, -2, -1), norm=FFT_NORM)

def kgrid_int_3d(N: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k = torch.fft.fftfreq(N, d=1.0 / N, device=device).to(dtype)
    KX, KY, KZ = torch.meshgrid(k, k, k, indexing="ij")
    return KX, KY, KZ

def mask_23_and_kmax_3d(N: int, device: torch.device, dtype: torch.dtype, Kmax: Optional[int]) -> Tuple[torch.Tensor, int]:
    KX, KY, KZ = kgrid_int_3d(N, device, dtype)
    k23 = N // 3
    Kcut = k23 if Kmax is None else int(min(k23, Kmax))
    mask = (KX.abs() <= Kcut) & (KY.abs() <= Kcut) & (KZ.abs() <= Kcut)
    return mask, Kcut


# ============================================================
# Real Fourier coordinate system (3D)
# ============================================================

@dataclass
class RealFourierIndex3D:
    N: int
    Kcut: int
    ijk: torch.Tensor         # (M,3) indices in [0..N-1]^3
    ijk_partner: torch.Tensor # (M,3) partner indices (-i,-j,-k) mod N
    is_self: torch.Tensor     # (M,) bool
    w: torch.Tensor           # (M,) weights (sqrt(2) for pairs)
    M: int

def build_real_fourier_index_3d(N: int, device: torch.device, dtype: torch.dtype, Kmax: Optional[int]) -> RealFourierIndex3D:
    mask, Kcut = mask_23_and_kmax_3d(N, device, dtype, Kmax)
    KX, KY, KZ = kgrid_int_3d(N, device, dtype)

    # Deterministic half-space:
    half = (KZ > 0) | ((KZ == 0) & (KY > 0)) | ((KZ == 0) & (KY == 0) & (KX >= 0))

    nyq = -(N // 2) if (N % 2 == 0) else None
    if nyq is not None:
        half = half | ((KZ == nyq) & ((KY > 0) | ((KY == 0) & (KX >= 0))))
        half = half | (((KZ == 0) & (KY == nyq) & (KX >= 0)))

    sel = mask & half
    ijk = sel.nonzero(as_tuple=False).long()
    i, j, k = ijk[:, 0], ijk[:, 1], ijk[:, 2]
    ip = (-i) % N
    jp = (-j) % N
    kp = (-k) % N
    ijk_partner = torch.stack([ip, jp, kp], dim=1)

    is_self = (i == ip) & (j == jp) & (k == kp)
    w = torch.ones(ijk.shape[0], device=device, dtype=dtype)
    w[~is_self] = math.sqrt(2.0)
    return RealFourierIndex3D(N=N, Kcut=Kcut, ijk=ijk, ijk_partner=ijk_partner, is_self=is_self, w=w, M=ijk.shape[0])

def pack_hat_to_realvec_3d(u_hat: torch.Tensor, ridx: RealFourierIndex3D) -> torch.Tensor:
    ijk = ridx.ijk
    vals = u_hat[:, ijk[:, 0], ijk[:, 1], ijk[:, 2]]  # (B,M)
    is_self = ridx.is_self
    w = ridx.w.to(u_hat.real.dtype)

    self_vals = (w[is_self] * vals[:, is_self].real)
    pair_re   = (w[~is_self] * vals[:, ~is_self].real)
    pair_im   = (w[~is_self] * vals[:, ~is_self].imag)
    return torch.cat([self_vals, pair_re, pair_im], dim=1)

def unpack_realvec_to_hat_3d(a: torch.Tensor, ridx: RealFourierIndex3D, complex_dtype: torch.dtype) -> torch.Tensor:
    B = a.shape[0]
    N = ridx.N
    device = a.device
    real_dtype = a.dtype
    u_hat = torch.zeros(B, N, N, N, device=device, dtype=complex_dtype)

    is_self = ridx.is_self
    w = ridx.w.to(real_dtype)
    Ms = int(is_self.sum().item())
    Mp = ridx.M - Ms

    a_self = a[:, :Ms]
    a_re   = a[:, Ms:Ms + Mp]
    a_im   = a[:, Ms + Mp:Ms + 2 * Mp]

    ijk  = ridx.ijk
    ijkp = ridx.ijk_partner

    if Ms > 0:
        coeff_self = (a_self / w[is_self])
        idxs = ijk[is_self]
        u_hat[:, idxs[:, 0], idxs[:, 1], idxs[:, 2]] = torch.complex(coeff_self, torch.zeros_like(coeff_self)).to(complex_dtype)

    if Mp > 0:
        coeff_pair = torch.complex(a_re / w[~is_self], a_im / w[~is_self]).to(complex_dtype)
        idxs = ijk[~is_self]
        u_hat[:, idxs[:, 0], idxs[:, 1], idxs[:, 2]] = coeff_pair
        idxp = ijkp[~is_self]
        u_hat[:, idxp[:, 0], idxp[:, 1], idxp[:, 2]] = torch.conj(coeff_pair)

    return u_hat

@torch.no_grad()
def k2vec_to_k2hat_grid_3d(k2_vec: torch.Tensor, ridx: RealFourierIndex3D,
                          real_dtype: torch.dtype) -> torch.Tensor:
    device = k2_vec.device
    N = ridx.N
    is_self = ridx.is_self
    Ms = int(is_self.sum().item())
    Mp = ridx.M - Ms

    k2_self = k2_vec[:Ms]
    k2_pair = k2_vec[Ms:Ms + Mp]  # one copy

    k2_hat = torch.zeros(N, N, N, device=device, dtype=real_dtype)
    ijk = ridx.ijk
    ijkp = ridx.ijk_partner

    if Ms > 0:
        idxs = ijk[is_self]
        k2_hat[idxs[:, 0], idxs[:, 1], idxs[:, 2]] = k2_self
    if Mp > 0:
        idxs = ijk[~is_self]
        idxp = ijkp[~is_self]
        k2_hat[idxs[:, 0], idxs[:, 1], idxs[:, 2]] = k2_pair
        k2_hat[idxp[:, 0], idxp[:, 1], idxp[:, 2]] = k2_pair

    return k2_hat

def build_k2_vec_for_realcoords_3d(ridx: RealFourierIndex3D, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ijk = ridx.ijk
    KX, KY, KZ = kgrid_int_3d(ridx.N, device, dtype)
    k2_mode = (KX[ijk[:, 0], ijk[:, 1], ijk[:, 2]] ** 2 +
               KY[ijk[:, 0], ijk[:, 1], ijk[:, 2]] ** 2 +
               KZ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] ** 2)

    is_self = ridx.is_self
    c_self = k2_mode[is_self]
    c_pair = k2_mode[~is_self]
    return torch.cat([c_self, c_pair, c_pair], dim=0)

def get_complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if real_dtype == torch.float64 else torch.complex64

@torch.no_grad()
def a_to_u_grid_3d(a: torch.Tensor, ridx: RealFourierIndex3D, mask_hat: torch.Tensor) -> torch.Tensor:
    complex_dtype = get_complex_dtype(a.dtype)
    u_hat = unpack_realvec_to_hat_3d(a.view(1, -1), ridx, complex_dtype)[0]
    u_hat = u_hat * mask_hat
    return ifft3(u_hat).real

@torch.no_grad()
def rescale_u_to_target_max(u: torch.Tensor, target_max_u: float) -> Tuple[torch.Tensor, float, float]:
    cur = float(u.abs().max().item())
    s = max(cur / target_max_u, 1e-12)
    u2 = u / s
    new = float(u2.abs().max().item())
    return u2, cur, new

@torch.no_grad()
def rescale_a_to_target_max_u_3d(a: torch.Tensor, ridx: RealFourierIndex3D, mask_hat: torch.Tensor,
                                target_max_u: float) -> Tuple[torch.Tensor, float, float]:
    u = a_to_u_grid_3d(a, ridx, mask_hat)
    cur = float(u.abs().max().item())
    s = max(cur / target_max_u, 1e-12)
    a2 = a / s
    u2 = a_to_u_grid_3d(a2, ridx, mask_hat)
    new = float(u2.abs().max().item())
    return a2, cur, new


# ============================================================
# IC sampling (3D)
# ============================================================

@torch.no_grad()
def sample_a0_shell_3d(batch: int, ridx: RealFourierIndex3D, k0: float, shell_w: float,
                       amp: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ijk = ridx.ijk
    KX, KY, KZ = kgrid_int_3d(ridx.N, device, dtype)
    kx = KX[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    ky = KY[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    kz = KZ[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    kmag = torch.sqrt(kx**2 + ky**2 + kz**2)
    w = float(shell_w)
    sigma_mode = amp * torch.exp(-0.5 * ((kmag - float(k0)) / max(w, 1e-6))**2)

    is_self = ridx.is_self
    Ms = int(is_self.sum().item())
    Mp = ridx.M - Ms

    a_self = torch.randn(batch, Ms, device=device, dtype=dtype) * sigma_mode[is_self].view(1, -1)
    sig_p  = sigma_mode[~is_self].view(1, -1)
    a_re   = torch.randn(batch, Mp, device=device, dtype=dtype) * sig_p
    a_im   = torch.randn(batch, Mp, device=device, dtype=dtype) * sig_p
    return torch.cat([a_self, a_re, a_im], dim=1)

@torch.no_grad()
def sample_a0_powerlaw_3d(batch: int, ridx: RealFourierIndex3D, alpha: float, amp: float,
                          device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ijk = ridx.ijk
    KX, KY, KZ = kgrid_int_3d(ridx.N, device, dtype)
    kx = KX[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    ky = KY[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    kz = KZ[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    kmag = torch.sqrt(kx**2 + ky**2 + kz**2)
    sigma_mode = amp / (1.0 + kmag).pow(alpha)

    is_self = ridx.is_self
    Ms = int(is_self.sum().item())
    Mp = ridx.M - Ms

    a_self = torch.randn(batch, Ms, device=device, dtype=dtype) * sigma_mode[is_self].view(1, -1)
    sig_p  = sigma_mode[~is_self].view(1, -1)
    a_re   = torch.randn(batch, Mp, device=device, dtype=dtype) * sig_p
    a_im   = torch.randn(batch, Mp, device=device, dtype=dtype) * sig_p
    return torch.cat([a_self, a_re, a_im], dim=1)

@torch.no_grad()
def sample_u0_blocks_3d(N: int, Nc: int, fill_prob: float, u_hi: float, u_lo: float,
                        device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Very different IC distribution:
      - sample Nc^3 Bernoulli mask
      - map to {u_hi, u_lo}
      - upsample by repeat to N^3 (assume N % Nc == 0)
    """
    if N % Nc != 0:
        raise ValueError(f"N must be divisible by Nc for blocks IC. Got N={N}, Nc={Nc}.")
    s = N // Nc
    mask = (torch.rand(Nc, Nc, Nc, device=device) < float(fill_prob)).to(dtype)
    u_c = u_lo + (u_hi - u_lo) * mask
    u = u_c.repeat_interleave(s, dim=0).repeat_interleave(s, dim=1).repeat_interleave(s, dim=2)
    return u.to(dtype)

@torch.no_grad()
def u0_to_a0_pack(u0: torch.Tensor, ridx: RealFourierIndex3D, mask_hat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    u0 grid -> u_hat masked -> a0 packed
    """
    complex_dtype = get_complex_dtype(u0.dtype)
    u_hat = fft3(u0.to(complex_dtype))
    u_hat = u_hat * mask_hat
    a0 = pack_hat_to_realvec_3d(u_hat.unsqueeze(0), ridx)[0]
    return a0, u_hat

def plot_error_curves_ood(err_dict, dt: float, out_path: str, title: str):
    import numpy as np
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7.2, 4.6))
    ax = plt.gca()

    for name, err in err_dict.items():
        t = dt * np.arange(err.shape[0], dtype=np.float64)
        ax.plot(t, err, lw=4.0, label=name)

    # bold + size (match your FS=16 style)
    ax.set_xlabel(r"$t$", fontsize=16, fontweight="bold")
    ax.set_ylabel(r"rel err", fontsize=16, fontweight="bold")
    ax.set_title(title, fontsize=16, fontweight="bold")

    ax.grid(True, alpha=0.35)

    # ticks: bigger + bold
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.2)
    ax.tick_params(axis="both", which="minor", labelsize=14, width=1.0)
    for lab in ax.get_xticklabels(which="both"):
        lab.set_fontweight("bold")
    for lab in ax.get_yticklabels(which="both"):
        lab.set_fontweight("bold")

    # scientific-notation offset text (e.g. 1e-4)
    ax.xaxis.get_offset_text().set_fontsize(14)
    ax.xaxis.get_offset_text().set_fontweight("bold")
    ax.yaxis.get_offset_text().set_fontsize(14)
    ax.yaxis.get_offset_text().set_fontweight("bold")

    leg = ax.legend(frameon=True, fontsize=16, loc="best")
    for txt in leg.get_texts():
        txt.set_fontweight("bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def stats_mean_max_final(err: np.ndarray) -> Tuple[float, float, float]:
    err = np.asarray(err, dtype=np.float64).reshape(-1)
    return float(err.mean()), float(err.max()), float(err[-1])


# ============================================================
# One run (given IC u_hat0)
# ============================================================

@torch.no_grad()
def run_compare_once(u_hat0: torch.Tensor,
                     A_hat_exact: torch.Tensor,
                     A_hat_learn: torch.Tensor,
                     mask_hat: torch.Tensor,
                     mu: float, dt: float, n_steps: int,
                     print_every: int, tag: str) -> np.ndarray:
    if n_steps < 0 or print_every < 1:
        raise ValueError("Require n_steps >= 0 and print_every >= 1")
    # The two branches share the initial field, projection and time integrator.
    state = torch.stack((u_hat0, u_hat0))
    half = torch.exp(-0.5 * dt * torch.stack((A_hat_exact, A_hat_learn))) * mask_hat
    decay = torch.exp(state.real.new_tensor(-2.0 * mu * dt))
    err = state.real.new_empty(n_steps + 1)
    for n in range(n_steps + 1):
        # Parseval's identity for the orthonormal FFT.
        err[n] = torch.linalg.vector_norm(state[1] - state[0]) / torch.linalg.vector_norm(state[0]).clamp_min(1e-30)
        if n % print_every == 0 or n == n_steps:
            print(f"[{tag}] step {n}/{n_steps} t={n * dt:.5g} rel={err[n].item():.6e}")
        if n < n_steps:
            u = ifft3(half * state).real
            # Exact flow of du/dt = mu*u - u**3 between the two linear halves.
            v = u.square()
            if abs(mu) > 1e-12:
                v = mu * v / (v + (mu - v) * decay)
            else:
                v = v / (1 + 2 * dt * v)
            u = torch.sign(u) * torch.sqrt(v.clamp_min(0))
            state = half * fft3(u.to(state.dtype))
    if not torch.isfinite(err).all():
        raise FloatingPointError(f"Non-finite errors in {tag}")
    return err.cpu().numpy()

# ============================================================
# Main
# ============================================================

def main():
    p = argparse.ArgumentParser()

    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--use_double", action="store_true")

    p.add_argument("--N", type=int, default=64)
    p.add_argument("--Kmax", type=int, default=21)

    p.add_argument("--mu", type=float, default=0.6)
    p.add_argument("--k0", type=float, default=6.0)

    p.add_argument("--dt", type=float, default=5e-4)
    p.add_argument("--n_steps", type=int, default=60000)
    p.add_argument("--print_every", type=int, default=2000)

    # SI Gaussian prior by default. Fig. 6c also reports the shell option.
    p.add_argument("--id_mode", type=str, default="powerlaw", choices=["powerlaw", "shell"])
    p.add_argument("--id_alpha", type=float, default=0.5, help="alpha of the block-training prior")
    p.add_argument("--id_amp", type=float, default=1.0, help="amp of the block-training prior (irrelevant after rescaling)")
    p.add_argument("--shell_w", type=float, default=1.0)
    p.add_argument("--amp", type=float, default=0.18)
    p.add_argument("--target_max_u0", type=float, default=0.20)

    # OOD-1 (powerlaw)
    p.add_argument("--ood1_alpha", type=float, default=0.0,
                   help="OOD1 powerlaw alpha. Smaller => flatter spectrum => more high-freq.")
    p.add_argument("--ood1_amp", type=float, default=0.35,
                   help="OOD1 powerlaw amp before rescale.")

    # OOD-2 (blocks)
    p.add_argument("--ood2_Nc", type=int, default=8)
    p.add_argument("--ood2_fill_prob", type=float, default=0.35)
    p.add_argument("--ood2_u_hi", type=float, default=1.0)
    p.add_argument("--ood2_u_lo", type=float, default=-1.0)

    # Laplace3D block
    p.add_argument("--laplace_model_dir", type=Path,
                   default=Path(__file__).resolve().parent / "checkpoints" / "laplace3d_diag")

    # output
    p.add_argument("--out_dir", type=str, default="runs_swift_hohenberg3d_periodic_compare")
    p.add_argument("--run_name", type=str, default="swift_hohenberg3d_periodic_compare_ood_idprior")

    args = p.parse_args()

    set_seed(args.seed)
    device = default_device()
    real_dtype = torch.float64 if args.use_double else torch.float32
    complex_dtype = get_complex_dtype(real_dtype)

    print("[SH3D-Periodic-Compare-OOD] device:", device, "| dtype:", real_dtype, "| FFT norm:", FFT_NORM)

    ridx = build_real_fourier_index_3d(args.N, device, real_dtype, Kmax=args.Kmax)
    mask_bool, Kcut = mask_23_and_kmax_3d(args.N, device, real_dtype, Kmax=args.Kmax)
    mask_hat = mask_bool.to(device=device, dtype=complex_dtype)

    Ms = int(ridx.is_self.sum().item())
    Mp = ridx.M - Ms
    dim = Ms + 2 * Mp
    print(f"[INFO] N={args.N}, Kmax={args.Kmax}, Kcut={Kcut}, dim={dim} | mu={args.mu} k0={args.k0} dt={args.dt} n_steps={args.n_steps}")

    # exact k^2
    KX, KY, KZ = kgrid_int_3d(args.N, device, real_dtype)
    k2_grid = (KX**2 + KY**2 + KZ**2).to(real_dtype)

    k0sq = float(args.k0) * float(args.k0)
    A_grid_exact = (k0sq - k2_grid).pow(2).to(real_dtype)
    A_hat_exact = A_grid_exact.to(complex_dtype)

    # load Laplace3D
    lap_dir = args.laplace_model_dir
    lap_cfg = json.loads((lap_dir / "config.json").read_text(encoding="utf-8"))
    if (lap_cfg["N"], lap_cfg["Kcut"], lap_cfg["dim"]) != (args.N, Kcut, dim):
        raise ValueError("Incompatible 3D Fourier grid or checkpoint")
    state = torch.load(lap_dir / "model_state.pt", map_location=device, weights_only=True)
    k2_vec_learn = state["c"].to(real_dtype) * float(lap_cfg["scale"])
    if k2_vec_learn.shape != (dim,):
        raise ValueError("Wrong length for the packed 3D diagonal")
    k2_hat_grid_learn = k2vec_to_k2hat_grid_3d(k2_vec_learn, ridx, real_dtype)
    k2_hat_grid_learn = k2_hat_grid_learn * mask_bool.to(real_dtype)
    A_grid_learn = (k0sq - k2_hat_grid_learn).pow(2).to(real_dtype)
    A_hat_learn = A_grid_learn.to(complex_dtype)

    # ----------------------------
    # Build 3 ICs (ID + 2 OOD)
    # ----------------------------

    # (ID) sample of the block-training prior (same random draws as the shell sampler, so OOD1/OOD2 are unchanged)
    if args.id_mode == "powerlaw":
        a0_id = sample_a0_powerlaw_3d(1, ridx, alpha=args.id_alpha, amp=args.id_amp,
                                      device=device, dtype=real_dtype)[0]
        id_tag = "ID-prior"
        id_label = "ID (training prior)"
        ic_id_cfg = {"type": "powerlaw", "alpha": float(args.id_alpha), "amp": float(args.id_amp), "target_max_u0": float(args.target_max_u0)}
    else:
        a0_id = sample_a0_shell_3d(1, ridx, k0=args.k0, shell_w=args.shell_w, amp=args.amp,
                                  device=device, dtype=real_dtype)[0]
        id_tag = "ID-shell"
        id_label = "ID (shell)"
        ic_id_cfg = {"type": "shell", "shell_w": float(args.shell_w), "amp": float(args.amp), "target_max_u0": float(args.target_max_u0)}
    a0_id, cur_id, new_id = rescale_a_to_target_max_u_3d(a0_id, ridx, mask_hat, args.target_max_u0)
    u_hat0_id = unpack_realvec_to_hat_3d(a0_id.view(1, -1), ridx, complex_dtype)[0] * mask_hat
    print(f"[IC][{id_tag}] max|u|: {cur_id:.3e} -> {new_id:.3e} (target {args.target_max_u0})")

    # (OOD1) flat spectrum
    a0_ood1 = sample_a0_powerlaw_3d(1, ridx, alpha=args.ood1_alpha, amp=args.ood1_amp,
                                   device=device, dtype=real_dtype)[0]
    a0_ood1, cur_o1, new_o1 = rescale_a_to_target_max_u_3d(a0_ood1, ridx, mask_hat, args.target_max_u0)
    u_hat0_ood1 = unpack_realvec_to_hat_3d(a0_ood1.view(1, -1), ridx, complex_dtype)[0] * mask_hat
    print(f"[IC][OOD1-powerlaw] alpha={args.ood1_alpha} amp={args.ood1_amp} | max|u|: {cur_o1:.3e} -> {new_o1:.3e}")

    # (OOD2) blocks in physical space
    u0_blk = sample_u0_blocks_3d(args.N, args.ood2_Nc, args.ood2_fill_prob,
                                 args.ood2_u_hi, args.ood2_u_lo,
                                 device=device, dtype=real_dtype)
    u0_blk, cur_o2, new_o2 = rescale_u_to_target_max(u0_blk, args.target_max_u0)
    a0_ood2, u_hat0_ood2 = u0_to_a0_pack(u0_blk, ridx, mask_hat)
    print(f"[IC][OOD2-blocks] Nc={args.ood2_Nc} fill={args.ood2_fill_prob} | max|u|: {cur_o2:.3e} -> {new_o2:.3e}")

    # ----------------------------
    # Run 3 comparisons
    # ----------------------------
    err_id   = run_compare_once(u_hat0_id,   A_hat_exact, A_hat_learn, mask_hat, args.mu, args.dt, args.n_steps, args.print_every, "ID")
    err_ood1 = run_compare_once(u_hat0_ood1, A_hat_exact, A_hat_learn, mask_hat, args.mu, args.dt, args.n_steps, args.print_every, "OOD1")
    err_ood2 = run_compare_once(u_hat0_ood2, A_hat_exact, A_hat_learn, mask_hat, args.mu, args.dt, args.n_steps, args.print_every, "OOD2")

    # ----------------------------
    # Save
    # ----------------------------
    run_stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.out_dir, f"{args.run_name}_{run_stamp}")
    os.makedirs(run_dir, exist_ok=True)

    cfg_out: Dict[str, Any] = {
        "pde": "Swift–Hohenberg 3D periodic (Fourier)",
        "equation": "u_t = -(Δ + k0^2)^2 u + μ u - u^3",
        "bc": "periodic",
        "N": int(args.N),
        "Kmax": int(args.Kmax),
        "Kcut": int(Kcut),
        "dim": int(dim),
        "mu": float(args.mu),
        "k0": float(args.k0),
        "dt": float(args.dt),
        "n_steps": int(args.n_steps),
        "fft_norm": FFT_NORM,
        "dealias": "2/3 law + Kmax cap (mask in Fourier space)",
        "laplace_model_dir": str(lap_dir),
        "laplace_model_type": "diag",
        "seed": args.seed, "dtype": str(real_dtype),
        "laplace_cfg": lap_cfg,
        "IC_ID": ic_id_cfg,
        "IC_OOD1": {"type": "powerlaw", "alpha": float(args.ood1_alpha), "amp": float(args.ood1_amp), "target_max_u0": float(args.target_max_u0)},
        "IC_OOD2": {"type": "blocks", "Nc": int(args.ood2_Nc), "fill_prob": float(args.ood2_fill_prob),
                    "u_hi": float(args.ood2_u_hi), "u_lo": float(args.ood2_u_lo), "target_max_u0": float(args.target_max_u0)},
        "note": "All three cases use the same learned Laplace3D block; we quantify IC prior sensitivity by reporting error curves for ID and OODs."
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2)

    np.savez_compressed(
        os.path.join(run_dir, "history_all.npz"),
        dt=np.array(args.dt, dtype=np.float64),
        err_ID=err_id,
        err_OOD1=err_ood1,
        err_OOD2=err_ood2,
        stats_ID=np.array(stats_mean_max_final(err_id), dtype=np.float64),
        stats_OOD1=np.array(stats_mean_max_final(err_ood1), dtype=np.float64),
        stats_OOD2=np.array(stats_mean_max_final(err_ood2), dtype=np.float64),
    )

    # plot 3 curves in one figure
    err_dict = {
        id_label: err_id,
        f"OOD-1 (powerlaw α={args.ood1_alpha:g})": err_ood1,
        f"OOD-2 (blocks Nc={args.ood2_Nc})": err_ood2,
    }
    out_fig = os.path.join(run_dir, "error_curve_u_ood.png")
    plot_error_curves_ood(err_dict, args.dt, out_fig, title="Rollout error (IC prior sensitivity)")

    print("[SAVE] run_dir:", run_dir)
    print("  - config.json")
    print("  - history_all.npz")
    print("  - error_curve_u_ood.png")


if __name__ == "__main__":
    main()
