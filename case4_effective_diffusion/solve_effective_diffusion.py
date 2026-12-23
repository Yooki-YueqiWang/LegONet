"""Case IV: Strang integration with a learned potential and a finer tabulated reference."""
import argparse
from pathlib import Path

import numpy as np
import torch

from block import DEVICE, WEIGHTS, Space, Table, fft, grid, load


def initial(n, long):
    # Sample once on a fixed grid and embed the same Fourier coefficients on both grids.
    size = 256 if long else 64
    k = np.fft.fftfreq(size, 1 / size)
    if long:
        xy = 2 * np.pi * np.arange(size) / size
        x, y = np.meshgrid(xy, xy, indexing="ij")
        centres = [(1.84, 3.90, 1.15), (4.54, 4.32, 1.06), (3.30, 1.75, .95),
                   (1.10, 1.25, .53), (5.27, 1.52, .62)]
        levels = [(r*r - 2*(2 - np.cos(x-a) - np.cos(y-b))) / (2*r) for a, b, r in centres]
        field = .8 * np.tanh(np.logaddexp.reduce(10 * np.stack(levels), axis=0) / 3.9)
        a = np.fft.fft2(field[None], norm="forward")
        keep = (abs(k[:, None]) <= 16) & (abs(k[None, :]) <= 16)
    else:
        r2 = k[:, None]**2 + k[None, :]**2
        keep = (r2 > 0) & (r2 <= 4)
        noise = np.random.default_rng(17315).normal(size=(12, size, size))
        a = np.fft.fft2(noise, norm="forward") * keep / np.sqrt(1 + r2)
        u = np.fft.ifft2(a, norm="forward").real
        a *= .3 / np.max(abs(u), axis=(-1, -2), keepdims=True)
    i, j = np.nonzero(keep)
    v = np.zeros((len(a), n, n), dtype=complex)
    v[:, k[i].astype(int), k[j].astype(int)] = a[:, i, j]
    return torch.as_tensor(v, device=DEVICE)


def zero_pad(a, n):
    k = torch.fft.fftfreq(a.shape[-1], 1 / a.shape[-1], device=DEVICE).long()
    out = a.new_zeros((len(a), n, n))
    out[:, k[:, None], k[None, :]] = a
    return out


def stepper(n, dt, flux):
    space = Space(n, (n - 1) // 3)

    def diffusion(a):
        g = space.gradients(a)
        q = flux(g.reshape(-1, 2)).reshape_as(g)
        return .01 * space.divergence(q), g.abs().amax()

    def half(a):
        h1, peak1 = diffusion(a)
        h2, peak2 = diffusion(a + .5 * dt * h1)
        return a + .25 * dt * (h1 + h2), torch.maximum(peak1, peak2)

    def react(u):
        return u * (1 - u.square())

    def step(a):
        a, peak1 = half(a)
        u = grid(a)
        h = react(u)
        b = u + .5 * dt * (h + react(u + dt * h))
        a, peak2 = half(fft(b) * space.mask)
        return a, torch.maximum(peak1, peak2)
    return step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--long", action="store_true", help="Five-domain field to t=24")
    p.add_argument("--steps", type=int, help="Number of coarse steps for a shorter run")
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    n, fine, ratio, steps, gap = (192, 256, 2, 24000, 100) if args.long else (64, 128, 1, 2000, 25)
    if args.steps is not None:
        if not 0 < args.steps <= steps:
            p.error(f"--steps must be in [1,{steps}]")
        steps = args.steps
    dt = 1e-3
    net = load(args.checkpoint)
    learned = stepper(n, dt, lambda g: net.flux(g.float()).double())
    reference = stepper(fine, dt / ratio, Table())
    pred, ref = initial(n, args.long), initial(fine, args.long)
    print(f"grid {n} dt={dt} vs {fine} dt={dt/ratio}, {len(pred)} fields, T={steps*dt}")
    times, errors = [], []
    peak = torch.zeros((), device=DEVICE)
    for i in range(steps + 1):
        if i % gap == 0 or i == steps:
            # With norm='forward', zero padding leaves the Fourier coefficients unchanged.
            diff = zero_pad(pred, fine) - ref
            rel = diff.flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
            errors.append(rel.cpu().numpy())
            times.append(i * dt)
            if not np.isfinite(errors[-1]).all() or peak.item() > 3.0:
                raise FloatingPointError("Invalid state or gradient outside the flux table")
        if i == steps:
            break
        pred, bound = learned(pred)
        peak = torch.maximum(peak, bound)
        for _ in range(ratio):
            ref, bound = reference(ref)
            peak = torch.maximum(peak, bound)

    path = args.output or Path("runs_cell/long.npz" if args.long else "runs_cell/short.npz")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, t=times, relative_l2=errors, prediction=grid(pred).cpu().numpy(),
                        reference=grid(ref).cpu().numpy(), dt=dt, reference_dt=dt/ratio)
    q1, median, q3 = np.percentile(100 * errors[-1], [25, 50, 75])
    print(f"Final median={median:.6f}% IQR=[{q1:.6f}%, {q3:.6f}%], max saved={100*np.max(errors):.6f}%")


if __name__ == "__main__":
    main()
