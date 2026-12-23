"""Case III. Train the diagonal quadratic Laplacian energy on the packed 3D Fourier basis."""
import argparse
import json
from pathlib import Path

import torch

from solve_swift_hohenberg import (
    build_k2_vec_for_realcoords_3d, build_real_fourier_index_3d, default_device, set_seed,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_train", type=int, default=20000)
    parser.add_argument("--n_test", type=int, default=4000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=Path, default=Path("runs_laplace3d/laplace3d_diag"))
    args = parser.parse_args()
    if min(args.n_train, args.n_test, args.batch_size, args.epochs) < 1:
        parser.error("Training, validation and batch sizes and epochs must be positive")
    if (args.out_dir / "model_state.pt").exists():
        raise FileExistsError(f"Choose a new --out_dir to preserve {args.out_dir}")
    args.out_dir.mkdir(exist_ok=True, parents=True)
    device = default_device()
    set_seed(args.seed)
    index = build_real_fourier_index_3d(64, device, torch.float32, Kmax=21)
    k2 = build_k2_vec_for_realcoords_3d(index, device, torch.float32)
    scale = k2.max().item()
    target = k2 / scale
    sigma = (1 + k2.sqrt()).pow(-0.5)
    c = torch.nn.Parameter(torch.randn_like(target))
    opt = torch.optim.AdamW([c], lr=args.lr, weight_decay=0.)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=40, gamma=0.3)
    shuffle = torch.Generator().manual_seed(args.seed)

    def batches(size, training):
        # Regenerate the same finite sample set in batches to avoid materializing
        # 20,000 x 79,507 coefficients and targets simultaneously on the GPU.
        count = (size + args.batch_size - 1) // args.batch_size
        order = torch.randperm(count, generator=shuffle).tolist() if training else range(count)
        for i in order:
            rng = torch.Generator(device=device).manual_seed(args.seed + 1 + 2*i + int(training))
            rows = min(args.batch_size, size - i * args.batch_size)
            yield sigma * torch.randn(rows, len(c), device=device, generator=rng)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for a in batches(args.n_train, True):
            # For E(a) = sum(c*a^2)/2, the negative gradient is exactly -c*a.
            opt.zero_grad(set_to_none=True)
            loss = ((target - c) * a).square().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            sums = torch.zeros(2, device=device, dtype=torch.float64)
            for a in batches(args.n_test, False):
                sums[0] += ((target - c) * a).square().sum()
                sums[1] += (target * a).square().sum()
            rel = (sums[0] / sums[1]).sqrt().item()
        print(f"epoch={epoch} lr={opt.param_groups[0]['lr']:.4g} validation relL2={rel:.5g}")
        if rel < best:
            best = rel
            torch.save({"c": c.detach().cpu()}, args.out_dir / "model_state.pt")
            cfg = dict(block="Laplace3D", model="diag", N=64, Kmax=21, Kcut=21,
                       fft_norm="ortho", domain="[0,2π)^3 periodic", dim=len(c), scale=scale,
                       alpha=.5, amp=1., dtype="float32", seed=args.seed, lr=args.lr,
                       step_size=40, gamma=.3, weight_decay=0., batch_size=args.batch_size,
                       n_train=args.n_train, n_test=args.n_test, epochs=args.epochs,
                       best_epoch=epoch, best_test_rel_l2=best)
            (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        sched.step()


if __name__ == "__main__":
    main()
