"""Case II, Fig. 5b. Restart all branches from the same validation state at t=9.

The saved convolution is stored as its 43 x 43 real spatial kernel. Its
Fourier symbol is computed here. The two learned branches share Poisson.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
P, M = 1849, 924
k = np.fft.fftfreq(64, 1 / 64)
kx, ky = np.meshgrid(k, k, indexing="ij")
half = (np.maximum(abs(kx), abs(ky)) <= 21) & ((ky > 0) | ((ky == 0) & (kx >= 0)))
dk = (kx**2 + ky**2)[half]
D = np.r_[dk, dk[1:]]
pi2 = 2 * math.pi
fac = 1e-4 * pi2**2


def tensor(x):
    return torch.as_tensor(x, device=dev)


def forced():
    f0=np.zeros(P)
    kidx=np.flatnonzero((kx[half]==1)&(ky[half]==1))[0]
    f0[kidx]=.1/np.sqrt(2)
    f0[kidx+M]=-.1/np.sqrt(2)
    return f0
f0=forced()


def advection(pois):
    # Map real Hermitian coordinates to real FFT storage and back, excluding aliased modes.
    i,j=np.nonzero(half)
    h=(i*33+j)*2
    take=np.r_[0,h[1:],h[1:]+1]
    pos=np.zeros((64,33,2),int);status=np.zeros_like(pos,dtype=float)
    ii,jj=i[1:],j[1:]
    ids=np.arange(1,1+M)
    pos[ii,jj,0]=ids;pos[ii,jj,1]=ids+M
    status[ii,jj,:]=1/np.sqrt(2);status[0,0,0]=1.
    use=jj==0
    pos[-ii[use],0]=pos[ii[use],0];status[-ii[use],0]=[1/np.sqrt(2),-1/np.sqrt(2)]
    take=tensor(take)
    weight=tensor(np.r_[1.,np.full(P-1,np.sqrt(2))])
    lut=tensor(pos.ravel())
    mul=tensor(status.ravel())
    p=tensor(pois/pi2**2)
    deriv=tensor(1j*pi2*np.stack([kx[:,:33],ky[:,:33],kx[:,:33],ky[:,:33]]))
    def adv(x):
        # inverse transforms for streamfunction derivatives and vorticity derivatives
        cat=torch.stack((p*x,x),dim=1)
        spec=torch.view_as_complex((cat.index_select(-1,lut)*mul).view(-1,2,64,33,2))
        grad=torch.fft.irfft2(spec[:,:,None].expand(-1,-1,2,-1,-1).reshape(-1,4,64,33)*deriv,norm='forward')
        rx,ry,ox,oy=grad.unbind(1)
        tr=torch.fft.rfft2(rx*oy-ry*ox,norm='forward')
        return torch.view_as_real(tr).reshape(-1,64*33*2).index_select(-1,take)*weight
    return adv
def oflow(mat,dt,iscomp=False):
    """Return exact increment maps for a diagonal / complex multiplier; no sign clipping."""
    a=np.array(mat)
    if iscomp:a=np.r_[a[0],a[1:M+1]+1j*a[M+1:],a[1:M+1]+1j*a[M+1:]]
    z=(-fac*dt)*a
    inc=np.expm1(z)
    b=np.ones_like(inc)
    np.divide(inc,z,out=b,where=abs(z)>1.e-16)
    other=np.r_[0,np.arange(M+1,P),np.arange(1,M+1)]
    sign=np.r_[0,-np.ones(M),np.ones(M)]
    forcing=dt*(b.real*f0+sign*b.imag*f0[other])
    return inc.real, sign * inc.imag, forcing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--end", type=int, default=50, choices=range(10, 51))
    p.add_argument("--output", type=Path, default=Path("runs_ns2d/figure5b.csv"))
    args = p.parse_args()
    with np.load(CHECKPOINTS / "figure5b.npz") as data:
        x = tensor(np.tile(data["omega9"], (3, 1)))
        leg = data["laplace"]
        symbol = -np.fft.fft2(data["kernel"])[kx[half].astype(int), ky[half].astype(int)]
        free = np.r_[symbol.real, symbol.imag[1:]]
    po = torch.load(CHECKPOINTS / "poisson2d_diag" / "model_state.pt",
                    map_location="cpu", weights_only=True)
    poisson = (F.softplus(po["raw"].double()) * po["mask"].double()).numpy()
    inv = np.zeros(P)
    inv[1:] = 1 / D[1:]
    adv = advection(np.stack([inv, poisson, poisson]))
    dt = .001
    # Each row holds an independent solver: reference, LegONet, direct convolution.
    maps = [oflow(D, dt/2), oflow(leg, dt/2), oflow(free, dt/2, True)]
    m, c, b = (tensor(np.stack(z)) for z in zip(*maps))
    swap = tensor(np.r_[0, np.arange(M+1, P), np.arange(1, M+1)])

    def linear(a):
        return a + torch.addcmul(torch.addcmul(b, a, m), a.index_select(-1, swap), c)

    def step(a):
        u = linear(a)
        r = adv(u)
        return linear(u + (.5 * dt) * (r + adv(u + dt * r)))

    rows = []
    for t in range(10, args.end + 1):
        for _ in range(1000):
            x = step(x)
        # Packed nonzero coordinates use sqrt(2) weighting, so Parseval applies.
        err = (x[1:] - x[0]).norm(dim=1) / x[0].norm()
        ens = (x[1:].square().sum(1) / x[0].square().sum() - 1).abs()
        rows.append([t, *torch.stack([err, ens], dim=1).flatten().tolist()])
    if not np.isfinite(rows).all():
        raise FloatingPointError("Non-finite comparison")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, rows, header="t,leg_w,leg_z,direct_w,direct_z",
               delimiter=",", comments="", fmt=["%d"] + ["%.15g"] * 4)
    print(f"t={args.end} relative vorticity errors: LegONet {rows[-1][1]:.7g}, "
          f"unconstrained {rows[-1][3]:.7g}")


if __name__ == "__main__":
    main()
