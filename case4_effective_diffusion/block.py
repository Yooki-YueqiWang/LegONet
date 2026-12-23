"""Case IV: learned potential and independent cell tables (SI, effective diffusion)."""
import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "broad_03.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fft(u):
    return torch.fft.fft2(u, norm="forward")


def grid(a):
    return torch.fft.ifft2(a, norm="forward").real


class Potential(nn.Module):
    """Even energy density W(p) = 4 [f(p/2) + f(-p/2)]."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
            nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, p):
        a, b = self.net(torch.cat((p, -p)) * 0.5).chunk(2)
        return 4.0 * (a + b)

    def flux(self, p, train=False):
        with torch.enable_grad():
            y = p if p.requires_grad else p.detach().requires_grad_(True)
            return torch.autograd.grad(self(y).sum(), y, create_graph=train)[0]


def load(path=WEIGHTS):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = Potential()
    net.load_state_dict(checkpoint["state"])
    return net.to(DEVICE).eval().requires_grad_(False)


def coefficients(training):
    """Bicubic Hermite representation of the two interpolated flux components."""
    if training:
        with np.load(ROOT / "data" / "cell_train_50.npz") as table:
            u = np.linspace(-3., 3., 50)
            q = table["s"][:, :2].reshape(50, 50, 2)
            q = (q - q[::-1, ::-1]) / 2
    else:
        with np.load(ROOT / "data" / "reference97.npz") as table:
            u = table["grid"]
            q = table["qW"][:, :, :2]
    refined = 193
    y=np.linspace(-3,3,refined);h=y[1]-y[0]
    H=np.array([[1,0,0,0],[0,0,1,0],[-3,3,-2,-1],[2,-2,1,1.]],dtype=float)
    both=[]
    for k in [0,1]:
        obj = RectBivariateSpline(u, u, q[:, :, k], kx=5, ky=5, s=0.)
        v={(i,j):obj(y,y,dx=i,dy=j)*h**(i+j) for i in range(2) for j in range(2)}
        D=np.zeros((refined-1,refined-1,4,4))
        for i in range(4):
            for j in range(4):
                D[:,:,i,j]=v[i//2,j//2][i%2:i%2+refined-1,j%2:j%2+refined-1]
        both.append(H@D@H.T)
    return np.stack(both, axis=2)


class Table:
    def __init__(self, training=False):
        self.c = torch.as_tensor(coefficients(training), dtype=torch.float64, device=DEVICE)
        self.n = len(self.c)

    def __call__(self, p):
        u = (p + 3) * (self.n / 6)
        ij = u.floor().clamp_(0, self.n - 1)
        x, y = (u - ij).split(1, dim=-1)
        i, j = ij.long().unbind(-1)
        a, b, c, d = self.c[i, j].unbind(-1)
        y = y.unsqueeze(-1)
        row = torch.addcmul(a, y, torch.addcmul(b, y, torch.addcmul(c, y, d)))
        a, b, c, d = row.unbind(-1)
        return torch.addcmul(a, x, torch.addcmul(b, x, torch.addcmul(c, x, d)))


class Space:
    def __init__(self,n=64,k=21,dev=DEVICE):
        self.N=n;self.K=k
        a=torch.fft.fftfreq(n,1/n,device=dev,dtype=torch.float64)
        x,y=torch.meshgrid(a,a,indexing='ij')
        self.X=x;self.Y=y
        self.mask=(x.abs()<=k)&(y.abs()<=k)
        self.ik=1j*torch.stack((x,y))
        self.ik32=self.ik.to(torch.complex64)
        self.half=((x>0)|((x==0)&(y>0)))&self.mask
        self.sig=(1+torch.sqrt(x*x+y*y))**(-.5)
        assert int(self.mask.sum())==(2*k+1)**2
    def gradients(self,a):
        return grid((a*self.mask)[:,None]*self.ik).movedim(1,-1).contiguous()
    def divergence(self,q):
        is32=q.dtype==torch.float32
        return (fft(q.movedim(-1,1))*(self.ik32 if is32 else self.ik)).sum(1)*self.mask
    def response(self,net,g,training=False):
        q=net.flux(g.reshape(-1,2),train=training).reshape_as(g)
        return self.divergence(q)
    def apply_table(self,table,g):
        return self.divergence(table(g.reshape(-1,2)).reshape_as(g))
    def from_gaussian(self,rng,B,prior='broad'):
        n=self.N
        def draw(*shape):return torch.randn(*shape,dtype=torch.float64,generator=rng,device=DEVICE)
        h=torch.complex(draw(B,n,n),draw(B,n,n))*self.sig*self.half
        if prior=='broad':
            # Additional band-limited plane-wave fields, never trajectories.
            count=B//2
            s=torch.randint(0,8,(count,),generator=rng,device=DEVICE)
            directions=torch.tensor([[1,0],[0,1],[1,1],[1,-1],[2,1],[2,-1],[1,2],[1,-2]],device=DEVICE)
            xy=directions[s]*torch.randint(1,10,(count,1),generator=rng,device=DEVICE)
            h[:count]=0.
            h[torch.arange(count,device=DEVICE),xy[:,0],xy[:,1]]=torch.complex(draw(count),draw(count))
        a=h+torch.roll(h.flip((-2,-1)),(1,1),(-2,-1)).conj()
        a[:,0,0]=draw(B)
        g=self.gradients(a)
        pre=g.abs().amax((1,2,3))
        peaks=.50+2.50*torch.rand(B,device=DEVICE,generator=rng,dtype=torch.float64)
        a=a*(peaks/pre)[:,None,None]
        return a,pre


def data(space, part, count):
    seed = {"train": 27151, "val": 27152, "test": 27153}[part]
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    table = Table(training=part != "test")
    gradients, targets = [], []
    for j in range(0, count, 128):
        a, _ = space.from_gaussian(rng, min(128, count - j))
        g = space.gradients(a)
        gradients.append(g.float())
        targets.append(space.apply_table(table, g).to(torch.complex64))
    return torch.cat(gradients), torch.cat(targets)


def norm2(f):
    return torch.view_as_real(f).square().sum((-3, -2, -1))


def evaluate(net, space, fields):
    g, target = fields
    pred = torch.cat([space.response(net, x) for x in g.split(16)])
    err = norm2(pred - target).double()
    pct = 100 * (err / norm2(target).double()).sqrt()
    return err.mean().item(), pct.cpu().numpy()


def fit(args, space):
    """Keep the best validation checkpoint. The independent table is used only for testing."""
    if args.output.exists():
        raise FileExistsError(f"Choose a new --output path to preserve {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    net = Potential().to(DEVICE)
    g, y = data(space, "train", args.n_train)
    val = data(space, "val", 512)
    batch = 16
    rng = torch.Generator(device=DEVICE).manual_seed(27154)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-6,
                            fused=DEVICE.type == "cuda")
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5000, gamma=0.25)
    best = float("inf")
    for step in range(1, args.steps + 1):
        start = ((step - 1) * batch) % args.n_train
        if start == 0:
            order = torch.randperm(args.n_train, device=DEVICE, generator=rng)
        idx = order[start:start + batch]
        opt.zero_grad(set_to_none=True)
        loss = norm2(space.response(net, g[idx], training=True) - y[idx]).mean()
        loss.backward()
        opt.step()
        sched.step()
        if step % 625 == 0 or step == args.steps:
            score, _ = evaluate(net, space, val)
            if not np.isfinite(score):
                raise FloatingPointError("Non-finite validation error")
            if score < best:
                best = score
                torch.save({"state": net.state_dict(), "step": step, "validation_loss": score,
                            "n_train": args.n_train, "seed": 17319}, args.output)
            print(f"step={step} validation={score:.7g} best={best:.7g}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path, default=Path("runs_cell/potential.pt"))
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--steps", type=int, default=25000)
    args = p.parse_args()
    if args.n_train < 16 or args.n_train % 16 or args.steps < 1:
        p.error("Use a positive multiple of 16 training fields and at least one step")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(17319)
    space = Space()
    if args.train:
        fit(args, space)
    net = load(args.output if args.train else args.checkpoint)
    _, pct = evaluate(net, space, data(space, "test", 512))
    print(f"512 held-out fields: median={np.median(pct):.6f}% p95={np.percentile(pct, 95):.6f}%")


if __name__ == "__main__":
    main()
