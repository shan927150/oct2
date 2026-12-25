"""Softmax regression (width 0) or a one-hidden-layer tanh MLP, with full-batch optimization.

Objective for deletion weights w (1 keep, 0 delete), with n the full training size:
    F_w(theta) = (1/n) sum_i w_i CE_i(theta) + (lam/2) |theta|^2
Deleting set D is w_i = 0 on D, i.e. epsilon = -1/n per deleted CE with the original denominator and fixed L2.
First-order prediction, no damping and no rescaling:
    dtheta_D = H^-1 (1/n) sum_{i in D} grad CE_i,    df(z) = grad f(z)' dtheta_D
"""

import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from torch.func import grad, jvp, vmap


class Model:
    def __init__(self, x, y, width, lam, n_class=4):
        self.x, self.y = x, y  # training set
        self.n, self.d = x.shape
        self.width, self.lam, self.k = width, lam, n_class
        self.p = (self.d + 1) * n_class if width == 0 else (self.d + 1) * width + (width + 1) * n_class
        self.grad = grad(self.objective) if width else self.linear_grad
        if not width:
            self.X = F.pad(x, (0, 1), value=1.0)
            self.Y = F.one_hot(y, self.k).to(x)

    def logits(self, theta, x):
        d, h, k = self.d, self.width, self.k
        if h == 0:
            return x @ theta[: d * k].view(d, k) + theta[d * k :]
        a, b, c, e = torch.split(theta, [d * h, h, h * k, k])
        return torch.tanh(x @ a.view(d, h) + b) @ c.view(h, k) + e

    def ce(self, theta, x, y):
        return F.cross_entropy(self.logits(theta, x), y, reduction='none')

    def objective(self, theta, w):
        return (w * self.ce(theta, self.x, self.y)).sum() / self.n + self.lam / 2 * (theta @ theta)

    def linear_grad(self, theta, w):
        p = (self.X @ theta.view(-1, self.k)).softmax(1)
        return (self.X.T @ (w[:, None] * (p - self.Y))).ravel() / self.n + self.lam * theta

    def hvp(self, theta, w, v):
        if not self.width:
            p = (self.X @ theta.view(-1, self.k)).softmax(1)
            dz = self.X @ v.view(-1, self.k)
            dp = p * (dz - (p * dz).sum(1, keepdim=True))
            return (self.X.T @ (w[:, None] * dp)).ravel() / self.n + self.lam * v
        return jvp(lambda t: self.grad(t, w), (theta,), (v,))[1]

    def init(self, seed):
        g = torch.Generator().manual_seed(seed)
        theta = torch.zeros(self.p, dtype=torch.float64)
        if self.width:
            d, h, k = self.d, self.width, self.k
            theta[: d * h] = torch.randn(d * h, generator=g, dtype=torch.float64) / d**0.5
            theta[d * h + h : d * h + h + h * k] = (
                torch.randn(h * k, generator=g, dtype=torch.float64) / h**0.5
            )
        return theta.to(self.x)

    def hessian(self, theta):
        w = torch.ones(self.n).to(self.x)
        if not self.width:
            p = (self.X @ theta.view(-1, self.k)).softmax(1)
            h = self.x.new_empty(self.p, self.p)
            for a in range(self.k):
                for b in range(a + 1):
                    u = p[:, a] * (float(a == b) - p[:, b])
                    block = self.X.T @ (u[:, None] * self.X) / self.n
                    h[a :: self.k, b :: self.k] = block
                    h[b :: self.k, a :: self.k] = block.T
            h.diagonal().add_(self.lam)
            return h
        # Construct the dense MLP Hessian a block at a time, without a full identity.
        h = self.x.new_empty(self.p, self.p)
        for start in range(0, self.p, 64):
            block = h[start : start + 64]
            basis = torch.zeros_like(block)
            basis[:, start:].diagonal().fill_(1.0)
            block.copy_(vmap(lambda v: self.hvp(theta, w, v))(basis))
        return h

    def newton(self, theta, w, pinv=None, tol=1e-10, max_iter=100):
        """Newton-CG with line search from theta. pinv preconditions CG. Returns theta and |grad|."""
        g = self.grad(theta, w)
        for _ in range(max_iter):
            if g.norm() <= tol:
                break
            step = self.cg(theta, w, -g, pinv)
            f, slope, t = self.objective(theta, w), g @ step, 1.0
            while t > 1e-8:
                new = theta + t * step
                gn = self.grad(new, w)
                if self.objective(new, w) <= f + 1e-4 * t * slope or (
                    g.norm() < 1e-7 and gn.norm() < 0.5 * g.norm()
                ):
                    break
                t /= 2
            else:
                break
            theta, g = new, gn
        return theta, float(g.norm())

    def cg(self, theta, w, b, pinv, max_iter=500):
        prec = (lambda r: pinv @ r) if pinv is not None else (lambda r: r)
        x, r = torch.zeros_like(b), b.clone()
        z = prec(r)
        q, rz, stop = z.clone(), r @ z, min(1e-2, float(b.norm()) ** 0.5) * b.norm()
        for i in range(max_iter):
            hq = self.hvp(theta, w, q)
            curv = q @ hq
            if curv <= 0:  # possible only for the MLP: fall back to the preconditioned gradient
                return x if i else z
            a = rz / curv
            x, r = x + a * q, r - a * hq
            if r.norm() <= stop:
                break
            z = prec(r)
            rz_new = r @ z
            q, rz = z + rz_new / rz * q, rz_new
        return x

    def fit(self, w, seed):
        """From the random initialization: L-BFGS, then Newton-CG to a small gradient."""

        def fun(t):
            t = torch.from_numpy(t).to(self.x)
            return float(self.objective(t, w)), self.grad(t, w).cpu().numpy()

        out = minimize(
            fun,
            self.init(seed).cpu().numpy(),
            jac=True,
            method='L-BFGS-B',
            options={'maxiter': 20000, 'maxfun': 40000, 'maxcor': 30, 'ftol': 0, 'gtol': 1e-7},
        )
        return self.newton(torch.from_numpy(out.x).to(self.x), w)

    def outputs(self, theta, x, y):
        """[2, m]: CE and 1 - p(y)."""
        ce = self.ce(theta, x, y)
        return torch.stack([ce, -torch.expm1(-ce)])

    def train_grads(self, theta):
        """[n, P] gradient of each training CE, without the L2 term."""
        return vmap(grad(lambda t, a, b: self.ce(t, a[None], b[None])[0]), (None, 0, 0), chunk_size=256)(
            theta, self.x, self.y
        )

    def output_grads(self, theta, x, y):
        """[2, m, P] gradients of CE and 1 - p(y). The second is p(y) times the first."""
        g = vmap(grad(lambda t, a, b: self.ce(t, a[None], b[None])[0]), (None, 0, 0), chunk_size=256)(
            theta, x, y
        )
        return torch.stack([g, torch.exp(-self.ce(theta, x, y))[:, None] * g])
