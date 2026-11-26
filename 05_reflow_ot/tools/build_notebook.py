"""Build notebooks/rf_reflow_ot.ipynb from one list of cells.

Run from the project root:  python tools/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS: list[tuple[str, str]] = []


def md(src: str) -> None:
    CELLS.append(("md", src.strip("\n")))


def code(src: str) -> None:
    CELLS.append(("code", src.strip("\n")))


md(
    r"""
# Learning Probability Flows with Neural Networks
## Part 4 - What rectified flow optimises: energy, reflow and optimal transport

**Abstract.** {{abstract}}

### Contents
1. Theory
   - 1.1 Couplings, transport cost and optimal transport · 1.2 Where the energy of the pairs goes · 1.3 Reflow in this picture · 1.4 A gradient at every time, but not a gradient map · 1.5 How far from optimal? · 1.6 In short
2. Setup
3. System, exact moments and the exact field
4. Networks from Part 2
5. Tools
6. Results
   - 6.1 Where the energy goes · 6.2 What reflow changes, and why it stops after one step · 6.3 A gradient at every time · 6.4 ... but not a gradient map · 6.5 How far from optimal transport?
7. Conclusions
8. References
"""
)

md(
    r"""
## 1. Theory

### 1.1 Couplings, transport cost and optimal transport

A **coupling** is a joint distribution of a noise point $X_0 \sim p_0 = \mathcal N(0, I)$ and a data point $X_1 \sim p$. Rectified flow starts from the **independent** coupling: noise and data are drawn separately. Every coupling has a **transport cost**, the mean squared distance between partners, $\mathbb E|X_1 - X_0|^2$.

The coupling with the smallest cost is the **optimal transport (OT)** coupling; its cost is the squared Wasserstein distance

$$W_2^2(p_0, p) = \min_{\text{couplings}} \mathbb E|X_1 - X_0|^2 .$$

**Brenier's theorem** (Brenier, 1991). If $p_0$ has a density, the optimal coupling is a deterministic map, $X_1 = T(X_0)$, and $T = \nabla\varphi$ is the gradient of a convex function. Therefore the Jacobian of the OT map, $DT = \nabla^2\varphi$, is **symmetric and positive definite** at every point. A map whose Jacobian is not symmetric somewhere is not the OT map.

> **Key idea.** Optimal transport has a fingerprint: its map is a gradient, so its Jacobian is symmetric.
"""
)

md(
    r"""
### 1.2 Where the energy of the pairs goes

Let $V = X_1 - X_0$ for the independent pairs, $v^*(t, x) = \mathbb E[V \mid X_t = x]$ the field that 1-RF learns (Part 2, Section 2.3), and $\phi$ the map of its flow, $Z_1 = \phi(Z_0)$. Three relations split the energy of the pairs, $E_{\rm ind} = \mathbb E|V|^2$:

$$E_{\rm ind} = L^* + K, \qquad K = S + C, \qquad W_2^2 \le C \le K \le E_{\rm ind},$$

- $L^* = \int_0^1 \mathbb E|V - v^*(t, X_t)|^2\,dt$ is the loss of the exact field, i.e. the **floor of the training loss**: the energy destroyed by averaging the directions of lines that cross.
- $K = \int_0^1 \mathbb E|v^*(t, X_t)|^2\,dt$ is the kinetic energy of the flow.
- $S = \int_0^1 \mathbb E|(Z_1 - Z_0) - \dot Z_t|^2\,dt$ is the energy spent on curved paths and changes of speed (the straightness of Liu et al., here not divided by the cost as in Part 2).
- $C = \mathbb E|\phi(Z_0) - Z_0|^2$ is the transport cost of the map the flow builds.

**Why.** (a) $V - v^*(t, X_t)$ is orthogonal to every function of $X_t$ (property of the conditional mean), so $\mathbb E|V|^2 = \mathbb E|V - v^*|^2 + \mathbb E|v^*|^2$ at every $t$ - Pythagoras; integrating over $t$ gives the first relation. (b) Along the flow $\dot Z_t = v^*(t, Z_t)$, $Z_t$ has the distribution of $X_t$, and $Z_1 - Z_0 = \int_0^1 \dot Z_t\,dt$; expanding the square in $S$ gives $S = K - C$. (c) $(Z_0, \phi(Z_0))$ is a coupling, so its cost is at least $W_2^2$.

**Computing $L^*$.** Given $X_t = y$, the noise is $X_0 = (y - tX_1)/(1-t)$, so $V = (X_1 - y)/(1-t)$ and the loss at time $t$ is

$$\ell(t) = \mathbb E\big|V - v^*(t, X_t)\big|^2 = \frac{\mathbb E\,\mathrm{tr}\,\mathrm{Var}[X_1 \mid X_t]}{(1-t)^2}.$$

The posterior of $X_1$ is known exactly (Part 2, Section 11.0), so $\ell(t)$ needs only samples of $X_t$, not of the noisy $V$ - a much more precise estimate. As $t \to 1$ the posterior of the noise becomes its prior and $\ell(1) = d = 2$.

> **Key idea.** The loss of 1-RF cannot go below $L^*$. What is left after averaging, $K$, is split into bending, $S$, and actual transport, $C$.
"""
)

md(
    r"""
### 1.3 Reflow in this picture

Reflow trains on the pairs $(Z_0, \phi(Z_0))$. This coupling has energy $C$ instead of $E_{\rm ind}$. Its loss floor is zero if and only if its straight lines never cross; then the next flow follows them exactly, $S = 0$, the map is unchanged, and further reflows change nothing - a **fixed point** (Liu et al., Theorem 3.6). The cost never increases (Theorem 3.5).

**When do straight chords cross?** Two chords $z \to \phi(z)$ and $z' \to \phi(z')$ meet at the same time $t$ only if $(1-t)(z - z') + t\,(\phi(z) - \phi(z')) = 0$, that is, if $\phi(z) - \phi(z')$ points exactly opposite to $z - z'$. If the map is **monotone**,

$$\big\langle z - z',\ \phi(z) - \phi(z')\big\rangle > 0 \quad \text{for all pairs},$$

this never happens: the chords never meet, the reflow coupling is straight, and one reflow already reaches the fixed point.

**But straight is not optimal.** The gradient of a convex function is monotone, but a monotone map need not be a gradient: it may contain a rotation. So a fixed point of reflow need not be the OT map (Liu et al., Section 3.4; Hertrich et al., 2025).

> **Key idea.** Reflow stops as soon as the chords no longer cross. That makes the paths straight - not the map optimal.
"""
)

md(
    r"""
### 1.4 A gradient at every time, but not a gradient map

**The 1-RF field is a gradient at every time.** With Gaussian noise, $p_t(x) = \mathbb E\,\mathcal N\big(x;\ tX_1,\ (1-t)^2 I\big)$. Differentiating gives $\nabla\log p_t(x) = -\mathbb E[X_0 \mid X_t = x]/(1-t)$, and with $x = (1-t)\,\mathbb E[X_0 \mid x] + t\,\mathbb E[X_1 \mid x]$ (Tweedie's formula; Efron, 2011)

$$v^*(t, x) = \frac{x + (1-t)\nabla\log p_t(x)}{t} = \nabla\Big(\frac{|x|^2/2 + (1-t)\log p_t(x)}{t}\Big).$$

So $\nabla v^*$ is symmetric and the curl $\partial_1 v_2 - \partial_2 v_1$ vanishes at every time - as for the field of the OT interpolation (McCann, 1997).

**The map need not be a gradient.** The Jacobian of the flow, $J_t = D\phi_t$, obeys $\dot J_t = \nabla v^*(t, \phi_t)\,J_t$ with $J_0 = I$. Each factor $\nabla v^*$ is symmetric, but $J_1$ is their time-ordered product, and a product of symmetric matrices is symmetric only if they commute (Bansal et al., 2024, Theorem 8). When the principal directions of $\nabla v^*$ turn along a path - for instance where the flow splits between two wells - $J_1$ is not symmetric, and $\phi$ is not the OT map, although its field was a gradient at every instant.

**Measure.** The asymmetry $a = \|J - J^\top\|_F / \|J\|_F$ is $0$ for an OT map. Jacobians of maps and fields are computed exactly with two forward-mode derivatives (Part 3, Section 1.2). To be sure that an asymmetry is a property of the method and not a training error, the **exact** field is integrated as well, in double precision. Its grid over the data coordinate resolves the posterior only for $1 - t \ge 0.01$, so exact and learned maps are compared up to $t = 1 - \delta$, $\delta = 0.01$; over the last stretch $v^* \to x$, whose Jacobian is a multiple of the identity and adds no asymmetry (checked below).

> **Key idea.** "A gradient at every time" is a property of each instant; "a gradient map" is a property of the whole history. Rectified flow has the first; optimal transport needs both.
"""
)

md(
    r"""
### 1.5 How far from optimal?

$W_2^2$ itself is not known, but it can be bracketed:

- **Upper bound:** the cost of any map, here $C$ of the flow.
- **Lower bound (Gelbrich):** $W_2^2(p_0, p)$ is at least the $W_2^2$ between Gaussians with the same means and covariances. For $p_0 = \mathcal N(0, I)$ and $p$ with mean $m$ and covariance $\Sigma$ this is $|m|^2 + \mathrm{tr}\,(I + \Sigma - 2\Sigma^{1/2})$, exact for our target.

So the excess cost of the flow's map over the optimum is at most $C$ minus the Gelbrich bound.

**On samples.** For $n$ noise points $z_i$ and their images $\phi(z_i)$, the pairs $(z_i, \phi(z_i))$ are themselves a coupling of the two samples. The chain $C \ge W_2^2 \ge$ Gelbrich therefore holds **exactly** for the samples, with the Gelbrich bound computed from their own means and covariances. This compares the map with the optimal transport to its own output distribution, which is the right question, and it cannot give a negative excess by chance.
"""
)

md(
    r"""
### 1.6 In short

> 1. **Energy:** $E_{\rm ind} = L^* + S + C$ - loss floor + bending + transport; $W_2^2 \le C$.
> 2. **Reflow** removes $L^*$ and $S$ and keeps $C$; it reaches a fixed point as soon as the chords do not cross, which a monotone map guarantees.
> 3. **Gradient field ≠ gradient map:** the 1-RF field is a gradient at every time, but the Jacobian of the map is symmetric only if the factors along a path commute.
> 4. **Optimality tests:** symmetry of the map's Jacobian (necessary for OT); bounds Gelbrich $\le W_2^2 \le C$.
"""
)

# ==============================================================================================
# 2. Setup
# ==============================================================================================
md(
    r"""
## 2. Setup

**In this step**

1. **2.1** Import the libraries and choose the device.
2. **2.2** Collect all settings in one place (`Config`).
3. **2.3** Create the output folders, fix the colours, define how figures are saved and how results are cached.

> **Running on a CPU.** The networks of Part 2 are read from `../02_boltzmann`; nothing is trained. The computations take about {{runtime}} on a desktop CPU and are stored in `results/`; if these files exist they are loaded and the notebook runs in about a minute.
"""
)

code(
    r"""
# 2.1 Imports and device
%matplotlib inline
import math, os, time, warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from torch.func import jvp

%config InlineBackend.figure_format = "retina"
# torch.func uses torch.jit.script internally, which warns on Python 3.14; harmless here
warnings.filterwarnings("ignore", message=".*torch.jit.script.*", category=FutureWarning)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
F64 = torch.float64
torch.set_num_threads(os.cpu_count())
print(f"torch {torch.__version__} | numpy {np.__version__} | device: {DEV}")
"""
)

code(
    r"""
# 2.2 Configuration
@dataclass(frozen=True)
class Config:
    eps: float = 3.0
    c: float = 1.0
    d: float = 0.5
    temperatures: tuple[float, ...] = (0.5, 1.0, 2.0)

    n_loss: int = 20_000                 # samples of X_t per time node for the loss floor L*
    n_nodes: int = 48                    # Gauss-Legendre nodes in t on [0, 1 - delta]
    delta: float = 0.01                  # last stretch of time, handled analytically or skipped (Section 1.4)
    n_data: int = 2_000_000              # (time, noise, data) triples for the effect of the training data
    n_paths: int = 50_000                # flow paths for S, K and C
    path_steps: int = 64                 # RK4 steps along the 1-RF paths (2-RF: 16)
    n_cost: int = 2_000_000              # one-step 2-RF samples for the precise transport cost
    n_pairs: int = 4_000                 # points for the monotonicity test (16 million pairs)
    n_jac: int = 400                     # points for the Jacobians of the exact and learned maps
    jac_steps: int = 100                 # RK4 steps for the map Jacobians
    chunk: int = 250_000
    seed: int = 2024


CFG = Config()
"""
)

code(
    r"""
# 2.3 Folders, colours, figure saving, result cache
ROOT = Path.cwd().resolve().parent                    # the notebook lives in notebooks/
PART2 = ROOT.parent / "02_boltzmann"
RESULTS_DIR, FIG_DIR = ROOT / "results", ROOT / "figures"
for folder in (RESULTS_DIR, FIG_DIR):
    folder.mkdir(exist_ok=True)

COLORS = {"source": "#8a8984", "target": "#2a78d6", "exact": "#0d366b", "1-RF": "#eb6834", "2-RF": "#9b4dca",
          "L": "#c99a2e", "S": "#eb6834", "C": "#2a78d6"}
TEMP_COLORS = {0.5: "#0d366b", 1.0: "#2a78d6", 2.0: "#86b6ef"}
ASYM_CMAP = LinearSegmentedColormap.from_list("asym", ["#cde2fb", "#6da7ec", "#2a78d6", "#0d366b"])
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
                     "axes.grid": True, "grid.color": "#e4e3de", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def save_figure(fig, name: str) -> None:
    '''Save a figure as PNG and PDF in figures/.'''
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    print(f"saved: figures/{name}.png (+ .pdf)")


def cached(name: str, compute):
    '''Compute once and store in results/<name>.pt; load afterwards.'''
    path = RESULTS_DIR / f"{name}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    out = compute()
    torch.save(out, path)
    return out
"""
)

# ==============================================================================================
# 3. System
# ==============================================================================================
md(
    r"""
## 3. System, exact moments and the exact field

**In this step**

1. Write the potential of Part 2 and the exact density of $x_0$.
2. Compute the exact mean $m$ and covariance $\Sigma$ of the Boltzmann distribution: $x_0$ from a one-dimensional integral, and $x_1 = x_0 - d/2 + \tau\xi$ with $\tau^2 = k_BT/2\varepsilon$, so $\mathrm{Var}\,x_1 = \mathrm{Var}\,x_0 + \tau^2$ and $\mathrm{Cov}(x_0, x_1) = \mathrm{Var}\,x_0$. From them: the energy of the independent pairs, $E_{\rm ind} = 2 + |m|^2 + \mathrm{tr}\,\Sigma$, and the Gelbrich lower bound on $W_2^2$.
3. Write the exact posterior of $X_1$ given $X_t$ (Part 2, Section 11.0), and from it the exact field $v^*$ and the loss density $\ell(t)$ of Section 1.2. Both are written without `no_grad`, so that their Jacobians can be taken.

**Grid.** The posterior is a weighted sum over a grid of values $a$ of the data coordinate $x_0$. The summands are smooth in $a$ and, for $1 - t \ge 0.01$, at least $3$ grid spacings wide, so the grid sum converges exponentially fast: $2\,001$ points agree with the $8\,001$ of Part 2 to $10^{-12}$ in the field and its Jacobian, at a quarter of the cost.
"""
)

code(
    r"""
# 3. Potential, exact moments, exact posterior, exact field and loss density
EPS, C, D = CFG.eps, CFG.c, CFG.d
TEMPS = CFG.temperatures
X_LEFT, X_SADDLE, X_RIGHT = np.sort(np.roots([4 * C, 0.0, -4 * C, 2 * D]).real).tolist()
GRID = torch.linspace(-4.0, 4.0, 200_001, dtype=F64)
A_GRID = torch.linspace(-3.0, 2.5, 2_001, dtype=F64)    # grid over the x_0-coordinate a of a data point (see above)


# --- Step 1: potential and density of x_0 ---
def potential(x: torch.Tensor) -> torch.Tensor:
    '''V(x) for points x of shape (..., 2).'''
    x0, x1 = x[..., 0], x[..., 1]
    return EPS * (C * (x0**2 - 1) ** 2 + (x0 - x1) ** 2 + D * (x0 + x1))


def potential_x0(a: torch.Tensor) -> torch.Tensor:
    '''V_0(a) = eps [c (a^2 - 1)^2 + 2 d a].'''
    return EPS * (C * (a**2 - 1) ** 2 + 2 * D * a)


def density_x0(kT: float, grid: torch.Tensor = GRID) -> torch.Tensor:
    '''Normalised density of x_0.'''
    v = potential_x0(grid)
    w = torch.exp(-(v - v.min()) / kT)
    return w / torch.trapezoid(w, grid)


def exact_sample(n: int, kT: float, seed: int) -> torch.Tensor:
    '''n independent Boltzmann samples: inverse CDF for x_0, then the Gaussian x_1 | x_0.'''
    g = torch.Generator().manual_seed(seed)
    p = density_x0(kT)
    cdf = torch.cat([torch.zeros(1, dtype=F64), torch.cumulative_trapezoid(p, GRID)])
    cdf = cdf / cdf[-1]
    u = torch.rand(n, generator=g, dtype=F64)
    i = torch.searchsorted(cdf, u).clamp(1, len(cdf) - 1)
    x0 = GRID[i - 1] + (u - cdf[i - 1]) / (cdf[i] - cdf[i - 1]) * (GRID[i] - GRID[i - 1])
    x1 = x0 - D / 2 + math.sqrt(kT / (2 * EPS)) * torch.randn(n, generator=g, dtype=F64)
    return torch.stack([x0, x1], dim=1)


# --- Step 2: exact moments, E_ind and the Gelbrich bound ---
def moments(kT: float):
    '''Exact mean m and covariance Sigma of the Boltzmann distribution.'''
    p = density_x0(kT)
    m0 = torch.trapezoid(GRID * p, GRID).item()
    v0 = torch.trapezoid((GRID - m0) ** 2 * p, GRID).item()
    tau2 = kT / (2 * EPS)
    return np.array([m0, m0 - D / 2]), np.array([[v0, v0], [v0, v0 + tau2]])


def sqrtm_psd(S: np.ndarray) -> np.ndarray:
    '''Square root of a symmetric positive semi-definite matrix.'''
    w, U = np.linalg.eigh(S)
    return U @ np.diag(np.sqrt(np.clip(w, 0, None))) @ U.T


def gelbrich(m0, S0, m1, S1) -> float:
    '''W_2^2 between the Gaussians N(m0, S0) and N(m1, S1): a lower bound for any measures with these moments.'''
    r0 = sqrtm_psd(S0)
    return float(np.sum((m0 - m1) ** 2) + np.trace(S0 + S1 - 2 * sqrtm_psd(r0 @ S1 @ r0)))


REF = {}
for kT in TEMPS:
    m, S = moments(kT)
    REF[kT] = {"m": m, "Sigma": S, "E_ind": 2 + float(m @ m + np.trace(S)),
               "gelbrich": gelbrich(np.zeros(2), np.eye(2), m, S)}


# --- Step 3: exact posterior of X_1 given X_t = y, exact field, loss density ---
def posterior(t: float, y: torch.Tensor, kT: float):
    '''Weights w(a) over A_GRID, and mean and variance of the x_1-coordinate of X_1 given a and X_t = y.'''
    s2, tau2 = (1 - t) ** 2, kT / (2 * EPS)
    a = A_GRID.to(y.device)
    m = a - D / 2
    var_y1 = s2 + t**2 * tau2
    y0, y1 = y[:, :1], y[:, 1:]
    logw = -potential_x0(a) / kT - (y0 - t * a) ** 2 / (2 * s2) - (y1 - t * m) ** 2 / (2 * var_y1)
    return a, torch.softmax(logw, dim=1), m + t * tau2 / var_y1 * (y1 - t * m), tau2 * s2 / var_y1


def exact_velocity(t: float, y: torch.Tensor, kT: float, chunk: int = 2048) -> torch.Tensor:
    '''Exact 1-RF field v*(t, y) = (E[X_1 | X_t = y] - y) / (1 - t).'''
    out = []
    for yc in y.split(chunk):
        a, w, mean1, _ = posterior(t, yc, kT)
        e1 = torch.stack([(w * a).sum(1), (w * mean1).sum(1)], dim=1)
        out.append((e1 - yc) / (1 - t))
    return torch.cat(out)


def loss_density(t: float, y: torch.Tensor, kT: float, chunk: int = 2048) -> torch.Tensor:
    '''tr Var[X_1 | X_t = y] / (1 - t)^2 for every y: the loss of the exact field at time t (Section 1.2).'''
    out = []
    for yc in y.split(chunk):
        a, w, mean1, var1 = posterior(t, yc, kT)
        var_a = (w * a**2).sum(1) - (w * a).sum(1) ** 2
        var_b = (w * (var1 + mean1**2)).sum(1) - (w * mean1).sum(1) ** 2
        out.append((var_a + var_b) / (1 - t) ** 2)
    return torch.cat(out)


print(f"{'kT':>5}{'mean m':>20}{'Var x0':>9}{'Var x1':>9}{'E_ind':>9}{'Gelbrich W2^2 >=':>19}")
for kT, r in REF.items():
    print(f"{kT:5.1f}   ({r['m'][0]:+.4f}, {r['m'][1]:+.4f}){r['Sigma'][0, 0]:9.4f}{r['Sigma'][1, 1]:9.4f}"
          f"{r['E_ind']:9.4f}{r['gelbrich']:19.4f}")
"""
)

# ==============================================================================================
# 4. Networks
# ==============================================================================================
md(
    r"""
## 4. Networks from Part 2

**In this step**

1. Define the velocity network exactly as in Part 2, so that the stored weights fit.
2. Load 1-RF and 2-RF at $k_BT = 0.5,\ 1,\ 2$ together with their training-loss histories (mean loss per $100$ iterations).

Nothing is retrained.
"""
)

code(
    r"""
# 4. Velocity networks of Part 2 and their training-loss histories
class VelocityField(nn.Module):
    '''v(t, x): Fourier features of t, concatenated with x, followed by residual SiLU blocks (as in Part 2).'''

    def __init__(self, width: int = 256, blocks: int = 3, n_freq: int = 6):
        super().__init__()
        self.register_buffer("freq", math.pi * 2.0 ** torch.arange(n_freq) / 2)
        self.lift = nn.Linear(2 + 2 * n_freq, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(blocks)
        )
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(width, 2))

    def forward(self, t, x: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(-1, 1).expand(len(x), 1)
        h = self.lift(torch.cat([x, torch.sin(t * self.freq), torch.cos(t * self.freq)], dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


MODELS, LOSS = {}, {}
for k in (1, 2):
    for kT in TEMPS:
        ckpt = torch.load(PART2 / "checkpoints" / f"rf{k}_kT{kT}.pt", map_location="cpu")
        MODELS[k, kT] = VelocityField()
        MODELS[k, kT].load_state_dict(ckpt["state"])
        MODELS[k, kT] = MODELS[k, kT].to(DEV).eval().requires_grad_(False)
        LOSS[k, kT] = ckpt["log"]["loss"]
print(f"loaded {len(MODELS)} networks from {PART2.name}/checkpoints")
"""
)

# ==============================================================================================
# 5. Tools
# ==============================================================================================
md(
    r"""
## 5. Tools

**In this step**

1. **5.1** `rk4_map` - RK4 from $t = 0$ to $t_{\rm end}$, differentiable. `jacobian` - the $2 \times 2$ Jacobian of any pointwise map at all points (two `jvp` passes); `asymmetry` - $\|J - J^\top\|_F / \|J\|_F$.
2. **5.2** `path_energies` - RK4 paths of a flow and, on their nodes, $K = \int \mathbb E|v|^2\,dt$, $S = \int \mathbb E|(Z_1 - Z_0) - v|^2\,dt$ and $C = \mathbb E|Z_1 - Z_0|^2$; `monotonicity` - the smallest cosine between $z - z'$ and $\phi(z) - \phi(z')$ over all pairs (Section 1.3).
3. **5.3** Check `jacobian` on the exact field against central finite differences in double precision.
"""
)

code(
    r"""
# 5.1 RK4 map, Jacobians, asymmetry
def rk4_map(v, z: torch.Tensor, n_steps: int, t_end: float = 1.0) -> torch.Tensor:
    '''n_steps uniform RK4 steps of dx/dt = v(t, x) from t = 0 to t_end (differentiable).'''
    ts = torch.linspace(0.0, t_end, n_steps + 1, dtype=F64).tolist()
    x = z
    for t, t_next in zip(ts[:-1], ts[1:]):
        h = t_next - t
        k1 = v(t, x)
        k2 = v(t + h / 2, x + h / 2 * k1)
        k3 = v(t + h / 2, x + h / 2 * k2)
        k4 = v(t_next, x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def jacobian(f, x: torch.Tensor):
    '''f(x) and J[:, i, j] = d f_i / d x_j at every point (f acts on each point separately).'''
    e0, e1 = torch.zeros_like(x), torch.zeros_like(x)
    e0[:, 0], e1[:, 1] = 1.0, 1.0
    with torch.no_grad():
        y, col0 = jvp(f, (x,), (e0,))
        _, col1 = jvp(f, (x,), (e1,))
    return y, torch.stack([col0, col1], dim=2)


def asymmetry(J: torch.Tensor) -> torch.Tensor:
    '''||J - J^T||_F / ||J||_F for every point: 0 for the Jacobian of a gradient map.'''
    return (J - J.transpose(1, 2)).flatten(1).norm(dim=1) / J.flatten(1).norm(dim=1)


def relative_curl(J: torch.Tensor) -> torch.Tensor:
    '''Mean |d1 v2 - d2 v1| divided by the mean Frobenius norm of the field Jacobian.'''
    return (J[:, 1, 0] - J[:, 0, 1]).abs().mean() / J.flatten(1).norm(dim=1).mean()
"""
)

code(
    r"""
# 5.2 Energies along flow paths; monotonicity of a map
@torch.no_grad()
def path_energies(v, z: torch.Tensor, n_steps: int) -> dict:
    '''RK4 paths from z; K, S (trapezoid on the nodes) and C, with the end points.'''
    ts = torch.linspace(0.0, 1.0, n_steps + 1).tolist()
    x, vel = z.clone(), []
    for t, t_next in zip(ts[:-1], ts[1:]):
        h = t_next - t
        k1 = v(t, x)
        k2 = v(t + h / 2, x + h / 2 * k1)
        k3 = v(t + h / 2, x + h / 2 * k2)
        k4 = v(t_next, x + h * k3)
        vel.append(k1)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    vel.append(v(1.0, x))
    chord = (x - z).to(F64)
    vel = torch.stack(vel).to(F64)                                      # (nodes, n, 2)
    grid = torch.tensor(ts, dtype=F64)
    kin = torch.trapezoid((vel**2).sum(2), grid, dim=0)                 # per path
    bend = torch.trapezoid(((chord - vel) ** 2).sum(2), grid, dim=0)
    cost = (chord**2).sum(1)
    se = lambda a: (a.std() / math.sqrt(len(a))).item()
    return {"K": kin.mean().item(), "S": bend.mean().item(), "C": cost.mean().item(),
            "K_se": se(kin), "S_se": se(bend), "C_se": se(cost), "x1": x.cpu()}


def monotonicity(z: torch.Tensor, x: torch.Tensor) -> tuple[float, float]:
    '''Smallest cosine between z - z' and x - x' over all pairs, and the fraction of negative ones.'''
    dz, dx = z[:, None] - z[None], x[:, None] - x[None]
    cos = (dz * dx).sum(-1) / (dz.norm(dim=-1) * dx.norm(dim=-1)).clamp_min(1e-30)
    cos.fill_diagonal_(1.0)
    return cos.min().item(), (cos < 0).double().mean().item()
"""
)

code(
    r"""
# 5.3 Check: Jacobian of the exact field from jvp vs central finite differences (double precision)
y_check = exact_sample(8, 1.0, seed=3)
for t in (0.2, 0.6, 0.95):
    f = lambda y: exact_velocity(t, y, 1.0)
    _, J_ad = jacobian(f, y_check)
    h = 1e-6
    J_fd = torch.stack([(f(y_check + h * e) - f(y_check - h * e)) / (2 * h)
                        for e in torch.eye(2, dtype=F64)], dim=2)
    rel = ((J_ad - J_fd).flatten(1).norm(dim=1) / J_fd.flatten(1).norm(dim=1)).max().item()
    print(f"t = {t}: max rel. difference {rel:.1e}")
    assert rel < 1e-6, "Jacobian check failed"
print("The forward-mode Jacobian of the exact field agrees with finite differences.")
"""
)

# ==============================================================================================
# 6. Results
# ==============================================================================================
md(
    r"""
## 6. Results

**In this section:** the results, all computed with the exact field and the flows of Part 2. Each subsection ends with **Observations** - what the figure and the numbers show.

### 6.1 Where the energy goes

**In this step**

1. Compute the loss floor $L^*$ with the exact posterior (Section 1.2): Gauss-Legendre quadrature in $t$ on $[0, 1 - \delta]$ with $20\,000$ samples of $X_t$ per node, plus the trapezoid between $\ell(1 - \delta)$ and $\ell(1) = 2$. On the same nodes, compute the error of the 1-RF network, $\varepsilon = \int \mathbb E|v_\theta - v^*|^2\,dt$.
2. Read the training-loss plateau of 1-RF (last $2\,000$ iterations, Part 2). On exact samples the loss of the network is $L^* + \varepsilon$ (the cross term vanishes, Section 1.2). The plateau, however, is measured on the Monte Carlo training data; their effect is computed directly as the loss of the network on the training data minus its loss on exact samples, with the same times and noise ($2\cdot10^6$ triples). Then the plateau should equal $L^* + \varepsilon +$ data effect.
3. Integrate $5\cdot10^4$ paths of 1-RF ($64$ RK4 steps) and compute $K$, $S$ and $C$ along them; $K = E_{\rm ind} - L^*$ from the exact field must agree with $K$ of the flow, and $S + C$ with $K$.
4. Plot the training losses with $L^*$, the loss density $\ell(t)$, and the split $E_{\rm ind} = L^* + S + C$.
"""
)

code(
    r"""
# 6.1 Energy decomposition at every temperature
def loss_floor(kT: float) -> dict:
    '''L* = int_0^1 l(t) dt with the exact posterior, and the error of the 1-RF network,
    eps = int E|v_theta - v*|^2 dt on [0, 1 - delta]; per-sample sums give the standard errors.'''
    xg, wg = np.polynomial.legendre.leggauss(CFG.n_nodes)
    t_end = 1 - CFG.delta
    ts, ws = (xg + 1) / 2 * t_end, wg / 2 * t_end
    x1 = exact_sample(CFG.n_loss, kT, seed=11)
    x0 = torch.randn(CFG.n_loss, 2, generator=torch.Generator().manual_seed(12), dtype=F64)
    total, err = torch.zeros(CFG.n_loss, dtype=F64), torch.zeros(CFG.n_loss, dtype=F64)
    ell = []
    for t, w in zip(ts, ws):
        y = t * x1 + (1 - t) * x0
        l = loss_density(float(t), y, kT)
        with torch.no_grad():
            v_net = MODELS[1, kT](float(t), y.float().to(DEV)).cpu().to(F64)
        total += w * l
        err += w * ((v_net - exact_velocity(float(t), y, kT)) ** 2).sum(1)
        ell.append(l.mean().item())
    l_end = loss_density(t_end, t_end * x1 + (1 - t_end) * x0, kT)
    total += CFG.delta * (l_end + 2.0) / 2                               # last stretch, l(1) = 2
    se = lambda a: (a.std() / math.sqrt(len(a))).item()
    return {"L": total.mean().item(), "L_se": se(total), "eps": err.mean().item(), "eps_se": se(err),
            "t": np.append(ts, [t_end, 1.0]), "ell": np.array(ell + [l_end.mean().item(), 2.0])}


def flow_energies(kT: float) -> dict:
    '''K, S, C along 1-RF and 2-RF paths from the same noise.'''
    z = torch.randn(CFG.n_paths, 2, generator=torch.Generator().manual_seed(CFG.seed)).to(DEV)
    return {"z": z.cpu(), 1: path_energies(MODELS[1, kT], z, CFG.path_steps), 2: path_energies(MODELS[2, kT], z, 16)}


@torch.no_grad()
def data_effect(kT: float) -> tuple[float, float]:
    '''Loss of the 1-RF network on its Monte Carlo training data minus on exact samples (same t and noise).'''
    data = torch.load(PART2 / "data" / f"mc_kT{kT}.pt", weights_only=False)["data"].float()
    g = torch.Generator().manual_seed(31)
    diff = []
    for i in range(0, CFG.n_data, CFG.chunk):
        m = min(CFG.chunk, CFG.n_data - i)
        x1_mc = data[torch.randint(len(data), (m,), generator=g)]
        x1_ex = exact_sample(m, kT, seed=100 + i // CFG.chunk).float()
        x0, t = torch.randn(m, 2, generator=g), torch.rand(m, 1, generator=g)
        loss = lambda x1: ((MODELS[1, kT](t.to(DEV), (t * x1 + (1 - t) * x0).to(DEV)).cpu() - (x1 - x0)) ** 2).sum(1)
        diff.append((loss(x1_mc) - loss(x1_ex)).double())
    d = torch.cat(diff)
    return d.mean().item(), (d.std() / math.sqrt(len(d))).item()


ENERGY = {}
for kT in TEMPS:
    start = time.perf_counter()
    ENERGY[kT] = {"floor": cached(f"loss_floor_kT{kT}", lambda: loss_floor(kT)),
                  "data": cached(f"data_effect_kT{kT}", lambda: data_effect(kT)),
                  "flow": cached(f"flow_energies_kT{kT}", lambda: flow_energies(kT))}
    print(f"k_BT = {kT:g}: ready in {time.perf_counter() - start:.0f} s")

def plateau(k: int, kT: float) -> tuple[float, float]:
    '''Mean training loss over the last 2 000 iterations and its standard error (from 20 blocks of 100).'''
    last = LOSS[k, kT][-20:].to(F64)
    return last.mean().item(), (last.std() / math.sqrt(len(last))).item()


print("\nloss of 1-RF: floor L*, network error eps, effect of the training data, and the training plateau")
print(f"{'kT':>5}{'L* ± s.e.':>19}{'eps ± s.e.':>21}{'data effect ± s.e.':>22}{'sum':>9}{'plateau ± s.e.':>19}")
for kT in TEMPS:
    f, (de, de_se) = ENERGY[kT]["floor"], ENERGY[kT]["data"]
    pl, pl_se = plateau(1, kT)
    print(f"{kT:5.1f}{f['L']:11.4f} ± {f['L_se']:.4f}{f['eps']:12.1e} ± {f['eps_se']:.0e}{de:+13.4f} ± {de_se:.4f}"
          f"{f['L'] + f['eps'] + de:9.4f}{pl:11.4f} ± {pl_se:.4f}")

print("\nenergy of the independent pairs, E_ind = L* + K, and K = S + C along 1-RF paths")
print(f"{'kT':>5}{'E_ind':>9}{'L*':>9}{'K = E-L*':>10}{'K flow ± s.e.':>18}{'S':>8}{'C':>8}{'S+C-K':>10}")
for kT in TEMPS:
    f, e = ENERGY[kT]["floor"], ENERGY[kT]["flow"][1]
    print(f"{kT:5.1f}{REF[kT]['E_ind']:9.4f}{f['L']:9.4f}{REF[kT]['E_ind'] - f['L']:10.4f}{e['K']:9.4f} ± {e['K_se']:.4f}"
          f"{e['S']:8.4f}{e['C']:8.4f}{e['S'] + e['C'] - e['K']:10.1e}")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
for kT in TEMPS:
    it = np.arange(1, len(LOSS[1, kT]) + 1) * 100
    axes[0].plot(it, LOSS[1, kT].numpy(), color=TEMP_COLORS[kT], lw=1.2, label=f"1-RF loss, $k_BT = {kT:g}$")
    axes[0].axhline(ENERGY[kT]["floor"]["L"], color=TEMP_COLORS[kT], ls="--", lw=1)
    axes[1].plot(ENERGY[kT]["floor"]["t"], ENERGY[kT]["floor"]["ell"], color=TEMP_COLORS[kT], lw=1.8,
                 label=f"$k_BT = {kT:g}$")
axes[0].set(xscale="log", ylim=(0.4, 2.6), xlabel="iteration", ylabel="training loss",
            title="Training loss of 1-RF (dashed: $L^*$ of the exact field)")
axes[0].legend(fontsize=9)
axes[1].axhline(2.0, color=COLORS["source"], lw=0.8, ls=":")
axes[1].set(xlabel="$t$", ylabel=r"$\ell(t)$", title=r"Loss of the exact field at time $t$")
axes[1].legend(fontsize=9)
xs = np.arange(len(TEMPS))
bottom = np.zeros(len(TEMPS))
for name, key, color in (("$C$ (transport)", "C", COLORS["C"]), ("$S$ (bending)", "S", COLORS["S"]),
                         ("$L^*$ (loss floor)", "L", COLORS["L"])):
    values = np.array([ENERGY[kT]["floor"]["L"] if key == "L" else ENERGY[kT]["flow"][1][key] for kT in TEMPS])
    axes[2].bar(xs, values, 0.55, bottom=bottom, color=color, label=name)
    bottom += values
axes[2].scatter(xs, [REF[kT]["gelbrich"] for kT in TEMPS], marker="_", s=900, color="black", zorder=3,
                label=r"Gelbrich bound on $W_2^2$")
axes[2].set_xticks(xs, [f"$k_BT = {kT:g}$" for kT in TEMPS])
axes[2].set(ylim=(0, 6.6), ylabel=r"energy", title=r"$E_{\rm ind} = L^* + S + C$ (1-RF)")
axes[2].legend(fontsize=9, loc="upper center", ncol=2)
fig.tight_layout()
save_figure(fig, "energy")
plt.show()
"""
)

md(
    r"""
> **Observations.**
> - {{obs_energy}}
"""
)

md(
    r"""
### 6.2 What reflow changes, and why it stops after one step

**In this step**

1. Compare 1-RF and 2-RF on the same $5\cdot10^4$ noise points: training-loss plateau, $S$, $C$ (paired difference), and the mean distance between the two maps $|\phi_2(z) - \phi_1(z)|$.
2. Test the monotonicity of the 1-RF map on $4\,000$ points ($16$ million pairs): the smallest cosine between $z - z'$ and $\phi(z) - \phi(z')$. Chords can collide only where it reaches $-1$ (Section 1.3).
"""
)

code(
    r"""
# 6.2 1-RF vs 2-RF; monotonicity of the 1-RF map
@torch.no_grad()
def map_monotonicity(kT: float) -> tuple[float, float]:
    '''Monotonicity test of the 1-RF map on CFG.n_pairs noise points.'''
    z = torch.randn(CFG.n_pairs, 2, generator=torch.Generator().manual_seed(5)).to(DEV)
    return monotonicity(z, rk4_map(MODELS[1, kT], z, CFG.path_steps))


MONO = {kT: cached(f"monotonicity_kT{kT}", lambda: map_monotonicity(kT)) for kT in TEMPS}

print(f"{'kT':>5}{'plateau 1-RF':>14}{'plateau 2-RF':>14}{'S 1-RF':>9}{'S 2-RF':>10}{'C 1-RF':>9}"
      f"{'C2 - C1 ± s.e.':>20}{'mean |phi2 - phi1|':>20}{'min cos':>9}{'pairs < 0':>11}")
for kT in TEMPS:
    e = ENERGY[kT]["flow"]
    z, x1, x2 = e["z"].to(F64), e[1]["x1"].to(F64), e[2]["x1"].to(F64)
    dc = ((x2 - z) ** 2).sum(1) - ((x1 - z) ** 2).sum(1)              # paired: same noise for both maps
    print(f"{kT:5.1f}{plateau(1, kT)[0]:14.4f}{plateau(2, kT)[0]:14.1e}{e[1]['S']:9.4f}{e[2]['S']:10.1e}"
          f"{e[1]['C']:9.4f}{dc.mean().item():11.1e} ± {dc.std().item() / math.sqrt(len(dc)):.0e}"
          f"{(x2 - x1).norm(dim=1).mean().item():20.1e}{MONO[kT][0]:9.3f}{MONO[kT][1]:11.1e}")
"""
)

md(
    r"""
> **Observations.**
> - {{obs_reflow}}
"""
)

md(
    r"""
### 6.3 A gradient at every time

**In this step:** compute the relative curl $\mathbb E|\partial_1 v_2 - \partial_2 v_1| / \mathbb E\|\nabla v\|_F$ of the exact field $v^*$, of the 1-RF network and of the 2-RF network at $t = 0.05, 0.25, 0.5, 0.75, 0.95$, on $2\,000$ points $X_t$ of the interpolation at $k_BT = 1$.

**How to read.** The exact field must be curl-free up to rounding (Section 1.4). The curl of the 1-RF network is then its training error in the derivatives - the noise level for the Jacobian tests of Section 6.4. The 2-RF field is not constrained to be a gradient.
"""
)

code(
    r"""
# 6.3 Curl of the exact field and of the networks
TS_CURL = (0.05, 0.25, 0.5, 0.75, 0.95)


def curl_table(kT: float) -> dict:
    x1 = exact_sample(2000, kT, seed=21)
    x0 = torch.randn(2000, 2, generator=torch.Generator().manual_seed(22), dtype=F64)
    out = {"exact": [], 1: [], 2: []}
    for t in TS_CURL:
        xt = t * x1 + (1 - t) * x0
        out["exact"].append(relative_curl(jacobian(lambda y: exact_velocity(t, y, kT), xt)[1]).item())
        for k in (1, 2):
            out[k].append(relative_curl(jacobian(lambda y: MODELS[k, kT](t, y), xt.float().to(DEV))[1]).item())
    return out


CURL = cached("curl_kT1.0", lambda: curl_table(1.0))
print(f"{'field':>14}" + "".join(f"{f't = {t:g}':>11}" for t in TS_CURL))
for name, key in (("exact v*", "exact"), ("1-RF network", 1), ("2-RF network", 2)):
    print(f"{name:>14}" + "".join(f"{c:11.1e}" for c in CURL[key]))
"""
)

md(
    r"""
> **Observations.**
> - {{obs_curl}}
"""
)

md(
    r"""
### 6.4 ... but not a gradient map

**In this step**

1. Integrate the **exact** field with its Jacobian from $400$ noise points to $t = 1 - \delta$ ($100$ RK4 steps, double precision); check the integration with $200$ steps.
2. Do the same with the 1-RF network, and integrate the 1-RF and 2-RF networks to $t = 1$.
3. Compare the asymmetry $\|J - J^\top\|_F / \|J\|_F$ of all maps, and the smallest eigenvalue of the symmetric part of $J$ (positive for a monotone map), at every temperature.
4. Show where in the plane the exact map is least symmetric.
"""
)

code(
    r"""
# 6.4 Jacobian asymmetry of the exact and the learned maps
def map_jacobians(kT: float) -> dict:
    z = torch.randn(CFG.n_jac, 2, generator=torch.Generator().manual_seed(7), dtype=F64)
    t_end = 1 - CFG.delta
    v_exact = lambda t, y: exact_velocity(t, y, kT)
    net = {k: VelocityField().to(DEV).double() for k in (1, 2)}
    for k in (1, 2):
        net[k].load_state_dict(MODELS[k, kT].state_dict())
    out = {"z": z}
    out["x_exact"], out["J_exact"] = jacobian(lambda y: rk4_map(v_exact, y, CFG.jac_steps, t_end), z)
    out["x_exact2"], out["J_exact2"] = jacobian(lambda y: rk4_map(v_exact, y, 2 * CFG.jac_steps, t_end), z)
    out["x_net"], out["J_net"] = jacobian(lambda y: rk4_map(lambda t, x: net[1](t, x), y, CFG.jac_steps, t_end), z)
    out["x_net1"], out["J_net1"] = jacobian(lambda y: rk4_map(lambda t, x: net[1](t, x), y, CFG.jac_steps), z)
    out["x_rf2"], out["J_rf2"] = jacobian(lambda y: rk4_map(lambda t, x: net[2](t, x), y, 1), z)
    return out


JAC = {kT: cached(f"map_jacobians_kT{kT}", lambda: map_jacobians(kT)) for kT in TEMPS}

print(f"{'kT':>5}{'map':>26}{'asym median':>13}{'q90':>10}{'max':>10}{'min eig sym':>13}")
for kT in TEMPS:
    j = JAC[kT]
    rel = lambda A, B: ((A - B).flatten(1).norm(dim=1) / A.flatten(1).norm(dim=1)).max().item()
    for name, key in (("exact, t = 0.99", "J_exact"), ("1-RF network, t = 0.99", "J_net"),
                      ("1-RF network, t = 1", "J_net1"), ("2-RF network, one step", "J_rf2")):
        a = asymmetry(j[key])
        emin = torch.linalg.eigvalsh((j[key] + j[key].transpose(1, 2)) / 2)[:, 0].min().item()
        print(f"{kT:5.1f}{name:>26}{a.median().item():13.2e}{a.quantile(0.9).item():10.2e}{a.max().item():10.2e}"
              f"{emin:13.3f}")
    a_e, a_n = asymmetry(j["J_exact"]), asymmetry(j["J_net"])
    print(f"{'':5}  exact map: 100 vs 200 steps {rel(j['J_exact'], j['J_exact2']):.0e};"
          f"  |J_exact - J_net| / |J| max {rel(j['J_exact'], j['J_net']):.1e};"
          f"  correlation of the asymmetries {torch.corrcoef(torch.stack([a_e, a_n]))[0, 1].item():.3f}\n")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
norm = LogNorm(vmin=1e-3, vmax=3e-1)                                   # one colour scale for all temperatures
for ax, kT in zip(axes, TEMPS):
    j = JAC[kT]
    a = asymmetry(j["J_exact"]).numpy().clip(1e-3, 3e-1)
    sc = ax.scatter(j["x_exact"][:, 0], j["x_exact"][:, 1], c=a, s=12, cmap=ASYM_CMAP, norm=norm, linewidths=0)
    ax.axvline(X_SADDLE, color=COLORS["source"], lw=0.8, ls=":")
    ax.set(xlim=(-2.4, 2.0), ylim=(-2.9, 1.5), aspect="equal", xlabel="$x_0$", ylabel="$x_1$", title=f"$k_BT = {kT:g}$")
fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.01, label=r"$\|J - J^\top\|_F / \|J\|_F$")
fig.suptitle(r"Asymmetry of the Jacobian of the exact 1-RF map, shown at the image points $\phi(z)$")
save_figure(fig, "map_asymmetry")
plt.show()
"""
)

md(
    r"""
> **Observations.**
> - {{obs_asym}}
"""
)

md(
    r"""
### 6.5 How far from optimal transport?

**In this step**

1. Generate $2\cdot10^6$ one-step 2-RF samples (the same map as 1-RF, Section 6.2) in $8$ chunks and compute the cost $C$ of the map.
2. Compute the Gelbrich bound from the means and covariances of the same samples (Section 1.5), and the excess $C -$ Gelbrich; standard errors from the spread over the chunks. The bound with the exact moments of $p$ is printed for comparison.
"""
)

code(
    r"""
# 6.5 Precise transport cost of the map vs the Gelbrich lower bound on W_2^2
@torch.no_grad()
def precise_cost(kT: float) -> list[dict]:
    '''Per chunk of one-step 2-RF samples: cost sum and first and second moments of z and phi(z).'''
    g = torch.Generator().manual_seed(CFG.seed + 1)
    chunks, n = [], 0
    while n < CFG.n_cost:
        z = torch.randn(min(CFG.chunk, CFG.n_cost - n), 2, generator=g).to(DEV)
        x = rk4_map(MODELS[2, kT], z, 1).to(F64).cpu()
        z = z.to(F64).cpu()
        chunks.append({"n": len(z), "c": ((x - z) ** 2).sum().item(), "z": z.sum(0), "zz": z.T @ z,
                       "x": x.sum(0), "xx": x.T @ x})
        n += len(z)
    return chunks


def cost_and_bound(chunks: list[dict]) -> tuple[float, float]:
    '''Cost C of the empirical coupling (z, phi(z)) and the Gelbrich bound from its own moments (C >= bound).'''
    n = sum(c["n"] for c in chunks)
    tot = {k: sum(c[k] for c in chunks) for k in ("c", "z", "zz", "x", "xx")}
    mz, mx = (tot["z"] / n).numpy(), (tot["x"] / n).numpy()
    Sz, Sx = (tot["zz"] / n).numpy() - np.outer(mz, mz), (tot["xx"] / n).numpy() - np.outer(mx, mx)
    return tot["c"] / n, gelbrich(mz, Sz, mx, Sx)


COST = {kT: cached(f"precise_cost_kT{kT}", lambda: precise_cost(kT)) for kT in TEMPS}
print(f"{'kT':>5}{'Gelbrich (p)':>14}{'Gelbrich (map)':>16}{'C of the map ± s.e.':>24}"
      f"{'C - Gelbrich (map) ± s.e.':>29}{'relative':>10}")
for kT in TEMPS:
    cost, bound = cost_and_bound(COST[kT])
    per_chunk = np.array([cost_and_bound([c]) for c in COST[kT]])           # spread over chunks -> s.e.
    k = len(per_chunk)
    se_c, se_x = per_chunk[:, 0].std(ddof=1) / math.sqrt(k), (per_chunk[:, 0] - per_chunk[:, 1]).std(ddof=1) / math.sqrt(k)
    print(f"{kT:5.1f}{REF[kT]['gelbrich']:14.4f}{bound:16.4f}{cost:14.4f} ± {se_c:.4f}"
          f"{cost - bound:19.4f} ± {se_x:.4f}{(cost - bound) / bound:10.2%}")
"""
)

md(
    r"""
> **Observations.**
> - {{obs_cost}}
"""
)

md(
    r"""
## 7. Conclusions

{{conclusions}}
"""
)

md(
    r"""
## 8. References
1. X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. arXiv:2209.03003.
2. Y. Brenier. *Polar factorization and monotone rearrangement of vector-valued functions.* Commun. Pure Appl. Math. 44, 375 (1991).
3. R. J. McCann. *A convexity principle for interacting gases.* Adv. Math. 128, 153 (1997).
4. G. Peyré, M. Cuturi. *Computational Optimal Transport.* Foundations and Trends in Machine Learning 11, 355 (2019). arXiv:1803.00567 - Wasserstein distance, Gaussian formulas, Gelbrich bound.
5. B. Efron. *Tweedie's formula and selection bias.* J. Am. Stat. Assoc. 106, 1602 (2011).
6. J. Hertrich, A. Chambolle, J. Delon. *On the relation between rectified flows and optimal transport.* NeurIPS 2025. arXiv:2505.19712.
7. V. Bansal, S. Roy, A. Rinaldo, P. Sarkar. *On the convergence and straightness of rectified flow.* arXiv:2410.14949 (2024).
"""
)

TEXT: dict[str, str] = {'abstract': 'Parts 2 and 3 used rectified flow as a tool. Here we look at what the method itself does with the energy of the pairs it learns from, and how its result relates to optimal transport (OT). For our double-well target the exact velocity field of 1-RF is known, so quantities that are usually only bounds can be computed exactly. We split the energy of the random noise-data pairs into three parts: the part destroyed by averaging the directions of crossing lines, which is exactly the plateau of the training loss; the part spent on bending the paths; and the transport cost of the map. Reflow removes the first two and keeps the third, and a single reflow is already a fixed point, because the 1-RF map is monotone and its straight chords never collide. Finally we test whether the map is the optimal one. The exact 1-RF field is a gradient at every time, as an OT field is, but the map it produces is not a gradient map: its Jacobian, computed by integrating the exact field, is not symmetric. Rectified flow therefore ends at straight paths, not at optimal transport - although its cost is at most $0.03\\,\\%$ (low temperature) to $5\\,\\%$ (high temperature) above the optimum. The networks of Part 2 are reused; nothing is retrained.', 'runtime': '40 minutes', 'obs_energy': '**The plateau of the training loss is the loss floor.** $L^* = 0.690,\\ 1.037,\\ 1.815$ at $k_BT = 0.5,\\ 1,\\ 2$, against the plateaus $0.690,\\ 1.037,\\ 1.812$ - equal within one combined standard error (at most $0.003$). The network error adds only $\\varepsilon \\approx 1\\text{-}2\\cdot10^{-4}$ and the Monte Carlo training data at most $0.002$. The loss of 1-RF stops falling because it has reached the floor, not because the network is too small or undertrained.\n> - **Why $L^*$ grows with temperature.** $\\ell(0) = \\mathrm{tr}\\,\\Sigma$: at $t = 0$ every data point is a possible partner, so the spread of the target is lost. $\\ell(1) = 2$: at $t = 1$ only the noise is unknown. In between $\\ell$ rises above $2$, because the destination is still uncertain while the noise is already partly fixed (for one Gaussian direction of variance $\\sigma^2$ the peak is $1 + \\sigma^2$ instead of $1$). The wider the target, the larger $\\ell$ at every time.\n> - **Where the energy goes.** Of $E_{\\rm ind} \\approx 5$, the loss floor takes $14\\,\\%$, $20\\,\\%$, $37\\,\\%$ at $k_BT = 0.5,\\ 1,\\ 2$, the bending $S$ $4\\,\\%$, $6\\,\\%$, $10\\,\\%$, and the actual transport $C$ the remaining $83\\,\\%$, $74\\,\\%$, $53\\,\\%$.\n> - The relations of Section 1.2 hold numerically: $K = E_{\\rm ind} - L^*$ of the exact field agrees with $K$ along the flow paths within about one standard error, and $S + C - K$ is at most $1.2\\cdot10^{-4}$.', 'obs_reflow': '**Reflow removes $L^*$ and $S$ and keeps the cost.** The loss plateau drops from $0.69$-$1.81$ to $2\\cdot10^{-7}$ and $S$ from $0.19$-$0.51$ to $3\\cdot10^{-7}$: the reflow coupling is straight. The cost goes down by only $4$-$10\\cdot10^{-5}$ (at most $0.003\\,\\%$), and the two maps differ by $10^{-4}$ on average: 2-RF builds the same map as 1-RF, now along straight lines.\n> - **Why one reflow is enough.** The 1-RF map is monotone at every temperature: among $16$ million pairs not one has a negative cosine; the smallest is $0.43$-$0.84$. Chords could collide only at a cosine of $-1$, so they never do, and the coupling $(Z_0, \\phi(Z_0))$ is already a fixed point of reflow (Section 1.3). A further reflow would return the same map.', 'obs_curl': "The exact field is a gradient to rounding precision: its relative curl is $10^{-16}$-$10^{-14}$ (Tweedie's formula, Section 1.4).\n> - The 1-RF network reproduces this up to its training error: relative curl $2\\cdot10^{-3}$-$2\\cdot10^{-2}$, largest at $t = 0.95$, where the field changes fastest. This is the noise level of the network's derivatives.\n> - The 2-RF field has no reason to be a gradient. For a straight flow $\\phi(z) = z + v(0, z)$, so $\\|J - J^\\top\\|_F = \\sqrt2\\,|\\mathrm{curl}\\,v(0, \\cdot)|$: its curl near $t = 0$ is the asymmetry of the map (Section 6.4) seen in the field. Its measured curl, $5$-$8\\cdot10^{-3}$ at all times, is of the same order as the noise level of 1-RF, so the field test alone does not decide; the map test of Section 6.4, with the exact field, does.", 'obs_asym': "**The exact 1-RF map is not a gradient map.** The asymmetry of its Jacobian has median $0.5\\,\\%$, $0.9\\,\\%$, $2.9\\,\\%$ at $k_BT = 0.5,\\ 1,\\ 2$ and reaches $4\\,\\%$, $26\\,\\%$, $20\\,\\%$. The integration is converged ($100$ and $200$ steps differ by less than $10^{-6}$), so this is a property of the exact flow: rectified flow does not produce the OT map, although its field is a gradient at every time (6.3).\n> - **Where.** The asymmetry is smallest in the middle of the deep well and largest towards the barrier and in the right well - where the flow splits between the wells and the principal directions of $\\nabla v^*$ turn along the paths (Section 1.4). It grows with temperature, as more of the mass takes part in this split.\n> - **The networks reproduce it.** At $k_BT = 1$ and $2$ the learned maps have the same asymmetry, correlated with the exact one ($0.96$, $0.98$). At $k_BT = 0.5$ the effect is small and the network's own derivative error is comparable: learned median $1.0\\,\\%$ against the exact $0.5\\,\\%$, correlation $0.74$. 1-RF to $t = 1$ and one-step 2-RF give the same numbers: the last stretch of time adds nothing, and reflow keeps the asymmetry.\n> - The smallest eigenvalue of the symmetric part of $J$ is positive everywhere ($0.09$-$0.17$): the maps are monotone (6.2) - just not symmetric.", 'obs_cost': '**At low temperature the map is practically optimal in cost.** At $k_BT = 0.5$ the cost exceeds the Gelbrich bound by only $0.0013$, i.e. $0.03\\,\\%$, although the Jacobian shows that the map is not exactly the OT map. At $k_BT = 1$ and $2$ the excess is at most $1.0\\,\\%$ and $5.4\\,\\%$.\n> - **These are upper bounds.** The Gelbrich bound is exact only for Gaussians, and the target becomes strongly non-Gaussian at higher temperature (two wells), so part of the excess is the looseness of the bound, not a suboptimality of the map. The true excess lies between $0$ and these values, and it is not $0$ (Section 6.4).', 'conclusions': '1. **The training loss stops at the loss floor.** The plateau of 1-RF equals $L^*$, the loss of the exact field, within $0.003$ at all temperatures ($0.690$, $1.037$, $1.81$); the network error ($10^{-4}$) and the training data ($\\le 0.002$) add almost nothing. $L^*$ is the energy of the random pairs destroyed by averaging the directions of crossing lines (6.1).\n2. **Energy split.** $E_{\\rm ind} = L^* + S + C$ is $14 + 4 + 83\\,\\%$, $20 + 6 + 74\\,\\%$ and $37 + 10 + 53\\,\\%$ at $k_BT = 0.5,\\ 1,\\ 2$ (6.1).\n3. **Reflow removes $L^*$ and $S$ and keeps $C$.** 2-RF has loss and bending of $10^{-7}$, and the same map and cost as 1-RF to $10^{-4}$ (6.2).\n4. **One reflow is already a fixed point,** because the 1-RF map is monotone (smallest pair cosine $0.43$-$0.84$), so its straight chords never collide (6.2).\n5. **A gradient at every time:** the exact 1-RF field has zero curl ($10^{-16}$) (6.3).\n6. **But not a gradient map:** the Jacobian of the exact flow map is asymmetric (median $0.5$-$2.9\\,\\%$, up to $26\\,\\%$), mostly where the flow splits between the wells, and the learned maps reproduce this. The map of rectified flow, and the fixed point of reflow, is therefore not the optimal-transport map (6.4).\n7. **Yet nearly optimal in cost:** at most $0.03\\,\\%$, $1.0\\,\\%$ and $5.4\\,\\%$ above the optimum at $k_BT = 0.5,\\ 1,\\ 2$ (upper bounds, 6.5).\n\n**In one sentence:** rectified flow makes paths straight, not transport optimal - its map is monotone but not a gradient, and costs only slightly more than the optimal one.'}


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        if kind == "md":
            for key, val in TEXT.items():
                src = src.replace("{{" + key + "}}", val.strip("\n"))
            cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": src})
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = ROOT / "notebooks" / "rf_reflow_ot.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), ensure_ascii=False, indent=1))
    print("wrote", out.relative_to(ROOT))
