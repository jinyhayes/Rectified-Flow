"""Build notebooks/rf_boltzmann_generator.ipynb from one list of cells.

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
## Part 3 - Rectified Flow as a Boltzmann generator

**Abstract.** In Part 2 a rectified flow learned the Boltzmann distribution of the tilted double well from Metropolis data. It reproduced the bulk of the distribution well, but it could not be better than its data: at $k_BT = 0.5$ it gave the rare right well only about $40\,\%$ of its true weight. Here we ask whether correct Boltzmann averages can be obtained from a flow that is itself not exactly correct. The answer uses a property of the flow that Part 2 did not exploit: a flow is an invertible map, so the probability density $q(x)$ of every generated sample is known exactly. Comparing it with the Boltzmann factor gives each sample a weight $w = e^{-V/k_BT}/q$, and weighted averages are unbiased whatever the errors of the flow - the idea of a Boltzmann generator (Noé et al., 2019). We compute $\log q$ exactly from the Jacobian of the RK4 map, check how well the flows of Part 2 learned the density, use the weights to correct averages and the weight of the rare well, estimate the partition function and free energies, and show where the method breaks down. Finally, a flow trained at a higher temperature serves as the generator for the low one: it determines the weight of the rare well to $0.6\,\%$ - per sample just as precisely as the direct temperature reweighting of the Metropolis data - but its efficiency decays exponentially with the size of the system. The trained networks and Monte Carlo data of Part 2 (`../02_boltzmann`) are reused; nothing is retrained.

### Contents
1. Theory
   - 1.1 The problem · 1.2 Density of a flow sample · 1.3 Reweighting · 1.4 What reweighting cannot fix · 1.5 Partition function and free energy · 1.6 Reweighting from another temperature · 1.7 In short
2. Setup
3. System and exact reference values
4. Networks and data from Part 2
5. Exact log-density of the RK4 map
6. Results
   - 6.0 Runs · 6.1 Density quality · 6.2 Reweighted averages · 6.3 The rare well · 6.4 $Z$ and $F$ · 6.5 A worse flow · 6.6 A generator from a higher temperature
7. Conclusions
8. References
"""
)

md(
    r"""
## 1. Theory

### 1.1 The problem

In Part 2 the flow was used as a **sampler**: draw noise $z \sim \mathcal N(0, I)$ and move it along the learned field to $x = \Phi(z)$.

These samples follow the distribution $q$ that the network has learned, not the true Boltzmann distribution $p$. An average over them is an average over $q$. So every error of the network - and every error of its training data - goes straight into the result, and nothing in the samples tells us how large it is.

To correct the samples we need one more piece of information for each of them: the value $q(x)$.

> **Key idea.** A sampler alone cannot correct itself. A sampler that also knows the density of its own samples can.
"""
)

md(
    r"""
### 1.2 Density of a flow sample

The flow map $\Phi$ is smooth and invertible. For such maps probability is conserved, which gives the **change-of-variables formula**:

$$\log q(x) = \log p_0(z) - \log\big|\det D\Phi(z)\big|, \qquad x = \Phi(z).$$

- $p_0$ is the Gaussian density of the noise - known.
- $\det D\Phi(z)$ is the factor by which the map stretches a small area around $z$. If the map spreads the noise over a larger area, the same probability is diluted and the density drops.

**Which map exactly?** The samples are not produced by the exact ODE but by $N$ steps of RK4, a slightly different map $\Phi_N$. For the weights to be correct, $q$ must be the density of the samples we **actually have**, so we use the Jacobian of $\Phi_N$ itself. Then $q$ contains no integration error at all. (The textbook alternative - integrating the divergence of the field along the path - would be the density of the exact ODE and would mix in the RK4 error.)

**How it is computed.** In two dimensions $D\Phi_N$ is a $2 \times 2$ matrix. Forward-mode differentiation (`torch.func.jvp`) gives one column per pass, so two passes give the whole matrix for all points at once - about three times the cost of plain sampling.

> **Key idea.** The density is taken of the map that actually produced the samples, so it is exact up to rounding.
"""
)

md(
    r"""
### 1.3 Reweighting

We want averages over $p$ but have samples from $q$. Multiplying and dividing by $q$:

$$\langle A\rangle_p = \int A\,p\,dx = \mathbb E_q\Big[A\,\frac{p}{q}\Big].$$

So every sample gets the **weight** $w_i = e^{-V(x_i)/k_BT}/q(x_i)$, and

$$\widehat{\langle A\rangle} = \frac{\sum_i w_i\,A(x_i)}{\sum_i w_i}.$$

- The unknown normalisation $Z$ of $p$ cancels in the ratio - as in Metropolis, only ratios of Boltzmann factors are needed.
- A region the flow samples **too rarely** ($q < p$) gets weights above $1$; a region sampled **too often** gets weights below $1$.
- Unlike Metropolis samples, flow samples are **independent**: no autocorrelation, no thinning.

**Diagnostics.**
- **Efficiency** $n_{\rm eff}/n$ with $n_{\rm eff} = (\sum w)^2/\sum w^2$. If the flow were perfect, all weights would be equal and $n_{\rm eff} = n$. The more uneven the weights, the fewer samples effectively carry the result.
- **Standard error** of a reweighted average: $\mathrm{s.e.}^2 \approx \sum_i \bar w_i^2\,(A_i - \widehat{\langle A\rangle})^2$ with $\bar w_i = w_i/\sum_j w_j$.
- **Quality of the learned density:** $\mathrm{KL}(q\|p) = \mathbb E_q[\log q - \log p] \ge 0$. It needs the exact normalised $p$, which we have only because our system is solvable; it is a check, not part of the method.

> **Key idea.** The flow does not have to be exact. It proposes configurations and tells us how often it proposes them; the Boltzmann factor corrects the rest.
"""
)

md(
    r"""
### 1.4 What reweighting cannot fix

- Reweighting corrects wrong **amounts** of mass: if the flow puts the rare well in the right place but with too little mass, its samples get larger weights.
- It cannot correct **missing** mass: where the flow almost never puts samples ($q \approx 0$), no weight can bring that region back. The estimate is then wrong, and its error bar - computed from the same samples - does not show it.

So the work is divided: **the flow has to cover the target, the weights fix the amounts.** Section 6.5 shows what happens when the first part fails.

> **Key idea.** The flow has to cover the target; the weights fix the amounts.
"""
)

md(
    r"""
### 1.5 Partition function and free energy

The plain mean of the weights estimates the partition function:

$$\widehat Z = \frac1n\sum_i w_i \;\to\; \int e^{-V/k_BT}\,dx = Z, \qquad F = -k_BT\ln Z.$$

This is something Metropolis cannot give at all: it only ever uses ratios of Boltzmann factors, so $Z$ never appears.

The **free-energy difference between the wells** - which well is more stable, and by how much - follows from their reweighted weights:

$$\Delta F_{R-L} = -k_BT\ln\frac{P(\text{right})}{P(\text{left})}.$$

For our solvable potential both $Z$ and $\Delta F$ are known exactly, so both estimates can be checked.
"""
)

md(
    r"""
### 1.6 Reweighting from another temperature

Nothing in Section 1.3 requires the generator to be trained at the target temperature. Any generator with a known density can be reweighted to any target, with the same weight $w = e^{-V(x)/k_BT}/q(x)$.

**Why a higher temperature helps.** A flow trained at $T' > T$ produces a broader distribution that crosses the barrier easily: at $k_BT' = 2$ the right well holds $6\,\%$ of the mass, at $k_BT = 0.5$ only $10^{-5}$. Reweighted to $T$, its right-well samples get small weights - but there are many of them.

- **Gain - coverage.** The error of $P(\text{right})$ is set by the effective number of samples **in the right well**, $n_{\rm eff,R} = (\sum_R w)^2/\sum_R w^2$, not by the global $n_{\rm eff}$.
- **Price - efficiency.** $q$ is now far from $p$, the weights spread, and the global $n_{\rm eff}/n$ drops.
- **Why higher, not lower.** A broader generator gives bounded weights. A narrower one would leave parts of the target uncovered (Section 1.4).

**The same idea without a flow.** Metropolis configurations sampled at $T'$ can be reweighted directly, $w = e^{-V(x)\,(1/k_BT - 1/k_BT')}$ (single-histogram reweighting, Ferrenberg and Swendsen, 1988). So the idea itself is not new. The flow adds three things: any number of independent samples; the exact density of every sample, so there is no need to trust that a chain has equilibrated; and the absolute partition function (Section 1.5), where Metropolis reweighting gives only the ratio $Z_T/Z_{T'}$.

**Limit - system size.** Let $\eta = (\mathbb E_q w)^2/\mathbb E_q w^2$ be the efficiency, the population value of $n_{\rm eff}/n$. For $N$ independent copies of the system, generated by the product of the per-copy flows, the weights multiply and

$$\eta_N = \eta^N .$$

The efficiency decays exponentially with the size of the system, and the faster the further $q$ is from $p$. In interacting systems the same happens, because energy fluctuations grow with $N$. This is why simulations reweight only between close temperatures (replica exchange), and why a generator at the target temperature, with $\eta$ close to $1$, scales far better than one at a distant temperature.

> **Key idea.** In a small system, covering the region that determines the answer matters more than global efficiency. In a large system, global efficiency decides whether reweighting works at all.
"""
)

md(
    r"""
### 1.7 In short

> 1. **Density:** $\log q(x) = \log p_0(z) - \log|\det D\Phi_N(z)|$, with the exact Jacobian of the RK4 map (two `jvp` passes).
> 2. **Weights:** $w = e^{-V/k_BT}/q$; weighted averages are unbiased for any flow that covers the target.
> 3. **Diagnostics:** $n_{\rm eff}/n$ (efficiency), $\mathrm{KL}(q\|p)$ (quality of the learned density), $\det D\Phi_N > 0$ (invertibility).
> 4. **Bonus:** the mean weight gives $Z$ and the free energy; the reweighted well weights give $\Delta F$.
> 5. **Other temperatures:** a flow trained at a higher temperature covers rare states better and can be reweighted to the target, at the price of efficiency, which decays as $\eta^N$ with system size.
"""
)

md(
    r"""
## 2. Setup

**In this step**

1. **2.1** Import the libraries and choose the device.
2. **2.2** Collect all settings in one place (`Config`).
3. **2.3** Create the output folders, fix the colours, define how figures are saved and how results are cached.

> **Running on a CPU.** The networks and Monte Carlo data of Part 2 are read from `../02_boltzmann`. The reweighting runs take about an hour on a desktop CPU and are stored in `results/`; if these files exist they are loaded and the notebook runs in under a minute.
"""
)

code(
    r"""
# 2.1 Imports and device
%matplotlib inline
import math, os, time, warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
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

    # flows of Part 2 and their RK4 steps: 1-RF needs many steps, 2-RF is straight and needs one
    flows: tuple[tuple[str, str, int], ...] = (("1-RF", "rf1", 16), ("2-RF", "rf2", 1))
    n_eval: dict = None                  # samples per (flow, kT), set below
    n_big: int = 10_000_000              # one-step 2-RF samples for the rare-well check (weights only in the right well)
    n_keep: int = 20_000                 # samples kept for figures
    chunk: int = 50_000                  # points per batch with Jacobians
    chunk_fast: int = 250_000            # points per batch without Jacobians
    seed: int = 2024


CFG = Config(n_eval={"1-RF": 50_000, "2-RF": 1_000_000})
"""
)

code(
    r"""
# 2.3 Folders, colours, figure saving
ROOT = Path.cwd().resolve().parent                    # the notebook lives in notebooks/
PART2 = ROOT.parent / "02_boltzmann"
RESULTS_DIR, FIG_DIR = ROOT / "results", ROOT / "figures"
for folder in (RESULTS_DIR, FIG_DIR):
    folder.mkdir(exist_ok=True)

COLORS = {"source": "#8a8984", "target": "#2a78d6", "data": "#1baf7a", "1-RF": "#eb6834", "2-RF": "#9b4dca",
          "reweighted": "#0d366b"}
TEMP_COLORS = {0.5: "#0d366b", 1.0: "#2a78d6", 2.0: "#86b6ef"}
DIVERGING = LinearSegmentedColormap.from_list("logw", ["#eb6834", "#fcfcfb", "#2a78d6"])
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

md(
    r"""
## 3. The system and exact reference values

**In this step**

1. Write the potential of Part 2, $V(x_0, x_1) = \varepsilon\,[\,c\,(x_0^2 - 1)^2 + (x_0 - x_1)^2 + d\,(x_0 + x_1)\,]$, and its one-dimensional part $V_0$.
2. Compute the exact partition function and the exact reference values.

**Exact partition function.** The potential separates into a one-dimensional part in $x_0$ and a Gaussian in $x_1$ (Part 2, Section 4.1), so $Z$ is a one-dimensional integral:

$$Z = \int e^{-V_0(a)/k_BT}\,da \cdot \sqrt{\pi k_BT/\varepsilon} \cdot e^{\varepsilon d^2/4k_BT}.$$

From it follow the exact $P(\text{right})$, $\langle x_0\rangle$, $\langle V\rangle$, $\log Z$, $F$ and $\Delta F$. They are used **only to check** the results; neither the flow nor the reweighting uses them.
"""
)

code(
    r"""
# 3. Potential and exact reference values
EPS, C, D = CFG.eps, CFG.c, CFG.d
TEMPS = CFG.temperatures
X_LEFT, X_SADDLE, X_RIGHT = np.sort(np.roots([4 * C, 0.0, -4 * C, 2 * D]).real).tolist()
GRID = torch.linspace(-4.0, 4.0, 200_001, dtype=F64)


def potential(x: torch.Tensor) -> torch.Tensor:
    '''V(x) for points x of shape (..., 2).'''
    x0, x1 = x[..., 0], x[..., 1]
    return EPS * (C * (x0**2 - 1) ** 2 + (x0 - x1) ** 2 + D * (x0 + x1))


def potential_x0(a: torch.Tensor) -> torch.Tensor:
    '''V_0(a) = eps [c (a^2 - 1)^2 + 2 d a]: V minimised over x_1, up to the constant -eps d^2 / 4.'''
    return EPS * (C * (a**2 - 1) ** 2 + 2 * D * a)


def density_x0(kT: float, grid: torch.Tensor = GRID) -> torch.Tensor:
    '''Normalised density of x_0.'''
    v = potential_x0(grid)
    w = torch.exp(-(v - v.min()) / kT)
    return w / torch.trapezoid(w, grid)


def log_z(kT: float) -> float:
    '''Exact log Z, Z = int exp(-V / kT) dx over the plane.'''
    v = potential_x0(GRID)
    z0 = torch.trapezoid(torch.exp(-(v - v.min()) / kT), GRID)
    return (torch.log(z0) - v.min() / kT + 0.5 * math.log(math.pi * kT / EPS) + EPS * D**2 / (4 * kT)).item()


def reference(kT: float) -> dict:
    '''Exact P(right), <x_0>, <V>, log Z, F and Delta F_{R-L}.'''
    p = density_x0(kT)
    p_right = torch.trapezoid(p * (GRID > X_SADDLE), GRID).item()
    lz = log_z(kT)
    return {"p_right": p_right,
            "mean_x0": torch.trapezoid(GRID * p, GRID).item(),
            "mean_v": (torch.trapezoid(potential_x0(GRID) * p, GRID) + kT / 2 - EPS * D**2 / 4).item(),
            "log_z": lz, "free_energy": -kT * lz,
            "delta_f": -kT * math.log(p_right / (1 - p_right))}


REF = {kT: reference(kT) for kT in TEMPS}
print(f"{'kT':>5}{'P(right)':>12}{'<x0>':>10}{'<V>':>10}{'log Z':>10}{'F':>10}{'dF(R-L)':>10}")
for kT, r in REF.items():
    print(f"{kT:5.1f}{r['p_right']:12.3e}{r['mean_x0']:10.4f}{r['mean_v']:10.4f}{r['log_z']:10.4f}"
          f"{r['free_energy']:10.4f}{r['delta_f']:10.4f}")
"""
)

md(
    r"""
## 4. Networks and data from Part 2

**In this step**

1. Define the velocity network exactly as in Part 2, so that the stored weights fit.
2. Load the trained 1-RF and 2-RF at $k_BT = 0.5,\ 1,\ 2$, and the 1-RF trained at $k_BT = 1$ on only $1\,000$ and $10\,000$ configurations (the deliberately worse flows of Section 6.5).
3. Load the Monte Carlo chain averages of Part 2 with their block standard errors - the baseline that reweighting has to beat.

Nothing is retrained.
"""
)

code(
    r"""
# 4. Velocity networks and Monte Carlo results of Part 2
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


def load_flow(name: str) -> nn.Module:
    '''Trained network checkpoints/<name>.pt of Part 2 (EMA weights).'''
    model = VelocityField()
    model.load_state_dict(torch.load(PART2 / "checkpoints" / f"{name}.pt", map_location="cpu")["state"])
    return model.to(DEV).eval().requires_grad_(False)


MODELS = {(label, kT): load_flow(f"{prefix}_kT{kT}") for label, prefix, _ in CFG.flows for kT in TEMPS}
MODELS["1-RF", "n1000"] = load_flow("rf1_kT1.0_n1000")
MODELS["1-RF", "n10000"] = load_flow("rf1_kT1.0_n10000")
STEPS = {label: n for label, _, n in CFG.flows}
MC = {kT: torch.load(PART2 / "data" / f"mc_kT{kT}.pt", weights_only=False) for kT in TEMPS}
print(f"loaded {len(MODELS)} networks and {len(MC)} Monte Carlo runs from {PART2.name}/")
"""
)

md(
    r"""
## 5. Exact log-density of the RK4 map

**In this section:** the tools of Sections 1.2-1.3 (5.1, 5.3) and the check of the Jacobian (5.2).

**In this step**

1. **5.1** `rk4_map` - the RK4 sampler of Part 2, written so that it can be differentiated. `flow_with_logq` - returns, for every noise point, the sample $x$, its density $\log q(x)$ and $\det D\Phi_N$, from two `jvp` passes ($D\Phi_N e_1$ and $D\Phi_N e_2$).
2. **5.2** Check the determinant against central finite differences of $\Phi_N$ in double precision; the cell stops with an error if they differ by more than $10^{-6}$.
3. **5.3** `reweight` - generate samples in chunks and keep only running sums: raw and weighted averages, everything needed for the standard errors and $n_{\rm eff}$, $\widehat Z$, the KL estimate and $x_0$-histograms. No sample needs to be stored. `estimates` turns the sums into the final numbers.

The weights use only $V$ and $q$: $\log w = -V(x)/k_BT - \log q(x)$. The exact $\log p$ enters only the KL check.
"""
)

code(
    r"""
# 5.1 RK4 map, its exact Jacobian and the log-density of its samples
def rk4_map(v, z: torch.Tensor, n_steps: int) -> torch.Tensor:
    '''N uniform RK4 steps of dx/dt = v(t, x) from t = 0 to 1 (differentiable).'''
    ts = torch.linspace(0.0, 1.0, n_steps + 1).tolist()
    x = z
    for t, t_next in zip(ts[:-1], ts[1:]):
        h = t_next - t
        k1 = v(t, x)
        k2 = v(t + h / 2, x + h / 2 * k1)
        k3 = v(t + h / 2, x + h / 2 * k2)
        k4 = v(t_next, x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def flow_with_logq(v, z: torch.Tensor, n_steps: int):
    '''x = Phi_N(z), log q(x) = log N(z; 0, I) - log|det D Phi_N(z)|, and det D Phi_N(z).'''
    f = lambda y: rk4_map(v, y, n_steps)
    e0, e1 = torch.zeros_like(z), torch.zeros_like(z)
    e0[:, 0], e1[:, 1] = 1.0, 1.0
    with torch.no_grad():
        x, col0 = jvp(f, (z,), (e0,))                  # first column of the Jacobian of every point
        _, col1 = jvp(f, (z,), (e1,))                  # second column
    det = col0[:, 0] * col1[:, 1] - col0[:, 1] * col1[:, 0]
    log_p0 = -0.5 * (z**2).sum(1) - math.log(2 * math.pi)
    return x, log_p0 - torch.log(det.abs()), det
"""
)

code(
    r"""
# 5.2 Check: Jacobian from jvp vs central finite differences (double precision)
def fd_det(v, z: torch.Tensor, n_steps: int, h: float = 1e-5) -> torch.Tensor:
    '''det D Phi_N(z) from central differences.'''
    cols = []
    for j in range(2):
        e = torch.zeros_like(z)
        e[:, j] = h
        cols.append((rk4_map(v, z + e, n_steps) - rk4_map(v, z - e, n_steps)) / (2 * h))
    return cols[0][:, 0] * cols[1][:, 1] - cols[0][:, 1] * cols[1][:, 0]


z_check = torch.randn(8, 2, generator=torch.Generator().manual_seed(1), dtype=F64).to(DEV)
print(f"{'flow':>6}{'kT':>5}{'max rel. diff of det (jvp vs finite differences)':>52}")
for label, _, n in CFG.flows:
    for kT in TEMPS:
        v64 = deepcopy(MODELS[label, kT]).double()
        with torch.no_grad():
            det_fd = fd_det(v64, z_check, n)
        _, _, det_ad = flow_with_logq(v64, z_check, n)
        rel = ((det_ad - det_fd).abs() / det_fd.abs()).max().item()
        print(f"{label:>6}{kT:5.1f}{rel:52.1e}")
        assert rel < 1e-6, "Jacobian check failed"
print("The forward-mode Jacobian agrees with finite differences.")
"""
)

code(
    r"""
# 5.3 Reweighting with running sums over chunks
EDGES = torch.linspace(-2.4, 2.0, 89, dtype=F64)       # x_0-bins for the reweighted histograms


def observables(x: torch.Tensor) -> dict:
    '''Observables A(x) whose Boltzmann averages are estimated.'''
    return {"p_right": (x[:, 0] > X_SADDLE).to(F64), "mean_x0": x[:, 0], "mean_v": potential(x)}


@torch.no_grad()
def reweight(v, n_steps: int, kT: float, n: int, seed: int, keep: int = CFG.n_keep) -> dict:
    '''Sample n points, compute log q and the weights, return running sums and a few kept samples.'''
    g = torch.Generator().manual_seed(seed)
    lz = REF[kT]["log_z"]
    acc = {"n": 0, "sw": 0.0, "sw2": 0.0, "kl": 0.0, "kl2": 0.0, "min_det": math.inf,
           "hist_raw": torch.zeros(len(EDGES) - 1, dtype=F64), "hist_w": torch.zeros(len(EDGES) - 1, dtype=F64)}
    sums = {}
    kept = []
    start = time.perf_counter()
    while acc["n"] < n:
        z = torch.randn(min(CFG.chunk, n - acc["n"]), 2, generator=g).to(DEV)
        x, logq, det = flow_with_logq(v, z, n_steps)
        x, logq = x.to(F64).cpu(), logq.to(F64).cpu()
        logw = -potential(x) / kT - logq                    # unnormalised log-weight
        w = torch.exp(logw - lz)                            # normalised so that E_q[w] = 1 (for numerical range)
        acc["n"] += len(x)
        acc["sw"] += w.sum().item()
        acc["sw2"] += (w**2).sum().item()
        diff = logq - (logw + logq - lz)                    # log q - log p
        acc["kl"] += diff.sum().item()
        acc["kl2"] += (diff**2).sum().item()
        acc["min_det"] = min(acc["min_det"], det.min().item())
        acc["hist_raw"] += torch.histogram(x[:, 0], bins=EDGES).hist
        acc["hist_w"] += torch.histogram(x[:, 0], bins=EDGES, weight=w).hist
        for name, a in observables(x).items():
            s = sums.setdefault(name, dict.fromkeys(("a", "a2", "wa", "w2a", "w2a2"), 0.0))
            s["a"] += a.sum().item()
            s["a2"] += (a**2).sum().item()
            s["wa"] += (w * a).sum().item()
            s["w2a"] += (w**2 * a).sum().item()
            s["w2a2"] += (w**2 * a**2).sum().item()
        if sum(len(k[0]) for k in kept) < keep:
            kept.append((x, logw, logq))
    acc["seconds"] = time.perf_counter() - start
    acc["sums"] = sums
    acc["kept"] = tuple(torch.cat([k[i] for k in kept])[:keep] for i in range(3))
    return acc


def estimates(acc: dict) -> dict:
    '''Raw and reweighted averages with standard errors, n_eff, log Z, KL(q || p).'''
    n, sw, sw2 = acc["n"], acc["sw"], acc["sw2"]
    out = {"n": n, "ess": sw**2 / sw2, "min_det": acc["min_det"], "seconds": acc["seconds"],
           "kl": acc["kl"] / n, "kl_se": math.sqrt(max(acc["kl2"] / n - (acc["kl"] / n) ** 2, 0) / n)}
    # log Z: mean of the unnormalised weights = exp(log_z) * mean(w); its s.e. in log units = std(w) / (sqrt(n) mean(w))
    mean_w = sw / n
    out["log_z_shift"] = math.log(mean_w)                   # estimated log Z minus exact log Z
    out["log_z_se"] = math.sqrt(max(sw2 / n - mean_w**2, 0) / n) / mean_w
    for name, s in acc["sums"].items():
        raw = s["a"] / n
        raw_se = math.sqrt(max(s["a2"] / n - raw**2, 0) / n)
        mu = s["wa"] / sw
        se = math.sqrt(max(s["w2a2"] - 2 * mu * s["w2a"] + mu**2 * sw2, 0)) / sw
        out[name] = {"raw": raw, "raw_se": raw_se, "rew": mu, "rew_se": se}
    return out
"""
)

md(
    r"""
## 6. Results

**In this section:** the results, all computed with the flows of Part 2. Each subsection ends with **Observations** - what the figure and the numbers show.

### 6.0 Runs

**In this step:** for every temperature, sample 1-RF with $16$ RK4 steps ($5\cdot10^4$ samples) and 2-RF with **one** RK4 step ($10^6$ samples), with their densities and weights. Results are stored in `results/`.

**Why 16 steps for 1-RF** and not the 50 of Part 2: Part 2 (Section 11.4) showed that about 16 steps already reach the noise level. For reweighting the number of steps does not even affect correctness - $q$ is the exact density of whatever map $\Phi_N$ is used. Fewer steps only make $q$ a bit further from $p$, which would show up as a lower $n_{\rm eff}$.

**Why more samples for 2-RF:** it is straight, so one step suffices, and a sample with its density costs 16 times less than for 1-RF.
"""
)

code(
    r"""
# 6.0 Run (or load) the reweighting of every flow at every temperature
RUNS, EST = {}, {}
for label, prefix, n_steps in CFG.flows:
    for kT in TEMPS:
        RUNS[label, kT] = cached(f"reweight_{prefix}_kT{kT}",
                                 lambda: reweight(MODELS[label, kT], n_steps, kT, CFG.n_eval[label], CFG.seed))
        EST[label, kT] = estimates(RUNS[label, kT])
        print(f"{label}  kT = {kT:g}: {EST[label, kT]['n']:>9,d} samples, RK4 N = {n_steps:2d}, "
              f"{EST[label, kT]['seconds']:6.0f} s, smallest det = {EST[label, kT]['min_det']:.3f}")
"""
)

md(
    r"""
### 6.1 How well does the flow learn the density?

**In this step**

1. Print $\mathrm{KL}(q\|p)$, the efficiency $n_{\rm eff}/n$ and the spread of $\log w$ for every flow and temperature.
2. At $k_BT = 1$, colour the generated samples by $\log p - \log q$.
3. Plot the distribution of the log-weights at every temperature.

**How to read.** White = $q$ matches $p$; blue = the flow samples this region too rarely (weight $> 1$); orange = too often (weight $< 1$). Part 2 compared samples; this is a stricter test, because $\log q$ depends on the **derivatives** of the learned map.
"""
)

code(
    r"""
# 6.1 Density diagnostics
print(f"{'flow':>6}{'kT':>5}{'KL(q||p)':>12}{'s.e.':>10}{'n_eff / n':>12}{'std log w':>12}")
for (label, kT), e in EST.items():
    lw = RUNS[label, kT]["kept"][1]
    print(f"{label:>6}{kT:5.1f}{e['kl']:12.2e}{e['kl_se']:10.1e}{e['ess'] / e['n']:12.4f}{lw.std().item():12.4f}")

# --- log-weight over the plane at k_B T = 1 ---
lim = (-2.4, 2.0)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for ax, label in zip(axes[:2], ("1-RF", "2-RF")):
    x, logw, _ = RUNS[label, 1.0]["kept"]
    lw = (logw - REF[1.0]["log_z"]).numpy()
    sc = ax.scatter(x[:, 0], x[:, 1], c=lw, s=2, cmap=DIVERGING, norm=TwoSlopeNorm(0, -0.5, 0.5),
                    linewidths=0, rasterized=True)
    ax.plot(lim, [lim[0] - D / 2, lim[1] - D / 2], color=COLORS["source"], lw=0.7, ls="--")
    ax.axvline(X_SADDLE, color=COLORS["source"], lw=0.8, ls=":")
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="$x_0$", ylabel="$x_1$",
           title=f"{label}, $k_BT = 1$: $\\log p - \\log q$")
fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.03, label=r"$\log p - \log q$ (clipped at $\pm 0.5$)")
for label, ls in (("1-RF", "-"), ("2-RF", "--")):
    for kT in TEMPS:
        lw = (RUNS[label, kT]["kept"][1] - REF[kT]["log_z"]).numpy()
        axes[2].hist(lw, bins=np.linspace(-0.6, 0.6, 121), histtype="step", density=True, color=TEMP_COLORS[kT],
                     ls=ls, lw=1.4, label=f"{label}, $k_BT = {kT:g}$")
axes[2].set(yscale="log", xlabel=r"$\log p - \log q$", ylabel="density", title="Distribution of the log-weights")
axes[2].legend(fontsize=8.5)
fig.tight_layout()
save_figure(fig, "log_weights")
plt.show()
"""
)

md(
    r"""
> **Observations.**
> - The learned densities are very accurate: $\mathrm{KL}(q\|p) \approx 1$-$5\cdot10^{-4}$ and $n_{\rm eff}/n \approx 0.9995$ for every flow and temperature. Almost every sample counts as a full independent Boltzmann sample.
> - 2-RF with **one** RK4 step is as accurate as 1-RF with 16 steps - reflow did not trade accuracy for speed.
> - All Jacobian determinants are positive (smallest $0.027$): the RK4 maps are invertible, so the change of variables is valid.
"""
)

md(
    r"""
### 6.2 Reweighted averages

**In this step:** compare three estimates of $P(\text{right})$, $\langle x_0\rangle$ and $\langle V\rangle$ with the exact values:

- **raw** - the plain mean of the flow samples (what Part 2 reported);
- **reweighted** - the weighted mean of Section 1.3;
- **MC** - the Metropolis chain averages of Part 2, i.e. the training data of the flow.

The column $z = (\text{estimate} - \text{exact}) / \text{s.e.}$ measures the deviation in standard errors: $|z| \lesssim 2$ means agreement.
"""
)

code(
    r"""
# 6.2 Raw vs reweighted vs Monte Carlo
def row(name, val, se, exact, rel=False):
    z = (val - exact) / se if se > 0 else float("nan")
    extra = f"{val / exact - 1:+9.1%}" if rel else " " * 9
    return f"  {name:22}{val:13.5g} ± {se:9.2g}{extra}{z:+8.1f}"


for kT in TEMPS:
    r = REF[kT]
    print(f"k_BT = {kT:g}")
    for q, rel in (("p_right", True), ("mean_x0", False), ("mean_v", False)):
        print(f" {q}: exact {r[q]:.5g}" + ("   (estimate ± s.e., rel. error, z)" if q == "p_right" else ""))
        mc_val, mc_se = MC[kT]["estimates"][q]
        print(row("MC chains (Part 2)", mc_val, mc_se, r[q], rel))
        for label, _, n in CFG.flows:
            e = EST[label, kT][q]
            print(row(f"{label} raw (N = {n})", e["raw"], e["raw_se"], r[q], rel))
            print(row(f"{label} reweighted", e["rew"], e["rew_se"], r[q], rel))
    print()
"""
)

md(
    r"""
> **Observations.**
> - With $10^6$ samples, the raw 2-RF is precise enough to reveal its own bias: $\langle V\rangle$ is off by $z = +9.2$ at $k_BT = 0.5$, $\langle x_0\rangle$ by $z = +5.0$; at $k_BT = 1$ the right-well weight is $5.6\,\%$ too high ($z = +3.4$).
> - **After reweighting every estimate agrees with the exact value** ($|z| \le 1.2$).
> - The error bars hardly grow ($n_{\rm eff} \approx n$) and are about $4\times$ smaller than those of the Monte Carlo data the flow was trained on.
> - The right well at $k_BT = 0.5$ cannot be judged here - $10^6$ samples contain a single right-well point. Section 6.3 deals with it.
"""
)

md(
    r"""
### 6.3 The rare well

At $k_BT = 0.5$ the right well holds only $1.15\cdot10^{-5}$ of the mass, and in Part 2 the flow gave it only about $40\,\%$ of that. This is the hardest test of the method. Computing Jacobians for $10^7$ samples would take hours on a CPU, but the weights are needed only where the observable is non-zero.

**In this step**

1. Generate $10^7$ one-step 2-RF samples per temperature **without** Jacobians.
2. Compute densities and weights **only** for the samples right of the saddle - a few dozen at $k_BT = 0.5$.
3. Estimate the weight of the well as
   $$\widehat P(\text{right}) = \frac{\text{mean of } w\,\mathbb 1_R \text{ over the } 10^7 \text{ samples}}{\text{mean of } w \text{ over the } 10^6 \text{ samples of Section 6.0}}.$$
   Numerator and denominator are both unbiased; their relative errors add in quadrature.
4. Plot the distribution of $x_0$ on a log axis: exact, raw flow, reweighted flow.
"""
)

code(
    r"""
# 6.3 10^7 one-step 2-RF samples per temperature; densities and weights only right of the saddle
CUT = EDGES[EDGES <= X_SADDLE].max().item()           # last bin edge left of the saddle: bins right of it are complete


@torch.no_grad()
def rare_well(v, kT: float, n: int, seed: int) -> dict:
    '''Sample n one-step points; compute log q and weights only for x_0 > CUT.'''
    g = torch.Generator().manual_seed(seed)
    out = {"n": 0, "count": 0, "swr": 0.0, "sw2r": 0.0, "n_weighted": 0,
           "hist_raw": torch.zeros(len(EDGES) - 1, dtype=F64), "hist_w": torch.zeros(len(EDGES) - 1, dtype=F64)}
    start = time.perf_counter()
    while out["n"] < n:
        z = torch.randn(min(CFG.chunk_fast, n - out["n"]), 2, generator=g).to(DEV)
        x = rk4_map(v, z, 1)
        out["n"] += len(z)
        out["hist_raw"] += torch.histogram(x[:, 0].to(F64).cpu(), bins=EDGES).hist
        sel = x[:, 0] > CUT
        if sel.any():
            xs, logq, _ = flow_with_logq(v, z[sel], 1)
            xs, logq = xs.to(F64).cpu(), logq.to(F64).cpu()
            w = torch.exp(-potential(xs) / kT - logq - REF[kT]["log_z"])
            out["n_weighted"] += len(xs)
            out["hist_w"] += torch.histogram(xs[:, 0], bins=EDGES, weight=w).hist
            right = xs[:, 0] > X_SADDLE
            out["count"] += int(right.sum())
            out["swr"] += w[right].sum().item()
            out["sw2r"] += (w[right] ** 2).sum().item()
    out["seconds"] = time.perf_counter() - start
    return out


def rare_estimate(big: dict, small: dict) -> dict:
    '''P(right): raw count, and the ratio estimate (weights in R from `big`) / (mean weight from `small`).'''
    n, m = big["n"], small["n"]
    num, den = big["swr"] / n, small["sw"] / m
    rel2 = (big["sw2r"] / n - num**2) / n / num**2 + (small["sw2"] / m - den**2) / m / den**2
    raw = big["count"] / n
    return {"raw": raw, "raw_se": math.sqrt(raw * (1 - raw) / n), "rew": num / den, "rew_se": num / den * math.sqrt(rel2),
            "count": big["count"], "n": n}


BIG = {kT: cached(f"rare_well_rf2_kT{kT}", lambda: rare_well(MODELS["2-RF", kT], kT, CFG.n_big, CFG.seed + 1))
       for kT in TEMPS}
RARE = {kT: rare_estimate(BIG[kT], RUNS["2-RF", kT]) for kT in TEMPS}

print(f"{'kT':>5}{'exact':>12}{'count':>8}{'raw':>12}{'± s.e.':>10}{'rel.':>8}{'reweighted':>13}{'± s.e.':>10}"
      f"{'rel.':>8}{'z':>7}{'weighted':>10}{'time':>8}")
for kT, p in RARE.items():
    ex = REF[kT]["p_right"]
    print(f"{kT:5.1f}{ex:12.3e}{p['count']:8d}{p['raw']:12.3e}{p['raw_se']:10.1e}{p['raw'] / ex - 1:+8.1%}{p['rew']:13.3e}"
          f"{p['rew_se']:10.1e}{p['rew'] / ex - 1:+8.1%}{(p['rew'] - ex) / p['rew_se']:+7.1f}"
          f"{BIG[kT]['n_weighted']:10d}{BIG[kT]['seconds']:7.0f}s")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
mid = ((EDGES[1:] + EDGES[:-1]) / 2).numpy()
width = (EDGES[1] - EDGES[0]).item()
right_bins = (EDGES[:-1] >= CUT - 1e-12).numpy()
g = torch.linspace(*lim, 2000, dtype=F64)
for ax, kT in zip(axes, TEMPS):
    a, s = BIG[kT], RUNS["2-RF", kT]
    ax.plot(g, density_x0(kT, g), color=COLORS["target"], lw=1.8, label="exact")
    raw = (a["hist_raw"] / (a["n"] * width)).numpy()
    rew = np.where(right_bins, (a["hist_w"] / (a["n"] * s["sw"] / s["n"] * width)).numpy(),
                   (s["hist_w"] / (s["sw"] * width)).numpy())
    ax.plot(mid[raw > 0], raw[raw > 0], "o", ms=4, mfc="none", color=COLORS["2-RF"], label="2-RF raw")
    ax.plot(mid[rew > 0], rew[rew > 0], "s", ms=3.5, mfc="none", color=COLORS["reweighted"], label="2-RF reweighted")
    ax.axvline(X_SADDLE, color=COLORS["source"], lw=0.8, ls=":")
    ax.set(yscale="log", ylim=(1e-8 if kT == 0.5 else 1e-6, 4), xlim=lim, xlabel="$x_0$", ylabel="$p(x_0)$",
           title=f"$k_BT = {kT:g}$: $10^7$ one-step 2-RF samples")
    ax.legend(loc="upper right", fontsize=9)
fig.tight_layout()
save_figure(fig, "rare_well")
plt.show()
"""
)

md(
    r"""
> **Observations.**
> - **$k_BT = 1$:** raw $+3.5\,\%$ → reweighted $-0.2 \pm 0.5\,\%$. That is $10$ times more precise than the Monte Carlo data ($\pm 6\,\%$) the flow learned from.
> - **$k_BT = 0.5$:** raw $-70\,\%$ → reweighted $-29 \pm 24\,\%$ ($z = -1.2$). The bias is gone - the estimate agrees with the exact value - but the error is large, because only 34 of the $10^7$ samples landed in the well.
> - **Figure:** the raw flow over-samples the slope towards the barrier (up to $3\times$) and the outer tails; after reweighting the points lie on the exact curve.
> - The remaining limit at $k_BT = 0.5$ is therefore the **number** of right-well samples, not a bias. Section 6.6 removes it with a generator that visits the well more often.
"""
)

md(
    r"""
### 6.4 Partition function and free energy

**In this step**

1. Compare $\log\widehat Z$ with the exact $\log Z$ for every run (Section 1.5).
2. Compute the free-energy difference of the wells $\Delta F_{R-L}$ from the Monte Carlo chains, from the raw 2-RF and from the reweighted 2-RF ($10^7$ samples). Standard error by the delta method: $k_BT\,\mathrm{s.e.}(P)/[P(1 - P)]$.

$Z$ and $F$ are quantities Metropolis cannot provide; $\Delta F$ is the physically relevant summary of the well weights.
"""
)

code(
    r"""
# 6.4 Partition function and free energies
def delta_f(p: float, se: float, kT: float) -> tuple[float, float]:
    '''Delta F_{R-L} = -kT ln(p / (1 - p)) and its delta-method standard error.'''
    if p <= 0:
        return float("inf"), float("nan")
    return -kT * math.log(p / (1 - p)), kT * se / (p * (1 - p))


print(f"{'run':>26}{'log Z - exact':>15}{'± s.e.':>10}{'F':>10}{'F exact':>10}")
runs = {f"{label}, kT = {kT:g} (n = {e['n']:.0e})": (e, kT) for (label, kT), e in EST.items()}
for name, (e, kT) in runs.items():
    f_est = -kT * (REF[kT]["log_z"] + e["log_z_shift"])
    print(f"{name:>26}{e['log_z_shift']:+15.5f}{e['log_z_se']:10.5f}{f_est:10.4f}{REF[kT]['free_energy']:10.4f}")

print(f"\n{'kT':>5}{'dF exact':>10}{'MC chains':>18}{'2-RF raw (1e7)':>20}{'2-RF reweighted (1e7)':>24}")
for kT in TEMPS:
    mc = delta_f(*MC[kT]["estimates"]["p_right"], kT)
    p = RARE[kT]
    raw, rew = delta_f(p["raw"], p["raw_se"], kT), delta_f(p["rew"], p["rew_se"], kT)
    print(f"{kT:5.1f}{REF[kT]['delta_f']:10.3f}{mc[0]:10.3f} ± {mc[1]:5.3f}{raw[0]:12.3f} ± {raw[1]:5.3f}"
          f"{rew[0]:16.3f} ± {rew[1]:5.3f}")
"""
)

md(
    r"""
> **Observations.**
> - **$\log Z$ is exact to about $10^{-4}$** in every run, i.e. $F$ to four decimals.
> - $\Delta F$ at $k_BT = 1$: raw $5.494 \pm 0.005$ - seven standard errors off; reweighted $5.531 \pm 0.005$; exact $5.528$.
> - $\Delta F$ at $k_BT = 0.5$: Monte Carlo $5.28 \pm 0.54$, raw flow $6.30 \pm 0.09$ (biased by more than $k_BT$), reweighted $5.86 \pm 0.16$, exact $5.69$.
"""
)

md(
    r"""
### 6.5 A worse flow: fewer training samples

**In this step:** reweight the 1-RF trained at $k_BT = 1$ on $1\,000$, $10\,000$ and $100\,000$ configurations and compare the right-well weight and $\langle V\rangle$ before and after reweighting.

Sections 6.2-6.4 used good flows. This tests the limit of Section 1.4: in Part 2 (Section 11.7) the $1\,000$-sample flow built the right well from only four training points.
"""
)

code(
    r"""
# 6.5 Reweighting flows trained on fewer data (1-RF, k_B T = 1, N = 16)
SIZE_EST = {}
for n_data in (1_000, 10_000):
    a = cached(f"reweight_rf1_kT1.0_n{n_data}",
               lambda: reweight(MODELS["1-RF", f"n{n_data}"], STEPS["1-RF"], 1.0, CFG.n_eval["1-RF"], CFG.seed))
    SIZE_EST[n_data] = estimates(a)
SIZE_EST[100_000] = EST["1-RF", 1.0]

r = REF[1.0]
print(f"{'training set':>13}{'KL(q||p)':>11}{'n_eff / n':>11}{'P(right) raw':>15}{'rel.':>8}{'z':>7}"
      f"{'reweighted':>13}{'rel.':>8}{'z':>7}{'<V> raw':>10}{'<V> rew.':>10}")
for n_data, e in SIZE_EST.items():
    p, v = e["p_right"], e["mean_v"]
    print(f"{n_data:13,d}{e['kl']:11.2e}{e['ess'] / e['n']:11.4f}{p['raw']:15.3e}{p['raw'] / r['p_right'] - 1:+8.1%}"
          f"{(p['raw'] - r['p_right']) / p['raw_se']:+7.1f}{p['rew']:13.3e}{p['rew'] / r['p_right'] - 1:+8.1%}"
          f"{(p['rew'] - r['p_right']) / p['rew_se']:+7.1f}{v['raw']:10.4f}{v['rew']:10.4f}")
print(f"exact: P(right) = {r['p_right']:.3e}, <V> = {r['mean_v']:.4f}")
"""
)

md(
    r"""
> **Observations.**
> - **$10\,000$ points:** right-well weight $-6\,\%$ → $+2.7\,\%$ ($z = +0.3$). Reweighting works.
> - **$1\,000$ points: reweighting fails** - $-41\,\%$ with $z = -3.1$, although the global efficiency $n_{\rm eff}/n = 0.95$ looks fine.
> - **Why:** this flow builds the right well as narrow bumps around its four training points. Between the bumps $q \ll p$: these regions carry large weights but are almost never sampled, so they are missing from the estimate - and from its error bar.
> - **Lesson:** a good global $n_{\rm eff}$ is not enough. What matters is how well the flow covers the region **that determines the answer**.
"""
)

md(
    r"""
### 6.6 A generator from a higher temperature

Section 6.3 left one limit at $k_BT = 0.5$: the same-temperature flow puts only 34 of $10^7$ samples into the right well. Here the generator is a flow trained at a higher temperature, where the right well is visited often (Section 1.6).

**In this step**

1. Use the 2-RF trained at $k_BT' = 1$ and $k_BT' = 2$ as generators for the target $k_BT = 0.5$: $10^6$ one-step samples each, with their densities, weighted by $w = e^{-V/0.5}/q$.
2. Reweight the Monte Carlo configurations of Part 2 at $k_BT' = 1$ and $2$ ($10^5$ each) directly to $k_BT = 0.5$ - the same idea without a flow.
3. Compare the weight of the right well and $\Delta F_{R-L}$ with the exact values and with the same-temperature results (Part 2 chains, Section 6.3).
4. Print the efficiency of $N$ independent copies, $(n_{\rm eff}/n)^N$.
5. Plot the $x_0$-distributions: what each generator proposes, and the result after reweighting.

**How to read.** "in well" is the number of samples in the right well, "n_eff,well" their effective number $(\sum_R w)^2/\sum_R w^2$; the latter sets the error of $P(\text{right})$. The Monte Carlo configurations are treated as independent (they are thinned by $2\tau_{\rm int}$, Part 2).
"""
)

code(
    r"""
# 6.6 Generators from a higher temperature, reweighted to k_B T = 0.5
TARGET = 0.5


def well_summary(n, sw, sw2, swr, sw2r, count) -> dict:
    '''Reweighted P(right) with its delta-method s.e., the efficiency and the effective samples in the right well.'''
    p = swr / sw
    se = math.sqrt(sw2r * (1 - p) ** 2 + (sw2 - sw2r) * p**2) / sw
    return {"n": n, "eff": sw**2 / sw2 / n, "count": int(count), "ess_r": swr**2 / sw2r if sw2r > 0 else 0.0,
            "p": p, "se": se}


def mc_weights(x: torch.Tensor, kT_from: float, kT_to: float) -> torch.Tensor:
    '''Direct temperature reweighting of Monte Carlo configurations: w = exp(-V (1/kT_to - 1/kT_from)).'''
    logw = -potential(x.to(F64)) * (1 / kT_to - 1 / kT_from)
    return torch.exp(logw - logw.max())


def mc_summary(x: torch.Tensor, kT_from: float, kT_to: float) -> dict:
    '''well_summary for Monte Carlo configurations reweighted from kT_from to kT_to.'''
    w, r = mc_weights(x, kT_from, kT_to), (x[:, 0] > X_SADDLE).to(F64)
    return well_summary(len(x), w.sum().item(), (w**2).sum().item(), (w * r).sum().item(), (w**2 * r).sum().item(),
                        r.sum().item())


def flow_summary(acc: dict) -> dict:
    '''well_summary from the running sums of a reweighting run.'''
    s = acc["sums"]["p_right"]
    return well_summary(acc["n"], acc["sw"], acc["sw2"], s["wa"], s["w2a"], s["a"])


# --- Step 1: 2-RF at k_B T' = 1 and 2 as generators for k_B T = 0.5 ---
CROSS = {kTp: cached(f"reweight_rf2_kT{kTp}_to_kT{TARGET}",
                     lambda: reweight(MODELS["2-RF", kTp], 1, TARGET, CFG.n_eval["2-RF"], CFG.seed + 2))
         for kTp in (1.0, 2.0)}

# --- Steps 2-3: every estimate of the right-well weight at k_B T = 0.5 ---
mc_p, mc_se = MC[TARGET]["estimates"]["p_right"]
ROWS = {"Metropolis 0.5 (Part 2)": {"n": MC[TARGET]["n_states"], "eff": None, "count": None, "ess_r": None,
                                   "p": mc_p, "se": mc_se},
        "2-RF 0.5 (Section 6.3)": {"n": RARE[TARGET]["n"], "eff": EST["2-RF", TARGET]["ess"] / EST["2-RF", TARGET]["n"],
                                   "count": RARE[TARGET]["count"], "ess_r": BIG[TARGET]["swr"] ** 2 / BIG[TARGET]["sw2r"],
                                   "p": RARE[TARGET]["rew"], "se": RARE[TARGET]["rew_se"]}}
for kTp in (1.0, 2.0):
    ROWS[f"Metropolis {kTp:g} -> 0.5"] = mc_summary(MC[kTp]["data"], kTp, TARGET)
    ROWS[f"2-RF {kTp:g} -> 0.5"] = flow_summary(CROSS[kTp])

ex = REF[TARGET]
print(f"target k_BT = {TARGET:g}: exact P(right) = {ex['p_right']:.4e}, exact dF(R-L) = {ex['delta_f']:.3f}\n")
print(f"{'generator':24}{'n':>9}{'n_eff/n':>9}{'in well':>10}{'n_eff,well':>12}{'P(right) ± s.e.':>22}{'rel.':>8}"
      f"{'z':>7}{'dF ± s.e.':>17}")
for name, r in ROWS.items():
    df, df_se = delta_f(r["p"], r["se"], TARGET)
    eff = f"{r['eff']:9.4f}" if r["eff"] is not None else f"{'-':>9}"
    count = f"{r['count']:10,d}" if r["count"] is not None else f"{'-':>10}"
    ess_r = f"{r['ess_r']:12,.0f}" if r["ess_r"] is not None else f"{'-':>12}"
    print(f"{name:24}{r['n']:9.1e}{eff}{count}{ess_r}{r['p']:12.4e} ± {r['se']:7.1e}{r['p'] / ex['p_right'] - 1:+8.1%}"
          f"{(r['p'] - ex['p_right']) / r['se']:+7.1f}{df:9.3f} ± {df_se:5.3f}")

# --- Step 4: efficiency of N independent copies ---
print("\nefficiency of N independent copies of the system, (n_eff/n)^N:")
print(f"{'generator':24}{'N = 1':>10}{'N = 10':>12}{'N = 100':>12}")
for name, r in ROWS.items():
    if name.startswith("2-RF"):
        print(f"{name:24}{r['eff']:10.4f}{r['eff'] ** 10:12.2e}{r['eff'] ** 100:12.2e}")

# --- Step 5: x_0-distributions before and after reweighting ---
gen_style = {TARGET: (COLORS["2-RF"], "o"), 1.0: (COLORS["1-RF"], "s"), 2.0: (COLORS["data"], "D")}
fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), sharey=True)
for ax in axes:
    ax.plot(g, density_x0(TARGET, g), color=COLORS["target"], lw=1.8, label=f"exact, $k_BT = {TARGET:g}$")
    ax.axvline(X_SADDLE, color=COLORS["source"], lw=0.8, ls=":")

raw = {TARGET: BIG[TARGET]["hist_raw"] / (BIG[TARGET]["n"] * width)}
raw.update({kTp: CROSS[kTp]["hist_raw"] / (CROSS[kTp]["n"] * width) for kTp in (1.0, 2.0)})
for kTp, h in raw.items():
    color, marker = gen_style[kTp]
    h = h.numpy()
    if kTp != TARGET:
        axes[0].plot(g, density_x0(kTp, g), color=color, lw=0.8, ls="--")
    axes[0].plot(mid[h > 0], h[h > 0], marker, ms=3.5, mfc="none", color=color, label=f"2-RF at $k_BT' = {kTp:g}$")
axes[0].set_title("What the generators propose (dashed: exact at $k_BT'$)")

a, s = BIG[TARGET], RUNS["2-RF", TARGET]
rew = {TARGET: np.where(right_bins, (a["hist_w"] / (a["n"] * s["sw"] / s["n"] * width)).numpy(),
                        (s["hist_w"] / (s["sw"] * width)).numpy())}
rew.update({kTp: (CROSS[kTp]["hist_w"] / (CROSS[kTp]["sw"] * width)).numpy() for kTp in (1.0, 2.0)})
for kTp, h in rew.items():
    color, marker = gen_style[kTp]
    axes[1].plot(mid[h > 0], h[h > 0], marker, ms=3.5, mfc="none", color=color, label=f"2-RF at $k_BT' = {kTp:g}$")
x_mc = MC[2.0]["data"].to(F64)
w_mc = mc_weights(x_mc, 2.0, TARGET)
h_mc = (torch.histogram(x_mc[:, 0], bins=EDGES, weight=w_mc).hist / (w_mc.sum() * width)).numpy()
axes[1].plot(mid[h_mc > 0], h_mc[h_mc > 0], "x", ms=4, color=COLORS["source"], label="Metropolis at $k_BT' = 2$")
axes[1].set_title(f"After reweighting to $k_BT = {TARGET:g}$")
for ax in axes:
    ax.set(yscale="log", ylim=(1e-9, 4), xlim=lim, xlabel="$x_0$")
    ax.legend(loc="upper right", fontsize=9)
axes[0].set_ylabel("$p(x_0)$")
fig.tight_layout()
save_figure(fig, "higher_temperature")
plt.show()
"""
)

md(
    r"""
> **Observations.**
> - **A generator at $k_BT' = 2$ settles the rare well.** It puts $59\,462$ of its $10^6$ samples into the right well. Reweighted, $P(\text{right}) = 1.151\cdot10^{-5}$ with an error of $0.6\,\%$ (exact $1.148\cdot10^{-5}$, $z = +0.5$), and $\Delta F_{R-L} = 5.686 \pm 0.003$ (exact $5.687$). The same-temperature flow of Section 6.3 had an error of $24\,\%$ with ten times more samples and more than twice the computing time ($286$ s against $682$ s).
> - **Coverage beats efficiency.** The global efficiency drops from $0.999$ to $0.38$, but the effective number of samples in the right well grows from $10$ to $32\,100$ - and this number sets the error. Of the 34 right-well samples of the same-temperature flow only 10 count effectively, because their weights vary strongly within the well. $k_BT' = 1$ lies in between: higher efficiency ($0.73$), but only $3\,302$ effective samples in the well and an error of $1.8\,\%$.
> - **The flow is as good a generator as exact samples at $T'$.** At the same $k_BT'$ the flow and the Metropolis configurations have the same efficiency ($0.733$ and $0.734$; $0.383$ and $0.382$) and the same error per sample: the Metropolis estimate from $10^5$ configurations is $\sqrt{10}$ times less precise than the flow estimate from $10^6$ samples. The advantage of the flow is that it gives as many independent samples as wanted - in this two-dimensional example Metropolis at $k_BT' = 2$ is cheap too.
> - **It does not scale.** For $N$ independent copies the efficiency is $\eta^N$: at $N = 100$ it is still $0.93$ for the same-temperature flow, but $3\cdot10^{-14}$ for $k_BT' = 1$ and $2\cdot10^{-42}$ for $k_BT' = 2$. In a large system the generator has to be at or close to the target temperature.
"""
)

md(
    r"""
## 7. Conclusions

1. **Every generated sample comes with its exact density.** The Jacobian of the RK4 map gives $\log q$ for 1-RF and 2-RF; it agrees with finite differences to $10^{-10}$ (Section 5.2).
2. **The flows learned not only the samples but the density.** $\mathrm{KL}(q\|p) \approx 10^{-4}$ and $n_{\rm eff}/n \approx 0.9995$ at all temperatures; one-step 2-RF is as good as 16-step 1-RF (6.1).
3. **Reweighting removes the bias of the flow.** Deviations of up to $9$ standard errors drop to at most $1.2$ (6.2).
4. **Rare well at $k_BT = 1$:** $+3.5\,\% \to -0.2 \pm 0.5\,\%$ - ten times more precise than the Monte Carlo data the flow was trained on (6.3).
5. **Rare well at $k_BT = 0.5$:** $-70\,\% \to -29 \pm 24\,\%$. No bias is left; the precision is limited by the 34 samples that landed in the well (6.3).
6. **Partition function and free energy:** $\log Z$ is exact to $10^{-4}$; $\Delta F$ at $k_BT = 0.5$ goes from $6.30$ to $5.86 \pm 0.16$ (exact $5.69$) (6.4).
7. **Limit:** reweighting fails silently when the flow does not cover the target smoothly - for the flow trained on $1\,000$ configurations the right-well weight is off by $-41\,\%$ ($z = -3.1$) although $n_{\rm eff}/n = 0.95$ (6.5).
8. **A generator from a higher temperature removes the last limit.** The 2-RF trained at $k_BT' = 2$ and reweighted to $k_BT = 0.5$ gives the rare-well weight to $0.6\,\%$ and $\Delta F = 5.686 \pm 0.003$ (exact $5.687$) - $40$ times more precise than the same-temperature flow, with ten times fewer samples. Per sample it is just as good as reweighting the Metropolis data directly. Its efficiency decays as $\eta^N$ with system size ($2\cdot10^{-42}$ for $N = 100$ copies), so a distant temperature works only for small systems (6.6).

**In one sentence:** the flow does not have to be exact - it has to cover the target and know its own density; then the weights make its averages exact, and the flow is no longer limited by the errors of its training data.
"""
)

md(
    r"""
## 8. References
1. F. Noé, S. Olsson, J. Köhler, H. Wu. *Boltzmann generators: Sampling equilibrium states of many-body systems with deep learning.* Science 365, eaaw1147 (2019). arXiv:1812.01729.
2. X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. arXiv:2209.03003.
3. R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud. *Neural Ordinary Differential Equations.* NeurIPS 2018. arXiv:1806.07366.
4. W. Grathwohl, R. T. Q. Chen, J. Bettencourt, I. Sutskever, D. Duvenaud. *FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models.* ICLR 2019. arXiv:1810.01367.
5. L. Kish. *Survey Sampling.* Wiley (1965) - effective sample size.
6. D. Frenkel, B. Smit. *Understanding Molecular Simulation*, 2nd ed., Academic Press (2002), ch. 7 (free energies).
7. A. M. Ferrenberg, R. H. Swendsen. *New Monte Carlo technique for studying phase transitions.* Phys. Rev. Lett. 61, 2635 (1988) - single-histogram reweighting.
8. K. Hukushima, K. Nemoto. *Exchange Monte Carlo method and application to spin glass simulations.* J. Phys. Soc. Jpn. 65, 1604 (1996) - replica exchange.
"""
)

TEXT: dict[str, str] = {}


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
    out = ROOT / "notebooks" / "rf_boltzmann_generator.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), ensure_ascii=False, indent=1))
    print("wrote", out.relative_to(ROOT))
