# Assignment 1 – Rectified Flow on 2D toy distributions

A neural network $v_\theta(t, x)$ learns the velocity field that transports the standard Gaussian
$\mathcal N(0, I)$ in $\mathbb R^2$ into a target distribution. Method: basic 1-rectified flow of
Liu, Gong & Liu (2022), without reflow.

- **Targets:** eight Gaussians (centres on a circle of radius 4, standard deviation 0.5) and two
  moons (noise 0.05, standardised to zero mean and unit variance).
- **Training:** linear interpolant $x_t = (1 - t)X_0 + tX_1$, $X_0 \sim \mathcal N(0, I)$,
  $X_1 \sim$ target, $t \sim \mathcal U[0, 1]$; the network is regressed on $X_1 - X_0$ at $x_t$.
  Fully connected network $[x, t] \to 256 \to 256 \to 256 \to \mathbb R^2$ (SiLU, 133 122 parameters),
  Adam, 20 000 iterations, batch 1024, cosine learning-rate decay.
- **Sampling:** $dx/dt = v_\theta(t, x)$ from $t = 0$ to $t = 1$ with a classical 4th-order
  Runge–Kutta scheme (RK4).

## Contents of the notebook

| Section | Result |
|---|---|
| 8.1 | training loss vs. iterations, with the zero-field level and the exact minimum (eight Gaussians) |
| 8.2 | generated vs. target samples: point clouds, densities, moments, mode counts |
| 8.3 | 64 trajectories from $t = 0$ to $t = 1$ |
| 8.4 | learned velocity field at $t = 0,\ 0.5,\ 1$ and relative errors against the theory |
| 8.5 | samples, solver error and sliced Wasserstein distance for $N = 1, \dots, 100$ RK4 steps |

## Folder layout

```
01_rectified_flow_2d/
├── notebooks/01_rectified_flow_2d.ipynb   the notebook (all code, explanations and results)
├── checkpoints/                           trained weights: eight_gaussians.pt, two_moons.pt
├── results/                               loss histories, training settings, rk4_ablation.csv
└── figures/                               PNG and PDF figures written by the notebook
```

## Running

The environment is shared by all assignments and lives in the repository root:

```bash
cd <repository root>
bash setup_env.sh                 # creates .venv and registers the Jupyter kernel "Python (rf2d)"
source .venv/bin/activate
jupyter lab 01_rectified_flow_2d/notebooks/01_rectified_flow_2d.ipynb
```

Select the kernel **Python (rf2d)** and run *Kernel → Restart Kernel and Run All Cells*.

- With the stored weights in `checkpoints/` the notebook runs in about two minutes on a CPU.
- Without them (or with `RETRAIN = True` in Section 7) both networks are trained again, about
  3 minutes each on a CPU.
- All random seeds are fixed. The notebook writes figures to `figures/`, numbers to `results/` and
  weights to `checkpoints/`.

## References

1. X. Liu, C. Gong, Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with
   Rectified Flow.* ICLR 2023. [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
2. Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative
   Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
3. M. S. Albergo, E. Vanden-Eijnden. *Building Normalizing Flows with Stochastic Interpolants.*
   ICLR 2023. [arXiv:2209.15571](https://arxiv.org/abs/2209.15571)
