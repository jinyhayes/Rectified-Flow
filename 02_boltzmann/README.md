# Rectified Flow for a 2-D Boltzmann distribution

Tasks 2-5 of the assignment, done with **Rectified Flow** only:

* theory of Markov chain Monte Carlo (Frenkel & Smit, §3.1-3.2);
* Metropolis sampling of `V(x0, x1) = eps [c (x0^2 - 1)^2 + (x0 - x1)^2 + d (x0 + x1)]`,
  `eps = 3, c = 1, d = 0.5`;
* 1-Rectified Flow and one reflow (2-RF) from `N(0, I)` to the Boltzmann distribution, trained on
  the Monte Carlo samples;
* quality of the samples and of the learned velocity field vs temperature (`k_B T = 0.5, 1, 2`),
  number of training samples, number of RK4 steps and the time grid.

## Layout

```
notebooks/
  rectified_flow_boltzmann.ipynb   the report, all code in its cells
tools/build_notebooks.py            generates the notebook
data/          cached Monte Carlo datasets      checkpoints/   trained weights
results/       stored samples and evaluation results (sweeps, field errors, 10^7-point check)
figures/       PNG + PDF figures written by the notebook (<name>.png)
```

The notebook is self-contained: it needs only `torch`, `numpy` and `matplotlib`.

## Running

From this folder, with the repository's virtualenv:

```bash
../.venv/bin/python tools/build_notebooks.py
cd notebooks && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 rectified_flow_boltzmann.ipynb
```

The notebook runs on a GPU if there is one, otherwise on the CPU. Training and the expensive
evaluations were done once on a GPU and stored in `checkpoints/`, `data/` and `results/`; with
these folders present the notebook runs in about 25 seconds on a desktop CPU. Delete `results/` to
recompute the evaluations (about 3 minutes on an RTX 2060 SUPER, roughly an hour on a laptop CPU)
or `checkpoints/` to retrain (8 networks, about 1.5 min each on the GPU, about 10 min each on a
CPU). Sampling uses fixed-step RK4 only.
