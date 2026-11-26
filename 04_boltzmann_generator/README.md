# Rectified Flow as a Boltzmann generator

Part 3, a continuation of Part 2 (`../02_boltzmann`). The trained 1-RF and 2-RF networks and the
Metropolis data of Part 2 are reused unchanged; nothing is retrained.

* exact log-density $\log q(x)$ of every generated sample, from the Jacobian of the discrete RK4
  map (two forward-mode Jacobian-vector products), checked against finite differences;
* quality of the learned **density** (not only of the samples): $\mathrm{KL}(q\|p)$, log-weights,
  effective sample size;
* importance reweighting $w = e^{-V/k_BT}/q$: unbiased Boltzmann averages even where the flow is
  wrong, in particular the weight of the rare right well at $k_BT = 0.5$ from $10^7$ one-step 2-RF
  samples;
* partition function $Z$, free energy $F$ and the free-energy difference of the wells;
* reweighting a worse flow (trained on $1\,000$ and $10\,000$ configurations);
* a flow trained at a higher temperature ($k_BT' = 1,\ 2$) as the generator for $k_BT = 0.5$,
  compared with the direct temperature reweighting of the Metropolis data, and the efficiency of
  $N$ independent copies, $\eta^N$.

## Layout

```
notebooks/rf_boltzmann_generator.ipynb   the report, all code in its cells
tools/build_notebook.py                  generates the notebook
results/       cached sums of every reweighting run
figures/       PNG + PDF figures written by the notebook
```

## Running

From this folder, with the repository's virtualenv (Part 2 must be present next to it):

```bash
../.venv/bin/python tools/build_notebook.py
cd notebooks && ../../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 rf_boltzmann_generator.ipynb
```

With `results/` present the notebook runs in under a minute. Without it the runs take about an hour
on a 12-thread desktop CPU (no GPU): the Jacobians cost about three forward passes per RK4 step.
